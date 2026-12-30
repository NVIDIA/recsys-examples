// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0
#include "private_stream.h"
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <mutex>
#include <vector>

namespace dyn_emb {
namespace {

// A tensor's record_stream may outlive the reader or table. Keep the handles
// valid for the allocator and recycle them only after the owner is gone.
struct StreamPool {
  std::mutex mutex;
  std::vector<c10::cuda::CUDAStream> idle;

  c10::cuda::CUDAStream acquire(c10::DeviceIndex device) {
    std::lock_guard<std::mutex> lock(mutex);
    for (auto it = idle.begin(); it != idle.end(); ++it) {
      if (it->device_index() == device) {
        auto stream = *it;
        idle.erase(it);
        return stream;
      }
    }
    c10::cuda::CUDAGuard guard(device);
    cudaStream_t stream;
    C10_CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    return c10::cuda::getStreamFromExternal(stream, device);
  }
};

StreamPool &pool() {
  static auto *instance = new StreamPool;
  return *instance;
}
} // namespace

PrivateStream::PrivateStream(c10::DeviceIndex device)
    : stream_(pool().acquire(device)) {}

PrivateStream::~PrivateStream() {
  auto &streams = pool();
  std::lock_guard<std::mutex> lock(streams.mutex);
  streams.idle.push_back(stream_);
}
} // namespace dyn_emb
