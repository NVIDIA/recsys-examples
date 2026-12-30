// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include "host_writeback.h"

#include <ATen/ATen.h>
#include <ATen/Parallel.h>
#include <ATen/record_function.h>
#include <c10/cuda/CUDAException.h>
#include <algorithm>
#include <array>
#include <cstring>
#include "host_row_copy.h"
#include "private_stream.h"
#include <unordered_map>

namespace dyn_emb {
namespace {

// Queue a bounded window of D2H transfers so the copy engine can advance
// independently of CPU scatter. The pinned allocator reuses the staging space.
constexpr int64_t kChunkBytes = 8 << 20;
constexpr int kMaxChunks = 16;
// In D128 SGD training, two scatter workers lost to the GPU exchange.
constexpr int kMinScatterThreads = 4;
constexpr int kMaxScatterThreads = 8;

void scatter(const std::vector<MappedHostTable> &tables, const int64_t *rows,
             const int64_t *ids, const char *values, int64_t n, int64_t row_bytes) {
  bool invalid = false;
  const int workers = std::min(kMaxScatterThreads, at::get_num_threads());
#ifdef __x86_64__
  const bool streaming = row_bytes % 64 == 0 && __builtin_cpu_supports("avx512f");
#endif
#pragma omp parallel num_threads(workers) reduction(|| : invalid)
  {
#pragma omp for schedule(static) nowait
    for (int64_t i = 0; i < n; ++i) {
      if (rows[i] < 0)
        continue;
      const auto t = ids[i];
      if (t < 0 || t >= static_cast<int64_t>(tables.size()) ||
          rows[i] >= tables[t].rows) {
        invalid = true;
        continue;
      }
      char *dst = tables[t].base + rows[i] * row_bytes;
      const char *src = values + i * row_bytes;
#ifdef __x86_64__
      if (streaming && reinterpret_cast<uintptr_t>(dst) % 64 == 0) {
        stream_host_row(dst, src, row_bytes);
        continue;
      }
#endif
      std::memcpy(dst, src, row_bytes);
    }
#ifdef __x86_64__
    if (streaming)
      _mm_sfence();
#endif
  }
  TORCH_CHECK(!invalid, "host writeback destination is outside its table");
}

} // namespace

std::vector<MappedHostTable>
writeback_destinations(const std::vector<at::Tensor> &tables, const at::Tensor &values,
                       int64_t num_tables, int64_t row_elements,
                       c10::cuda::CUDAStream producer) {
  if (tables.empty() || !values.is_contiguous() || values.size(1) != row_elements ||
      values.nbytes() < kChunkBytes || at::get_num_threads() < kMinScatterThreads)
    return {};
  cudaStreamCaptureStatus capture;
  C10_CUDA_CHECK(cudaStreamIsCapturing(producer, &capture));
  if (capture != cudaStreamCaptureStatusNone)
    return {};

  TORCH_CHECK(static_cast<int64_t>(tables.size()) == num_tables,
              "host writeback needs one buffer per table");
  std::vector<MappedHostTable> result;
  result.reserve(tables.size());
  for (const auto &table : tables) {
    TORCH_CHECK(table.device() == values.device() && table.dim() == 2 &&
                    table.is_contiguous() && table.size(1) == row_elements &&
                    table.scalar_type() == values.scalar_type(),
                "host writeback needs contiguous mapped rows matching the payload");
    cudaPointerAttributes attrs{};
    C10_CUDA_CHECK(cudaPointerGetAttributes(&attrs, table.data_ptr()));
    TORCH_CHECK(attrs.type == cudaMemoryTypeHost && attrs.hostPointer,
                "host writeback destination is not mapped host memory");
    result.push_back({static_cast<char *>(attrs.hostPointer), table.size(0)});
  }
  return result;
}

void writeback_host_rows(const std::vector<MappedHostTable> &tables,
                         const at::Tensor &rows, const at::Tensor &table_ids,
                         const at::Tensor &values, at::cuda::CUDAEvent &ready) {
  RECORD_FUNCTION("dynamicemb::host_writeback", std::vector<c10::IValue>());
  // HostWriteback serializes its jobs on one worker. Other tables' workers
  // have their own streams. Inline writes use the submitting thread's stream.
  thread_local std::unordered_map<c10::DeviceIndex, PrivateStream> writers;
  const auto device = values.get_device();
  auto writer = writers.try_emplace(device, device).first->second.get();
  const int64_t row_bytes = values.size(1) * values.element_size();
  const int64_t chunk_rows = std::max<int64_t>(1, kChunkBytes / row_bytes);
  const int64_t n = rows.numel();
  const auto pinned = at::TensorOptions().device(at::kCPU).pinned_memory(true);
  const int64_t capacity_rows = std::min(n, chunk_rows * kMaxChunks);
  auto indices = at::empty({2, capacity_rows}, pinned.dtype(at::kLong));
  auto payload = at::empty({capacity_rows, row_bytes}, pinned.dtype(at::kByte));
  auto *host_rows = indices.data_ptr<int64_t>();
  auto *host_ids = host_rows + capacity_rows;
  auto *data = reinterpret_cast<char *>(payload.data_ptr<uint8_t>());
  const auto *source = static_cast<const char *>(values.data_ptr());
  std::array<at::cuda::CUDAEvent, kMaxChunks> copied;

  ready.block(writer);
  try {
    for (int64_t base = 0; base < n; base += capacity_rows) {
      const auto count = std::min(capacity_rows, n - base);
      C10_CUDA_CHECK(cudaMemcpyAsync(
          host_rows, rows.data_ptr<int64_t>() + base, count * sizeof(int64_t),
          cudaMemcpyDeviceToHost, writer));
      C10_CUDA_CHECK(cudaMemcpyAsync(
          host_ids, table_ids.data_ptr<int64_t>() + base, count * sizeof(int64_t),
          cudaMemcpyDeviceToHost, writer));
      for (int64_t offset = 0; offset < count; offset += chunk_rows) {
        const auto length = std::min(chunk_rows, count - offset);
        C10_CUDA_CHECK(cudaMemcpyAsync(
            data + offset * row_bytes, source + (base + offset) * row_bytes,
            length * row_bytes, cudaMemcpyDeviceToHost, writer));
        copied[offset / chunk_rows].record(writer);
      }
      for (int64_t offset = 0; offset < count; offset += chunk_rows) {
        copied[offset / chunk_rows].synchronize();
        scatter(tables, host_rows + offset, host_ids + offset,
                data + offset * row_bytes, std::min(chunk_rows, count - offset),
                row_bytes);
      }
    }
  } catch (...) {
    // Later copies must finish before the pinned buffers leave scope.
    writer.synchronize();
    throw;
  }
}
} // namespace dyn_emb
