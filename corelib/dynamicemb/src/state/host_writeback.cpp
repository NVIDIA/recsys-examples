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
#ifdef __x86_64__
#include <immintrin.h>
#endif

namespace dyn_emb {
namespace {

// Queue a bounded window of D2H transfers so the copy engine can advance
// independently of CPU scatter. The pinned allocator reuses the staging space.
constexpr int64_t kChunkBytes = 8 << 20;
constexpr int kMaxChunks = 16;
// In D128 SGD training, two scatter workers lost to the GPU exchange.
constexpr int kMinScatterThreads = 4;
constexpr int kMaxScatterThreads = 8;

#ifdef __x86_64__
__attribute__((target("avx512f")))
void stream_row(char *dst, const char *src, int64_t bytes) {
  for (int64_t j = 0; j < bytes; j += 64)
    _mm512_stream_si512(reinterpret_cast<__m512i *>(dst + j),
                        _mm512_loadu_si512(src + j));
}
#endif

void scatter(const std::vector<MappedHostTable> &tables, const int64_t *rows,
             const int64_t *ids, const char *values, int64_t n, int64_t width) {
  bool invalid = false;
  const int workers = std::min(kMaxScatterThreads, at::get_num_threads());
#ifdef __x86_64__
  const bool streaming = width % 64 == 0 && __builtin_cpu_supports("avx512f");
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
      char *dst = tables[t].base + rows[i] * width;
      const char *src = values + i * width;
#ifdef __x86_64__
      if (streaming && reinterpret_cast<uintptr_t>(dst) % 64 == 0) {
        stream_row(dst, src, width);
        continue;
      }
#endif
      std::memcpy(dst, src, width);
    }
#ifdef __x86_64__
    if (streaming)
      _mm_sfence();
#endif
  }
  TORCH_CHECK(!invalid, "host writeback destination is outside its table");
}

} // namespace

std::vector<MappedHostTable> writeback_destinations(
    const std::vector<at::Tensor> &tables, const at::Tensor &values,
    int64_t num_tables, int64_t row_width, c10::cuda::CUDAStream producer) {
  if (tables.empty() || !values.is_contiguous() || values.size(1) != row_width ||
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
                    table.is_contiguous() && table.size(1) == row_width &&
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
  auto writer = c10::cuda::getStreamFromPool(false, values.get_device());
  const int64_t width = values.size(1) * values.element_size();
  const int64_t chunk = std::max<int64_t>(1, kChunkBytes / width);
  const int64_t n = rows.numel();
  const auto pinned = at::TensorOptions().device(at::kCPU).pinned_memory(true);
  const int64_t capacity = std::min(n, chunk * kMaxChunks);
  auto indices = at::empty({2, capacity}, pinned.dtype(at::kLong));
  auto payload = at::empty({capacity, width}, pinned.dtype(at::kByte));
  auto *host_rows = indices.data_ptr<int64_t>();
  auto *host_ids = host_rows + capacity;
  auto *data = reinterpret_cast<char *>(payload.data_ptr<uint8_t>());
  const auto *source = static_cast<const char *>(values.data_ptr());
  std::array<at::cuda::CUDAEvent, kMaxChunks> copied;

  ready.block(writer);
  try {
    for (int64_t base = 0; base < n; base += capacity) {
      const auto count = std::min(capacity, n - base);
      C10_CUDA_CHECK(cudaMemcpyAsync(
          host_rows, rows.data_ptr<int64_t>() + base, count * sizeof(int64_t),
          cudaMemcpyDeviceToHost, writer));
      C10_CUDA_CHECK(cudaMemcpyAsync(
          host_ids, table_ids.data_ptr<int64_t>() + base, count * sizeof(int64_t),
          cudaMemcpyDeviceToHost, writer));
      for (int64_t offset = 0; offset < count; offset += chunk) {
        const auto length = std::min(chunk, count - offset);
        C10_CUDA_CHECK(cudaMemcpyAsync(
            data + offset * width, source + (base + offset) * width,
            length * width, cudaMemcpyDeviceToHost, writer));
        copied[offset / chunk].record(writer);
      }
      for (int64_t offset = 0; offset < count; offset += chunk) {
        copied[offset / chunk].synchronize();
        scatter(tables, host_rows + offset, host_ids + offset,
                data + offset * width, std::min(chunk, count - offset), width);
      }
    }
  } catch (...) {
    // Later copies must finish before the pinned buffers leave scope.
    writer.synchronize();
    throw;
  }
}
} // namespace dyn_emb
