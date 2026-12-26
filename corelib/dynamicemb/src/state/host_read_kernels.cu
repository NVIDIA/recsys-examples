// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0
#include "host_read.h"
#include <algorithm>
#include <c10/cuda/CUDAException.h>
#include <c10/macros/Macros.h>

namespace dyn_emb {
namespace {
__global__ void resolve_host_read_addresses(const ReadTable *tables, int64_t nt,
                                            int64_t width, const int64_t *rows,
                                            const int64_t *tids,
                                            const int64_t *slots, int64_t *src,
                                            int64_t *dst, int64_t n) {
  for (int64_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n;
       i += gridDim.x * blockDim.x) {
    if (rows[i] < 0 || slots[i] < 0) {
      src[i] = dst[i] = 0;
      continue;
    }
    CUDA_KERNEL_ASSERT(tids[i] >= 0 && tids[i] < nt);
    const auto table = tables[tids[i]];
    CUDA_KERNEL_ASSERT(rows[i] < table.host_rows &&
                       slots[i] < table.cache_rows);
    src[i] = table.host_base + rows[i] * width;
    dst[i] = table.cache_base + slots[i] * width;
  }
}

__global__ void scatter_staged_rows_to_cache(const int4 *stage,
                                             const int64_t *dst,
                                             int64_t vectors, int64_t n) {
  const int thread = blockIdx.x * blockDim.x + threadIdx.x;
  for (int64_t i = thread / 32; i < n; i += gridDim.x * blockDim.x / 32) {
    auto *row = reinterpret_cast<int4 *>(dst[i]);
    if (row) {
      for (int j = threadIdx.x % 32; j < vectors; j += 32)
        row[j] = stage[i * vectors + j];
    }
  }
}
} // namespace

void plan_host_reads(const ReadTable *tables, int64_t nt, int64_t width,
                     const int64_t *rows, const int64_t *tids,
                     const int64_t *slots, int64_t *src, int64_t *dst,
                     int64_t n, cudaStream_t stream) {
  resolve_host_read_addresses<<<std::min<int64_t>(1024, (n + 255) / 256), 256,
                                0, stream>>>(tables, nt, width, rows, tids,
                                             slots, src, dst, n);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void scatter_host_reads(const char *stage, const int64_t *dst, int64_t width,
                        int64_t n, cudaStream_t stream) {
  scatter_staged_rows_to_cache<<<std::min<int64_t>(264, (n + 3) / 4), 128, 0,
                                 stream>>>(
      reinterpret_cast<const int4 *>(stage), dst, width / sizeof(int4), n);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}
} // namespace dyn_emb
