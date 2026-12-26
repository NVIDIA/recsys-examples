// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstdint>
#include <cuda_runtime_api.h>

namespace dyn_emb {
struct ReadTable {
  int64_t host_base, cache_base, host_rows, cache_rows;
};

void plan_host_reads(const ReadTable *tables, int64_t num_tables, int64_t row_bytes,
                     const int64_t *rows, const int64_t *tids, const int64_t *slots,
                     int64_t *sources, int64_t *destinations, int64_t n,
                     cudaStream_t stream);
void scatter_host_reads(const char *stage, const int64_t *destinations,
                        int64_t row_bytes, int64_t n, cudaStream_t stream);
} // namespace dyn_emb
