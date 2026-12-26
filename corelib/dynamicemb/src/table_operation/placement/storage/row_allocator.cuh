// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "types.cuh"
#include "../counts.cuh"
#include "../probe.cuh"

namespace dyn_emb::placement {
namespace {
// Only successful tile leaders without a reusable row participate. An active
// warp can span tables, so reserve one range per group of matching table IDs.
__device__ int64_t allocate_row(int64_t *counts, int64_t tid) {
  const unsigned peers = __match_any_sync(__activemask(), tid);
  const int lane = threadIdx.x % warpSize;
  const int leader = __ffs(peers) - 1;
  int64_t base = 0;
  if (lane == leader)
    base = atomicAdd(counts + tid, int64_t{__popc(peers)});
  base = __shfl_sync(peers, base, leader);
  return base + __popc(peers & ((1u << lane) - 1));
}

// One thread per key on the low-load path. All threads must reach the
// barriers, including hits, rejected keys and the tail of a partial block.
__device__ void allocate_block_rows(InsertBatch out, int64_t i, int64_t flat,
                                    int64_t tid) {
  __shared__ int requests[kBlock];
  __shared__ int64_t bases[kBlock];
  const int thread = threadIdx.x;
  requests[thread] = 0;
  if (!__syncthreads_or(flat >= 0))
    return;
  int rank = 0;
  if (flat >= 0)
    rank = ::atomicAdd(requests + tid, 1);
  __syncthreads();
  // Each table with requests has exactly one thread reserving its range.
  if (requests[thread])
    bases[thread] = atomicAdd(out.row_counts + thread, int64_t{requests[thread]});
  __syncthreads();
  if (flat >= 0) {
    const int64_t row = bases[tid] + rank;
    CUDA_KERNEL_ASSERT(row < out.row_limits[tid]);
    out.output_rows[i] = out.rows[flat] = row;
  }
}

struct RowRequest {
  int64_t flat = -1;
  int64_t tid = 0;
};

__device__ void record_storage_reservation(Bucket b, int64_t bucket,
                                           int64_t tid, int64_t i, int64_t r,
                                           DigestType digest, ScoreType score,
                                           StorageView storage,
                                           InsertBatch insert,
                                           RowRequest *request) {
  const auto flat = r / 2;
  auto slot = flat - bucket * b.capacity();
  int64_t row = storage.row_from_flat(tid, flat);
  if (insert.rows && row < 0) {
    if (request) {
      *request = {flat, tid};
    } else {
      row = allocate_row(insert.row_counts, tid);
      CUDA_KERNEL_ASSERT(row < insert.row_limits[tid]);
      insert.rows[flat] = row;
    }
  }
  insert.record(i, (r & 1) ? ProbeStatus::Reclaimed : ProbeStatus::Empty, flat,
                score);
  // Remove the stale vacancy from subsequent probes. The key stays locked
  // until all victims have been selected.
  store_digest(b, slot, digest);
  atomicAdd(insert.sizes + bucket, 1);
  insert.output_rows[i] = row;
}
} // namespace
} // namespace dyn_emb::placement
