// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "../counts.cuh"
#include "../views.cuh"
#include "../probe.cuh"
#include <cub/block/block_reduce.cuh>
#include <cub/block/block_scan.cuh>

namespace dyn_emb::placement {
namespace {
// No value has been overwritten during reservation. If any input was refused,
// restore *all* reservations and release this call's hit pins, including on a
// different bucket. Older batches retain their own pins.
__device__ void finalize_cache_slot(int64_t i, CacheView cache, int *sizes,
                                    int *overflow_sizes, const int64_t *tids, int64_t n,
                                    const bool *hits, const int64_t *slots,
                                    const Key *keys, const Key *previous_keys,
                                    const int64_t *refused,
                                    const ScoreType *batch_time) {
  if (i >= n || slots[i] < 0)
    return;
  const auto tid = tids[i], slot = slots[i];
  bool overflow = slot >= cache.overflow_offsets[tid];
  const auto w =
      overflow ? cache.overflow.bucket_capacity() : cache.map.table.bucket_capacity();
  int64_t id = overflow ? tid : cache.map.offsets[tid] + slot / w;
  auto b = overflow ? cache.overflow[id] : cache.map.table[id];
  int64_t s = overflow ? slot - cache.overflow_offsets[tid] : slot % w;
  auto pin = cache.pins + (overflow ? cache.map.table.capacity() : 0) + id * w + s;
  if (*refused) {
    if (hits[i])
      atomicAdd(pin, -1);
    else
      b.unlock(s, previous_keys[i]);
    return;
  }
  if (hits[i]) {
    // Ordered lookup deferred the timestamp until every reservation succeeded.
    if (batch_time)
      *b.scores(s) = *batch_time;
    return;
  }
  if (!Bucket::is_valid(previous_keys[i]))
    atomicAdd((overflow ? overflow_sizes : sizes) + id, 1);
  *b.scores(s) = batch_time ? *batch_time : Timer::get(nullptr, i);
  *b.digests(s) = Bucket::key_to_digest(keys[i]);
  atomicAdd(pin, 1);
  b.unlock(s, keys[i]);
}

template <bool CountWork>
__global__ void finalize_cache_placement(
    CacheView cache, int *sizes, int *overflow_sizes, const int64_t *tids, int64_t n,
    const bool *hits, const int64_t *slots, const Key *keys, const Key *previous_keys,
    const int64_t *refused, const uint8_t *status, uint64_t *block_counts,
    const ScoreType *batch_time) {
  const int64_t i = int64_t(blockIdx.x) * kBlock + threadIdx.x;
  finalize_cache_slot(i, cache, sizes, overflow_sizes, tids, n, hits, slots, keys,
                      previous_keys, refused, batch_time);
  if constexpr (CountWork) {
    // Hits, refusals and the partial final block all participate in the reduction.
    using Reduce = cub::BlockReduce<uint64_t, kBlock>;
    __shared__ typename Reduce::TempStorage scratch;
    const auto flags =
        i < n ? pack_worklist_flags(hits[i], status[i], previous_keys[i]) : 0;
    const auto counts = Reduce(scratch).Sum(flags);
    if (threadIdx.x == 0)
      block_counts[blockIdx.x] = counts;
  }
}

// One CTA per list scans the much smaller array of block histograms. The
// final totals share the storage op's refusal and eviction count readback.
constexpr int kScanThreads = 256;
__global__ void scan_placement_counts(const uint64_t *packed, int64_t blocks,
                                      int64_t *offsets, int64_t *totals) {
  const int list = blockIdx.x;
  using Scan = cub::BlockScan<int64_t, kScanThreads>;
  __shared__ typename Scan::TempStorage scratch;
  int64_t base = 0;
  for (int64_t tile = 0; tile < blocks; tile += kScanThreads) {
    const auto i = tile + threadIdx.x;
    int64_t count = i < blocks ? (packed[i] >> (8 * list)) & 255 : 0;
    int64_t prefix, sum;
    Scan(scratch).ExclusiveSum(count, prefix, sum);
    if (i < blocks)
      offsets[list * blocks + i] = base + prefix;
    base += sum;
    __syncthreads();
  }
  if (threadIdx.x == 0)
    totals[list] = base;
}
} // namespace
} // namespace dyn_emb::placement
