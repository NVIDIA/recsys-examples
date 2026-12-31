// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "../victim_selection.cuh"
#include "../views.cuh"
#include <cub/block/block_reduce.cuh>
#include <cub/block/block_scan.cuh>

namespace dyn_emb::placement {
namespace {

// Only requests that exhausted the reachable vacancies need an eviction.
// Each active bucket owns one compact interval of victim slots. The interval
// lengths are known on the GPU only, and their sum cannot exceed the batch.
struct CounterEvictions {
  int64_t *request_counts, *active_buckets, *bucket_count, *slot_count, *victim_slots;

  __device__ int64_t request(int64_t id) const {
    const auto rank = atomicAdd(request_counts + id, int64_t{1});
    if (rank == 0)
      active_buckets[atomicAdd(bucket_count, int64_t{1})] = id;
    // Counter slots use -1 for inactive inputs and nonnegative values for
    // protected hits and reservations. The remaining values encode ranks.
    return -2 - rank;
  }

  __device__ void publish(CounterView counter, int64_t i, const Key *keys,
                          const int64_t *tids, const ScoreType *totals) const {
    const auto slot_or_rank = counter.slots[i],
               width = counter.map.table.bucket_capacity();
    if (slot_or_rank >= 0) {
      auto slot = slot_or_rank % width;
      counter.map.table[slot_or_rank / width].unlock(slot, keys[i]);
    } else if (slot_or_rank < -1) {
      const auto rank = -2 - slot_or_rank;
      if (rank >= width)
        return;
      const auto id = get_home_bucket(counter.map, tids[i], Table::hash(keys[i])).id;
      const auto *victim_offsets = request_counts;
      auto slot = victim_slots[victim_offsets[id] + rank];
      if (slot < 0)
        return;
      // Selection has finished. Every assigned victim has a unique writer.
      auto b = counter.map.table[id];
      *b.digests(slot) = Bucket::key_to_digest(keys[i]);
      *b.scores(slot) = totals[i];
      b.unlock(slot, keys[i]);
    }
  }
};

using CounterBuckets = FullBuckets;

struct MinimumScore {
  __device__ ScoreType operator()(ScoreType a, ScoreType b) const {
    return a < b ? a : b;
  }
};

// Counter scores often tie. When enough eligible slots share the minimum,
// a prefix sum assigns all requested victims without sorting the bucket.
template <int Items>
__device__ bool take_minima(Bucket b, int64_t count, int64_t *out) {
  using Reduce = cub::BlockReduce<ScoreType, CounterBuckets::kThreads>;
  using Scan = cub::BlockScan<int, CounterBuckets::kThreads>;
  __shared__ typename Reduce::TempStorage reduce;
  __shared__ typename Scan::TempStorage scan;
  __shared__ ScoreType minimum;
  ScoreType scores[Items], best = UINT64_MAX;
#pragma unroll
  for (int k = 0; k < Items; ++k) {
    int64_t slot = threadIdx.x * Items + k;
    scores[k] = slot < b.capacity() && !b.is_locked(slot)
                    ? *b.scores(slot) : UINT64_MAX;
    if (scores[k] < best)
      best = scores[k];
  }
  auto result = Reduce(reduce).Reduce(best, MinimumScore{});
  if (threadIdx.x == 0)
    minimum = result;
  __syncthreads();
  int matches = 0;
#pragma unroll
  for (int k = 0; k < Items; ++k)
    matches += scores[k] == minimum;
  int rank, available;
  Scan(scan).ExclusiveSum(matches, rank, available);
  if (available < count)
    return false;
#pragma unroll
  for (int k = 0; k < Items; ++k) {
    if (scores[k] == minimum && rank < count)
      out[rank++] = minimum == UINT64_MAX ? -1 : int(threadIdx.x * Items + k);
  }
  return true;
}

// One block owns the bucket. If the minimum alone is insufficient, the
// first warp handles short lists and larger groups share a single ranking.
template <int Items>
__global__ void select_counter_victims(Table table, CounterEvictions work) {
  auto warp = cooperative_groups::tiled_partition<32>(
      cooperative_groups::this_thread_block());
  using Order = VictimOrder<Items>;
  __shared__ typename Order::Scratch scratch;
  __shared__ int64_t begin, count;
  for (int64_t j = blockIdx.x; j < *work.bucket_count; j += gridDim.x) {
    const auto id = work.active_buckets[j];
    auto b = table[id];
    if (threadIdx.x == 0) {
      count = work.request_counts[id];
      if (count > b.capacity())
        count = b.capacity();
      begin = atomicAdd(work.slot_count, count);
      // Later kernels need the base instead of the request count.
      auto *victim_offsets = work.request_counts;
      victim_offsets[id] = begin;
    }
    __syncthreads();
    const bool wide = b.capacity() > CounterBuckets::kMaxWidth;
    if (!wide && take_minima<Items>(b, count, work.victim_slots + begin)) {
      __syncthreads();
      continue;
    }
    if (wide || count < CounterBuckets::kMinRequests) {
      if (threadIdx.x < 32) {
        for (int64_t rank = 0; rank < count; ++rank) {
          auto slot = select_victim<SingleScoreComparator>(warp, b);
          warp.sync();
          if (warp.thread_rank() == 0) {
            work.victim_slots[begin + rank] = slot;
            if (slot >= 0)
              *b.keys(slot) = Bucket::LockedKey;
          }
          warp.sync();
        }
      }
    } else {
      Order order;
      order.rank(b, scratch);
#pragma unroll
      for (int k = 0; k < Items; ++k) {
        auto rank = threadIdx.x * Items + k;
        if (rank < count)
          work.victim_slots[begin + rank] = order.slots[k];
      }
    }
    __syncthreads();
  }
}

} // namespace
} // namespace dyn_emb::placement
