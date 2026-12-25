// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "types.cuh"
#include <cooperative_groups.h>
#include <cub/block/block_radix_sort.cuh>

namespace dyn_emb::inclusive {
// All statuses from Empty onwards represent an admitted storage miss.
enum ProbeStatus : uint8_t { Skipped, Hit, Empty, Reclaimed, Full, NoCapacity };

namespace ordered {
namespace cg = cooperative_groups;
using Warp = cg::thread_block_tile<32, cg::thread_block>;
using Bucket = LinearBucket<uint64_t>;

// The group owner hands off its remaining requests only after the bucket
// fills. No two entries can refer to the same bucket. Queue order is immaterial.
struct FullBuckets {
  int64_t *starts;
  int64_t *count;
  static constexpr int kMinRequests = 8;
  static constexpr int kThreads = 128;
  static constexpr int kMaxWidth = 1024;

  __device__ void enqueue(int64_t begin) const {
    if (threadIdx.x % 32 == 0)
      starts[atomicAdd(count, int64_t{1})] = begin;
  }
};

// Cache backward can release an earlier batch's pin on another stream.
// Storage has no pins and excludes its protected keys with LockedKey.
__device__ inline bool pinned(int32_t *pins, int64_t slot) {
  return pins && cuda::atomic_ref<int32_t, cuda::thread_scope_device>(pins[slot])
                     .load(cuda::memory_order_relaxed) != 0;
}

// The warp at the first position of each group owns the whole bucket.
struct BucketGroup {
  const int64_t *buckets, *order;
  int64_t begin, n, id;

  __device__ bool contains(int64_t j) const {
    return j < n && buckets[j] == id;
  }
};

template <class Compare>
__device__ int64_t victim(Warp warp, Bucket b, int32_t *pins = nullptr,
                          uint64_t now = 0) {
  auto best = Compare::worst();
  int64_t slot = -1;
  for (int64_t s = warp.thread_rank(); s < b.capacity(); s += 32) {
    if (b.is_locked(s) || pinned(pins, s))
      continue;
    const auto rank = Compare{}.rank(b.scores(s), now);
    if (Compare::less(rank, best)) {
      best = rank;
      slot = s;
    }
  }
  for (int step = 16; step; step /= 2) {
    const auto other = warp.shfl_down(best, step);
    const auto pos = warp.shfl_down(slot, step);
    if (Compare::less(other, best) ||
        (!Compare::less(best, other) && pos >= 0 && pos < slot)) {
      best = other;
      slot = pos;
    }
  }
  return warp.shfl(slot, 0);
}

// The blocked input order is slot order. Stable radix passes give exactly the
// same victims as repeated minimum reductions, including ties. Locked slots
// and the comparator's worst value sort last and have no assignable slot.
template <int Items> struct VictimOrder {
  using Sort = cub::BlockRadixSort<ScoreType, FullBuckets::kThreads, Items, int>;
  using Scratch = typename Sort::TempStorage;
  int slots[Items];

  __device__ void rank(Bucket b, Scratch &scratch, int32_t *pins = nullptr) {
    const bool dual = b.num_scores() == 2;
    const auto first = *b.scores(0);
    const auto first_freq = dual ? *b.scores(0, 1) : 0;
    ScoreType scores[Items];
    bool uniform = true;
#pragma unroll
    for (int j = 0; j < Items; ++j) {
      int64_t s = threadIdx.x * Items + j;
      bool valid = s < b.capacity() && !b.is_locked(s) && !pinned(pins, s);
      const auto score = valid ? *b.scores(s) : UINT64_MAX;
      const auto freq = dual && valid ? *b.scores(s, 1) : UINT64_MAX;
      valid = score != UINT64_MAX || freq != UINT64_MAX;
      scores[j] = score;
      slots[j] = valid ? int(s) : -1;
      uniform &= valid && score == first && (!dual || freq == first_freq);
    }
    // Equal unprotected scores are already in the desired order.
    if (__syncthreads_and(uniform))
      return;
    Sort(scratch).Sort(scores, slots);
    if (dual) {
      // Timestamp is the secondary key. Keep its order for equal frequencies.
      __syncthreads();
#pragma unroll
      for (int j = 0; j < Items; ++j)
        scores[j] = slots[j] < 0 ? UINT64_MAX : *b.scores(slots[j], 1);
      Sort(scratch).Sort(scores, slots);
    }
    __syncthreads();
  }
};

} // namespace ordered
} // namespace dyn_emb::inclusive
