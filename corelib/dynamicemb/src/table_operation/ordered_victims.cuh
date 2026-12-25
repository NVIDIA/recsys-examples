// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "inclusive_table_view.cuh"
#include <cub/block/block_radix_sort.cuh>

namespace dyn_emb::inclusive::ordered {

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

} // namespace dyn_emb::inclusive::ordered
