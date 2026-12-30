// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "jit/evict_abi.cuh"
#include "jit/evict_comparators.cuh"
#include "../victim_selection.cuh"

namespace dyn_emb::placement::ordered {

// Each bucket has one owner. Lock the chosen slot until ordered publication,
// just as for a vacancy. Retained keys are compacted later in input order.
__device__ inline void assign_victim(const OrderedPlacementVictims &p,
                                     Bucket b, int64_t id, int64_t i,
                                     int64_t slot) {
  p.status[i] = ProbeStatus::Full;
  if (slot < 0) {
    p.slots[i] = -(id + 1);
    return;
  }
  if (p.displaced)
    p.displaced[i] = *b.keys(slot);
  *b.keys(slot) = Bucket::LockedKey;
  const auto flat = id * p.width + slot;
  p.slots[i] = flat;
  p.output_rows[i] =
      p.rows ? p.rows[flat] : flat - p.offsets[p.tids[i]] * p.width;
}

// Stable radix sort preserves physical slot order for equal ranks. Treat
// signed zeros as equal and exclude the comparator's worst rank, just as
// select_victim() does.
template <int Items>
__device__ void rank_custom_bucket(const OrderedPlacementVictims &p,
                                   BucketGroup group, Bucket b) {
  using Sort = cub::BlockRadixSort<double, FullBuckets::kThreads, Items, int>;
  __shared__ typename Sort::TempStorage scratch;
  double ranks[Items];
  int slots[Items];
#pragma unroll
  for (int k = 0; k < Items; ++k) {
    int64_t slot = threadIdx.x * Items + k;
    const auto worst = UserFnComparator::worst();
    const auto rank = slot < p.width && !b.is_locked(slot)
                          ? UserFnComparator{}.rank(b.scores(slot), *p.now)
                          : worst;
    ranks[k] = rank == 0.0 ? 0.0 : rank;
    slots[k] = rank < worst ? int(slot) : -1;
  }
  Sort(scratch).Sort(ranks, slots);
#pragma unroll
  for (int k = 0; k < Items; ++k) {
    const auto j = group.begin + threadIdx.x * Items + k;
    if (group.contains(j))
      assign_victim(p, b, group.id, group.order[j], slots[k]);
  }
  for (auto j = group.begin + blockDim.x * Items + threadIdx.x;
       group.contains(j); j += blockDim.x)
    assign_victim(p, b, group.id, group.order[j], -1);
}

__device__ inline void replace_custom_victims(const OrderedPlacementVictims &p) {
  const Table table(p.storage, p.num_buckets, p.width, 2);
  auto warp = cg::tiled_partition<32>(cg::this_thread_block());
  for (int64_t q = blockIdx.x; q < *p.count; q += gridDim.x) {
    const auto begin = p.starts[q];
    const BucketGroup group{p.buckets, p.order, begin, p.n, p.buckets[begin]};
    auto b = table[group.id];
    if (p.width <= FullBuckets::kMaxWidth &&
        group.contains(begin + FullBuckets::kMinRequests - 1)) {
      if (p.width <= FullBuckets::kThreads)
        rank_custom_bucket<1>(p, group, b);
      else
        rank_custom_bucket<FullBuckets::kMaxWidth / FullBuckets::kThreads>(
            p, group, b);
    } else if (threadIdx.x < 32) {
      for (auto j = begin; group.contains(j); ++j) {
        const auto slot =
            select_victim<UserFnComparator>(warp, b, nullptr, *p.now);
        warp.sync();
        if (warp.thread_rank() == 0)
          assign_victim(p, b, group.id, p.order[j], slot);
        warp.sync();
      }
    }
    __syncthreads();
  }
}

} // namespace dyn_emb::placement::ordered
