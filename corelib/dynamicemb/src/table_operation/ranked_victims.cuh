/******************************************************************************
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
All rights reserved. # SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
******************************************************************************/

// Victim selection for a full cache bucket, done once per bucket instead of
// once per inserting key.
//
// The plain evictor (DefaultEvictor, BucketT::reduce) scans every slot of the
// bucket for each key that finds it full: a batch with n inserts into a cache
// with B buckets reads about n * capacity scores, and the n scans of one bucket
// all read the same capacity scores. When the batch is large against the cache
// (n >> B) it is cheaper to rank each bucket's victims once:
//
//   1. rank_bucket_victims: one block per bucket finds the kRankedPerBucket
//      evictable slots with the lowest (score, slot) (see "Ranking a bucket").
//   2. RankedBucketEvictor: the k-th key that finds a bucket full takes the
//      bucket's k-th oldest victim (an atomic ticket), as if the keys had been
//      inserted one after the other in ticket order.
//
// The ranking is a snapshot. Everything that can have changed since is
// rechecked by the shared insert() once it holds the victim's lock (its pin
// count and its score); a victim that fails the recheck makes the key ask
// again. When a bucket's list is used up, or the ticket's victim is no longer
// evictable, the key falls back to the plain scan, so the result is always a
// valid victim whatever the batch looks like.
//
// Scope: single-word scores in 1024-slot buckets (the cache's layout), where a
// slot's score alone orders the victims. See use_ranked_victims().

#pragma once

#include "kernels.cuh"

#include <cub/cub.cuh>

namespace dyn_emb {

namespace ranked_victims {

constexpr int kThreads = 256;
constexpr int kSlotsPerThread = 4;
constexpr int kBucketSlots = kThreads * kSlotsPerThread; // 1024
constexpr int kSlotBits = 10;                            // log2(kBucketSlots)
static_assert(kBucketSlots == (1 << kSlotBits));
// Victims kept per bucket. A bucket normally takes a few inserts of one batch;
// the rare bucket that takes more falls back to the scan for the rest.
constexpr int kRankedPerBucket = 32;
static_assert(kRankedPerBucket <= kThreads);
// An empty list entry: no victim, and the score no real slot has.
constexpr ScoreType kNoVictim = UINT64_MAX;

// The ranking of all buckets of one table, in the temporary tensors the
// launcher allocates for the call.
struct Ranking {
  unsigned long long *tickets; // [buckets]: how many victims were handed out
  int *slots;                  // [buckets * kRankedPerBucket]: oldest first
  ScoreType *scores;           // same shape: the score of that slot
};

// Whether a call is worth ranking, and its ranking possible at all.
// - The layout must be the one the ranking kernel reads.
// - Its cost is proportional to the cache (one ranking per bucket), the scans
//   it replaces to the batch (one scan per insert); it pays when each bucket
//   takes more than one insert. kInsertsPerBucket is the margin, to be tuned by
//   measurement.
inline bool use_ranked_victims(int64_t num_inserts, int64_t num_buckets,
                               int64_t bucket_capacity, int64_t num_scores,
                               bool has_pin_counter) {
  constexpr int64_t kMinInserts = 4096;
  constexpr int64_t kInsertsPerBucket = 4;
  return bucket_capacity == kBucketSlots && num_scores == 1 &&
         has_pin_counter && num_inserts >= kMinInserts && num_buckets > 0 &&
         num_buckets <= num_inserts / kInsertsPerBucket;
}

// ---- Ranking a bucket ------------------------------------------------------
//
// The block holds the bucket's 1024 slots, kSlotsPerThread consecutive slots
// per thread (so that a stable sort keeps slot order among equal scores); the
// score of a slot that cannot be evicted is kNoVictim, which sorts last.
//
// The goal is the kRankedPerBucket lowest (score, slot) pairs. A cache's scores
// are timestamps, so they are clustered, and three ways to rank are tried from
// the cheapest to the general one. Each of the first two returns false, to every
// thread of the block, when the bucket's scores do not suit it.

using Scores = ScoreType[kSlotsPerThread];
using Slots = int[kSlotsPerThread];

// Writes the victim of rank `rank` (thread `rank` of the block holds it).
__device__ inline void put_victim(const Ranking &ranking, int64_t bucket_id,
                                  int rank, int slot, ScoreType score) {
  const int64_t at = bucket_id * kRankedPerBucket + rank;
  ranking.slots[at] = slot;
  ranking.scores[at] = score;
}

// 1. The window. The oldest slots are close together in score, so take those
// within the lowest 3/64 of the bucket's score span (the window) and sort only
// them, with one warp. If the window holds kRankedPerBucket or more slots, every
// slot older than the k-th of them is in it, so its first kRankedPerBucket are
// the bucket's. Too few slots (the scores are spread out) or more than a warp
// sorts (many are alike): false. The window is sorted by (score, slot), the slot
// in the low bits of the key, the order the plain scan finds ties in.
struct ScoreRange {
  ScoreType lowest, highest;
};
struct MergeScoreRange {
  __device__ ScoreRange operator()(ScoreRange a, ScoreRange b) const {
    return {min(a.lowest, b.lowest), max(a.highest, b.highest)};
  }
};

__device__ bool rank_by_window(const Scores &scores, const Slots &slots,
                               const Ranking &ranking, int64_t bucket_id) {
  constexpr int kLanes = 32;  // the warp that sorts the window
  constexpr int kPerLane = 4; // window entries per lane
  constexpr int kWindowCapacity = kLanes * kPerLane;
  static_assert(kRankedPerBucket % kPerLane == 0 &&
                kRankedPerBucket <= kWindowCapacity);
  using Extent = cub::BlockReduce<ScoreRange, kThreads>;
  using Count = cub::BlockScan<int, kThreads>;
  using WindowSort = cub::WarpMergeSort<uint64_t, kPerLane, kLanes>;
  __shared__ union {
    typename Extent::TempStorage extent;
    typename Count::TempStorage count;
    typename WindowSort::TempStorage sort;
  } temp;
  __shared__ ScoreRange range;
  __shared__ uint64_t window[kWindowCapacity];

  ScoreRange mine{kNoVictim, 0};
#pragma unroll
  for (int j = 0; j < kSlotsPerThread; ++j) {
    mine.lowest = min(mine.lowest, scores[j]);
    if (scores[j] != kNoVictim)
      mine.highest = max(mine.highest, scores[j]);
  }
  const ScoreRange all = Extent(temp.extent).Reduce(mine, MergeScoreRange{});
  if (threadIdx.x == 0)
    range = all;
  __syncthreads();

  const ScoreType lowest = range.lowest;
  const ScoreType width = lowest == kNoVictim ? 0 : range.highest - lowest;
  const ScoreType cutoff = (width >> 5) + (width >> 6); // 3/64 of the span
  // No evictable slot, or all scores alike (the window would be the bucket), or
  // no room above the score for the slot bits.
  if (width == 0 || cutoff > (UINT64_MAX >> kSlotBits))
    return false;

  bool in_window[kSlotsPerThread];
  int mine_in_window = 0;
#pragma unroll
  for (int j = 0; j < kSlotsPerThread; ++j) {
    in_window[j] = scores[j] != kNoVictim && scores[j] - lowest <= cutoff;
    mine_in_window += in_window[j];
  }
  int first, size;
  Count(temp.count).ExclusiveSum(mine_in_window, first, size);
  if (size < kRankedPerBucket || size > kWindowCapacity)
    return false;

#pragma unroll
  for (int j = 0; j < kSlotsPerThread; ++j)
    if (in_window[j])
      window[first++] = ((scores[j] - lowest) << kSlotBits) | slots[j];
  __syncthreads();

  if (threadIdx.x < kLanes) {
    uint64_t entries[kPerLane];
#pragma unroll
    for (int j = 0; j < kPerLane; ++j) {
      const int at = threadIdx.x * kPerLane + j;
      entries[j] = at < size ? window[at] : UINT64_MAX;
    }
    WindowSort(temp.sort).Sort(entries, cuda::std::less<uint64_t>{});
    // After the sort, lane l holds the ranks l * kPerLane .. +kPerLane - 1.
    if (threadIdx.x < kRankedPerBucket / kPerLane) {
#pragma unroll
      for (int j = 0; j < kPerLane; ++j)
        put_victim(ranking, bucket_id, threadIdx.x * kPerLane + j,
                   static_cast<int>(entries[j] & (kBucketSlots - 1)),
                   lowest + (entries[j] >> kSlotBits));
    }
  }
  return true;
}

// 2. The varying bits. Timestamps of one bucket usually agree in their high
// bits (and some low ones), and differ in a short run of bits. Sorting that run
// alone, as a 32-bit key, is the same order as sorting the whole scores with
// far fewer radix passes. A run of 32 bits or more: false.
struct ScoreBits {
  ScoreType all, any; // AND and OR of the scores: they differ where all != any
};
struct MergeScoreBits {
  __device__ ScoreBits operator()(ScoreBits a, ScoreBits b) const {
    return {a.all & b.all, a.any | b.any};
  }
};

__device__ bool rank_by_varying_bits(const Scores &scores, Slots &slots,
                                     const Ranking &ranking,
                                     int64_t bucket_id) {
  using Merge = cub::BlockReduce<ScoreBits, kThreads>;
  using NarrowSort =
      cub::BlockRadixSort<uint32_t, kThreads, kSlotsPerThread, int>;
  __shared__ union {
    typename Merge::TempStorage merge;
    typename NarrowSort::TempStorage sort;
  } temp;
  __shared__ ScoreType common; // the bits all scores share
  __shared__ int shift, bits;  // the run of bits in which they differ

  ScoreBits mine{UINT64_MAX, 0};
#pragma unroll
  for (int j = 0; j < kSlotsPerThread; ++j) {
    if (scores[j] != kNoVictim) {
      mine.all &= scores[j];
      mine.any |= scores[j];
    }
  }
  const ScoreBits both = Merge(temp.merge).Reduce(mine, MergeScoreBits{});
  if (threadIdx.x == 0) {
    common = both.all;
    // No evictable slot: all == UINT64_MAX, nothing varies.
    const ScoreType varying =
        both.all == UINT64_MAX ? ScoreType{0} : both.all ^ both.any;
    shift = varying ? __ffsll(varying) - 1 : 0;
    bits = varying ? 64 - __clzll(varying) - shift : 0;
  }
  __syncthreads();
  if (bits >= 32)
    return false;

  // The narrow key: the varying run, shifted down. A slot that cannot be
  // evicted gets one above every real key, which the extra sorted bit holds.
  const uint32_t none = uint32_t{1} << bits;
  uint32_t narrow[kSlotsPerThread];
#pragma unroll
  for (int j = 0; j < kSlotsPerThread; ++j)
    narrow[j] = scores[j] == kNoVictim
                    ? none
                    : static_cast<uint32_t>((scores[j] ^ common) >> shift);
  NarrowSort(temp.sort).SortBlockedToStriped(narrow, slots, 0, bits + 1);

  // Striped order: rank r is item r / kThreads of thread r % kThreads, so the
  // first kRankedPerBucket ranks are the first items of the first threads.
  if (threadIdx.x < kRankedPerBucket)
    put_victim(ranking, bucket_id, threadIdx.x, slots[0],
               narrow[0] == none ? kNoVictim
                                 : common | (ScoreType(narrow[0]) << shift));
  return true;
}

// 3. The general case: sort all the 64-bit scores of the bucket.
__device__ void rank_by_full_sort(Scores &scores, Slots &slots,
                                  const Ranking &ranking, int64_t bucket_id) {
  using FullSort =
      cub::BlockRadixSort<ScoreType, kThreads, kSlotsPerThread, int>;
  __shared__ typename FullSort::TempStorage temp;
  FullSort(temp).SortBlockedToStriped(scores, slots);
  if (threadIdx.x < kRankedPerBucket)
    put_victim(ranking, bucket_id, threadIdx.x, slots[0], scores[0]);
}

// One block per bucket: the kRankedPerBucket evictable slots with the lowest
// scores, ties in slot order (the order the plain scan finds them in).
// Evictable = not pinned, and a key that is in the table or was reclaimed.
template <typename Table>
__global__ void __launch_bounds__(kThreads)
    rank_bucket_victims(Table table, const int32_t *__restrict__ pins,
                        Ranking ranking) {
  using Bucket = typename Table::BucketType;

  const int64_t bucket_id = blockIdx.x;
  Bucket bucket = table[bucket_id];
  const int64_t first_slot = bucket_id * kBucketSlots;
  if (threadIdx.x == 0)
    ranking.tickets[bucket_id] = 0;

  ScoreType scores[kSlotsPerThread];
  int slots[kSlotsPerThread];
#pragma unroll
  for (int j = 0; j < kSlotsPerThread; ++j) {
    const int slot = threadIdx.x * kSlotsPerThread + j;
    const auto key =
        reinterpret_cast<typename Bucket::AtomicKey *>(bucket.keys(slot))
            ->load(cuda::std::memory_order_relaxed);
    const bool evictable =
        pins[first_slot + slot] <= 0 &&
        (Bucket::is_valid(key) || key == Bucket::reclaimed_key());
    slots[j] = slot;
    scores[j] = evictable ? *bucket.reduction_score(slot) : kNoVictim;
  }

  if (rank_by_window(scores, slots, ranking, bucket_id) ||
      rank_by_varying_bits(scores, slots, ranking, bucket_id))
    return;
  rank_by_full_sort(scores, slots, ranking, bucket_id);
}

// The evictor that hands out a bucket's ranked victims. Used in place of
// DefaultEvictor by the insert-and-evict kernel; same contract: on entry
// `score` is what a victim has to be below, on success `iter`, `key` and
// `score` are the victim's.
struct RankedBucketEvictor {
  Ranking ranking;

  template <int ReductionGroupSize, int BufferDim, typename Bucket>
  __forceinline__ __device__ bool
  operator()(Bucket &bucket, typename Bucket::Iterator &iter,
             typename Bucket::KeyType &key, ScoreType &score,
             ScoreType *scratch, const int32_t *__restrict__ pins,
             int64_t counter_offset, uint64_t cur_ts) const {
    // counter_offset is the flat index of the bucket's first slot.
    const int64_t bucket_id = counter_offset / kBucketSlots;
    const auto rank = ::atomicAdd(ranking.tickets + bucket_id, 1ULL);
    if (rank < kRankedPerBucket) {
      const int64_t at = bucket_id * kRankedPerBucket + rank;
      const ScoreType victim_score = ranking.scores[at];
      if (victim_score != kNoVictim && victim_score < score) {
        const int slot = ranking.slots[at];
        const auto victim_key =
            reinterpret_cast<typename Bucket::AtomicKey *>(bucket.keys(slot))
                ->load(cuda::std::memory_order_relaxed);
        // Still the key and score that were ranked: take it. insert() locks
        // the slot and rechecks its pin and score before it evicts.
        if ((Bucket::is_valid(victim_key) ||
             victim_key == Bucket::reclaimed_key()) &&
            *bucket.reduction_score(slot) == victim_score) {
          iter = slot;
          key = victim_key;
          score = victim_score;
          return true;
        }
      }
    }
    // The list is used up, or the ranked victim changed since the snapshot (a
    // pin released since may also have freed a better one): scan the bucket.
    return DefaultEvictor{}.template operator()<ReductionGroupSize, BufferDim>(
        bucket, iter, key, score, scratch, pins, counter_offset, cur_ts);
  }
};

} // namespace ranked_victims

} // namespace dyn_emb
