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
// The ranking can be done in two places: by its own kernel over all buckets
// (rank_bucket_victims, the list in global memory), or inside the kernel of
// grouped_evict.cuh, by the block that owns the bucket (the list in shared
// memory, only for the buckets that take inserts).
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

// The victims of one bucket, oldest first: entry r is the slot and the score it
// had when it was ranked.
struct VictimList {
  int *slots;
  ScoreType *scores;

  __device__ void put(int rank, int slot, ScoreType score) const {
    slots[rank] = slot;
    scores[rank] = score;
  }
};

// Whether the ranking kernels can read the table at all: the layout they read.
inline bool can_rank_victims(int64_t bucket_capacity, int64_t num_scores,
                             bool has_pin_counter) {
  return bucket_capacity == kBucketSlots && num_scores == 1 && has_pin_counter;
}

// Whether ranking the buckets of the cache is worth it for a call (what
// rank_bucket_victims does, which ranks all of them).
// - Its cost is proportional to the cache (one ranking per bucket), the scans
//   it replaces to the batch (one scan per insert); it pays when each bucket
//   takes more than one insert. kInsertsPerBucket is the margin, to be tuned by
//   measurement.
inline bool use_ranked_victims(int64_t num_inserts, int64_t num_buckets,
                               int64_t bucket_capacity, int64_t num_scores,
                               bool has_pin_counter) {
  constexpr int64_t kMinInserts = 4096;
  constexpr int64_t kInsertsPerBucket = 4;
  return can_rank_victims(bucket_capacity, num_scores, has_pin_counter) &&
         num_inserts >= kMinInserts && num_buckets > 0 &&
         num_buckets <= num_inserts / kInsertsPerBucket;
}

// ---- Ranking a bucket ------------------------------------------------------
//
// The block holds the bucket's 1024 slots, kSlotsPerThread consecutive slots
// per thread (so that a stable sort keeps slot order among equal scores); the
// score of a slot that cannot be evicted is kNoVictim, which sorts last.
//
// Select the first `wanted` pairs in (score, slot) order. Cache scores
// are timestamps, so they are clustered, and three ways to rank are tried from
// the cheapest to the general one. Each of the first two returns false, to every
// thread of the block, when the bucket's scores do not suit it.

using Scores = ScoreType[kSlotsPerThread];
using Slots = int[kSlotsPerThread];

// The ordinary path records a list for later claims. An ordered bucket
// already knows the input at each rank and can reserve that slot directly.
template <class Output>
__device__ inline void put_victim(const Output &list, int wanted, int rank,
                                  int slot, ScoreType score) {
  if (rank < wanted)
    list.put(rank, slot, score);
}

// 1. The window. The oldest slots are close together in score, so take those
// within the lowest 3/64 of the bucket's score span (the window) and sort only
// them, with one warp. When the window contains at least the requested number
// of slots, its first `wanted` entries are also the first in the whole bucket.
// Fall back if there are too few entries or more than a warp can sort.
// The window is sorted by (score, slot), the slot
// in the low bits of the key, the order the plain scan finds ties in.
struct ScoreRange {
  ScoreType lowest, highest;
};
struct MergeScoreRange {
  __device__ ScoreRange operator()(ScoreRange a, ScoreRange b) const {
    return {min(a.lowest, b.lowest), max(a.highest, b.highest)};
  }
};

template <class Output>
__device__ inline bool rank_by_window(const Scores &scores, const Slots &slots,
                                      const Output &list, int wanted) {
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
  if (size < wanted || size > kWindowCapacity)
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
#pragma unroll
    for (int j = 0; j < kPerLane; ++j)
      put_victim(list, wanted, threadIdx.x * kPerLane + j,
                 static_cast<int>(entries[j] & (kBucketSlots - 1)),
                 lowest + (entries[j] >> kSlotBits));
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

template <class Output>
__device__ inline bool rank_by_varying_bits(const Scores &scores, Slots &slots,
                                            const Output &list, int wanted) {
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

  // Striped order: rank r is item r / kThreads of thread r % kThreads.
#pragma unroll
  for (int j = 0; j < kSlotsPerThread; ++j)
    put_victim(list, wanted, j * kThreads + threadIdx.x, slots[j],
               narrow[j] == none ? kNoVictim
                                 : common | (ScoreType(narrow[j]) << shift));
  return true;
}

// 3. The general case: sort all the 64-bit scores of the bucket.
template <class Output>
__device__ inline void rank_by_full_sort(Scores &scores, Slots &slots,
                                         const Output &list, int wanted) {
  using FullSort =
      cub::BlockRadixSort<ScoreType, kThreads, kSlotsPerThread, int>;
  __shared__ typename FullSort::TempStorage temp;
  FullSort(temp).SortBlockedToStriped(scores, slots);
#pragma unroll
  for (int j = 0; j < kSlotsPerThread; ++j)
    put_victim(list, wanted, j * kThreads + threadIdx.x, slots[j], scores[j]);
}

// Both the snapshot and ordered placement rank in physical slot order.
// The caller masks ineligible slots with kNoVictim before entering.
template <class Output>
__device__ inline void rank_scores(Scores &scores, Slots &slots,
                                   const Output &list, int wanted) {
  if (rank_by_window(scores, slots, list, wanted) ||
      rank_by_varying_bits(scores, slots, list, wanted))
    return;
  rank_by_full_sort(scores, slots, list, wanted);
}

// The block's `wanted` (at most kBucketSlots) evictable slots of the
// bucket with the lowest scores, ties in slot order (the order the plain scan
// finds them in), in `list`. Evictable = not pinned, and a key that is in the
// table or was reclaimed. Called by all the threads of a block of kThreads; the
// list has room for `wanted` entries, and an entry past the evictable slots is
// kNoVictim. The block has to be synchronized before the list is read.
template <typename Table>
__device__ void rank_bucket(const Table &table, int64_t bucket_id,
                            const int32_t *__restrict__ pins,
                            const VictimList &list, int wanted) {
  using Bucket = typename Table::BucketType;

  Bucket bucket = table[bucket_id];
  const int64_t first_slot = bucket_id * kBucketSlots;

  ScoreType scores[kSlotsPerThread];
  int slots[kSlotsPerThread];
#pragma unroll
  for (int j = 0; j < kSlotsPerThread; ++j) {
    const int slot = threadIdx.x * kSlotsPerThread + j;
    const auto key =
        reinterpret_cast<typename Bucket::AtomicKey *>(bucket.keys(slot))
            ->load(cuda::std::memory_order_relaxed);
    const bool evictable =
        load_pin_count(pins, first_slot + slot) <= 0 &&
        (Bucket::is_valid(key) || key == Bucket::reclaimed_key());
    slots[j] = slot;
    scores[j] = evictable ? *bucket.reduction_score(slot) : kNoVictim;
  }

  rank_scores(scores, slots, list, wanted);
}

// One block per bucket, the ranking of every bucket into the global lists.
template <typename Table>
__global__ void __launch_bounds__(kThreads)
    rank_bucket_victims(Table table, const int32_t *__restrict__ pins,
                        Ranking ranking) {
  const int64_t bucket_id = blockIdx.x;
  if (threadIdx.x == 0)
    ranking.tickets[bucket_id] = 0;
  rank_bucket(table, bucket_id, pins,
              VictimList{ranking.slots + bucket_id * kRankedPerBucket,
                         ranking.scores + bucket_id * kRankedPerBucket},
              kRankedPerBucket);
}

// The victim of the ticket `rank` of a bucket: the rank-th oldest of the
// `listed` ranked, if it is still what was ranked. On success `iter`, `key` and
// `score` are the victim's (insert() locks the slot and rechecks its pin and
// score before it evicts).
template <typename Bucket>
__device__ bool take_listed_victim(Bucket &bucket, const VictimList &list,
                                   int listed, unsigned long long rank,
                                   typename Bucket::Iterator &iter,
                                   typename Bucket::KeyType &key,
                                   ScoreType &score) {
  if (rank >= listed)
    return false;
  const ScoreType victim_score = list.scores[rank];
  if (victim_score == kNoVictim || victim_score >= score)
    return false;
  const int slot = list.slots[rank];
  const auto victim_key =
      reinterpret_cast<typename Bucket::AtomicKey *>(bucket.keys(slot))
          ->load(cuda::std::memory_order_relaxed);
  if ((Bucket::is_valid(victim_key) || victim_key == Bucket::reclaimed_key()) &&
      *bucket.reduction_score(slot) == victim_score) {
    iter = slot;
    key = victim_key;
    score = victim_score;
    return true;
  }
  return false;
}

// The evictors that hand out a bucket's ranked victims. They are used in place
// of DefaultEvictor by the insert-and-evict kernels; same contract: on entry
// `score` is what a victim has to be below, on success `iter`, `key` and
// `score` are the victim's. The k-th key that asks takes the k-th victim. When
// the list is used up, or the ranked victim changed since the snapshot (a pin
// released since may also have freed a better one), the key scans the bucket.

// For the ranking of rank_bucket_victims: the lists and tickets of all buckets,
// in global memory.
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
    const VictimList list{ranking.slots + bucket_id * kRankedPerBucket,
                          ranking.scores + bucket_id * kRankedPerBucket};
    if (take_listed_victim(bucket, list, kRankedPerBucket, rank, iter, key,
                           score))
      return true;
    return DefaultEvictor{}.template operator()<ReductionGroupSize, BufferDim>(
        bucket, iter, key, score, scratch, pins, counter_offset, cur_ts);
  }
};

// For the ranking of one block: the list and the ticket counter of the bucket
// the block works on, in shared memory.
struct BlockRankedEvictor {
  unsigned long long *ticket;
  VictimList list;
  int listed;

  template <int ReductionGroupSize, int BufferDim, typename Bucket>
  __forceinline__ __device__ bool
  operator()(Bucket &bucket, typename Bucket::Iterator &iter,
             typename Bucket::KeyType &key, ScoreType &score,
             ScoreType *scratch, const int32_t *__restrict__ pins,
             int64_t counter_offset, uint64_t cur_ts) const {
    const auto rank = ::atomicAdd(ticket, 1ULL);
    if (take_listed_victim(bucket, list, listed, rank, iter, key, score))
      return true;
    return DefaultEvictor{}.template operator()<ReductionGroupSize, BufferDim>(
        bucket, iter, key, score, scratch, pins, counter_offset, cur_ts);
  }
};

// For the ranking of a batch sorted by bucket (bucket_sorted_evict.cuh): the
// list of a bucket has one entry per key the batch has for it (at most the
// bucket's slots). A key takes the next victim that is still what was ranked (the
// ranking is a snapshot, and a victim that changed is skipped). When the list has
// none left for it -- it ranked fewer evictable slots than the bucket has keys,
// and a pin that a backward on another stream released since may have freed a
// slot it does not list -- the key scans the bucket, as for the other evictors.
// Only a bucket that has nothing to evict for it, now, is Busy (every slot
// pinned, say), the same as for the scan.
struct SortedRankedEvictor {
  const int *bucket_start;    // [buckets]: where the bucket's list starts
  const int *bucket_keys;     // [buckets]: how many keys the batch has for it
  unsigned long long *tickets; // [buckets]: victims handed out
  int *slots;                 // the lists of all buckets, one after the other
  ScoreType *scores;

  template <int ReductionGroupSize, int BufferDim, typename Bucket>
  __forceinline__ __device__ bool
  operator()(Bucket &bucket, typename Bucket::Iterator &iter,
             typename Bucket::KeyType &key, ScoreType &score,
             ScoreType *scratch, const int32_t *__restrict__ pins,
             int64_t counter_offset, uint64_t cur_ts) const {
    const int64_t bucket_id = counter_offset / kBucketSlots;
    const int keys = bucket_keys[bucket_id];
    const int listed = keys < kBucketSlots ? keys : kBucketSlots;
    const VictimList list{slots + bucket_start[bucket_id],
                          scores + bucket_start[bucket_id]};
    for (;;) {
      const auto rank = ::atomicAdd(tickets + bucket_id, 1ULL);
      if (rank >= listed || list.scores[rank] == kNoVictim)
        break;
      if (take_listed_victim(bucket, list, listed, rank, iter, key, score))
        return true;
    }
    return DefaultEvictor{}.template operator()<ReductionGroupSize, BufferDim>(
        bucket, iter, key, score, scratch, pins, counter_offset, cur_ts);
  }
};

} // namespace ranked_victims

} // namespace dyn_emb
