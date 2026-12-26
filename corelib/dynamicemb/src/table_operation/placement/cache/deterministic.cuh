// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "table_operation/ranked_victims.cuh"
#include "../ordered_probe.cuh"
#include <ATen/cuda/CUDAContext.h>
#include <cub/device/device_radix_sort.cuh>
#include <cub/device/device_select.cuh>
#include <thrust/iterator/counting_iterator.h>

namespace dyn_emb::placement::ordered::cache {

// A miss stays pending until either a main bucket or its table's overflow
// reserves a slot. A skipped miss and an invalid key never enter either list.
constexpr int64_t kPending = -2;

struct Plan {
  bool *hits;
  int64_t *slots;
  Key *previous_keys;
  int64_t *refused;

  // A single warp or block owns this bucket. Keep the digest, score and
  // value intact until the whole batch can commit in finalize_cache_placement.
  __device__ void reserve_slot(Bucket b, int64_t base, int64_t slot,
                               int64_t i) const {
    previous_keys[i] = *b.keys(slot);
    *b.keys(slot) = Bucket::LockedKey;
    slots[i] = base + slot;
  }
};

__global__ void lookup_and_pin(CacheView cache, int64_t n, const Key *keys,
                               const int64_t *tids, const uint8_t *status, Plan out,
                               int64_t *bucket_ids, int64_t *positions,
                               ScoreType *now) {
  const auto i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  // All lanes must participate in find_slot, including the partial warp.
  const auto key = i < n ? keys[i] : Bucket::EmptyKey;
  const bool valid = Bucket::is_valid(key);
  const auto tid = valid ? tids[i] : 0;
  const auto hash = Table::hash(key);
  const auto h = valid ? get_home_bucket(cache.map, tid, hash) : Home{};
  const auto main = find_slot(cache.map.table, h.id, h.capacity, key, hash);
  if (i >= n)
    return;
  if (i == 0)
    *now = ScorePolicy<ScorePolicyType::GlobalTimer>::get(nullptr, 0);
  positions[i] = i;
  bucket_ids[i] = cache.map.table.num_buckets_;
  out.previous_keys[i] = Bucket::EmptyKey;
  out.slots[i] = -1;
  out.hits[i] = false;
  if (!valid)
    return;
  if (!h.capacity) {
    if (status[i] != ProbeStatus::Skipped)
      atomicAdd(out.refused, int64_t{1});
    return;
  }

  int64_t slot = -1;
  if (main >= 0) {
    slot = (h.id - h.first) * cache.map.table.bucket_capacity() + main;
  } else {
    auto b = cache.overflow[tid];
    overflow_find(b, key, cache.overflow_offsets[tid], hash % b.capacity(), &slot);
  }
  if (slot >= 0) {
    cache.pin(tid, slot);
    out.hits[i] = true;
    out.slots[i] = slot;
  } else if (status[i] != ProbeStatus::Skipped) {
    bucket_ids[i] = h.id;
    out.slots[i] = kPending;
  }
}

// For a 1024-slot bucket, ranking once pays off from the second request.
// A single request still uses the warp reduction.
constexpr int kWideMinRequests = 2;

// Stable sorting leaves misses in input order within each main bucket.
// Fill reachable vacancies first. Only a full bucket may replace a live key.
__global__ void reserve_main_slots(CacheView cache, const int *sizes, const Key *keys,
                                   const int64_t *tids, Plan out, int64_t n,
                                   const int64_t *bucket_ids, const int64_t *order,
                                   FullBuckets queue) {
  auto warp = cg::tiled_partition<32>(cg::this_thread_block());
  const auto begin = (int64_t(blockIdx.x) * blockDim.x + threadIdx.x) / 32;
  if (begin >= n)
    return;
  const auto id = bucket_ids[begin];
  if (id == cache.map.table.num_buckets_ || (begin && bucket_ids[begin - 1] == id))
    return;
  const BucketGroup group{bucket_ids, order, begin, n, id};
  auto b = cache.map.table[id];
  const auto tid = tids[order[begin]];
  const auto base = (id - cache.map.offsets[tid]) * b.capacity();
  auto pins = cache.pins + id * b.capacity();
  bool full = sizes[id] == b.capacity();
  for (auto j = begin; group.contains(j); ++j) {
    const auto i = order[j];
    int64_t slot = -1;
    if (!full) {
      slot = first_vacancy(warp, b, Table::hash(keys[i]));
      full = slot < 0;
    }
    if (full) {
      const int threshold = b.capacity() == ranked_victims::kBucketSlots
                                ? kWideMinRequests
                                : FullBuckets::kMinRequests;
      if (queue.starts && group.contains(j + threshold - 1)) {
        queue.enqueue(j);
        return;
      }
      slot = select_victim<SingleScoreComparator>(warp, b, pins);
      if (slot < 0)
        return; // Remaining requests share the same exhausted bucket.
    }
    warp.sync();
    if (warp.thread_rank() == 0)
      out.reserve_slot(b, base, slot, i);
    warp.sync();
  }
}

// Rank once for a long run. Equal timestamps are resolved by physical slot.
// Unassigned requests retain kPending, including runs longer than the bucket.
template <int Items>
__global__ void reserve_main_victims(CacheView cache, const int64_t *tids, Plan out,
                                     int64_t n, const int64_t *bucket_ids,
                                     const int64_t *order, FullBuckets queue) {
  using Rank = VictimOrder<Items>;
  __shared__ typename Rank::Scratch scratch;
  for (int64_t q = blockIdx.x; q < *queue.count; q += gridDim.x) {
    const auto begin = queue.starts[q];
    const auto id = bucket_ids[begin];
    const BucketGroup group{bucket_ids, order, begin, n, id};
    auto b = cache.map.table[id];
    const auto base = (id - cache.map.offsets[tids[order[begin]]]) * b.capacity();
    Rank rank;
    rank.rank(b, scratch, cache.pins + id * b.capacity());
#pragma unroll
    for (int k = 0; k < Items; ++k) {
      const auto j = begin + threadIdx.x * Items + k;
      if (group.contains(j) && rank.slots[k] >= 0)
        out.reserve_slot(b, base, rank.slots[k], order[j]);
    }
    __syncthreads();
  }
}

// Only the bucket owner writes these slots. The stable sort maps victim
// rank directly to the corresponding miss, even when the input mixes tables.
struct RankedReservations {
  Plan out;
  Bucket bucket;
  int64_t base;
  const int64_t *inputs;

  __device__ void put(int rank, int slot, ScoreType score) const {
    if (score != ranked_victims::kNoVictim)
      out.reserve_slot(bucket, base, slot, inputs[rank]);
  }
};

// One block per queued bucket. On H100, four resident blocks per SM
// hide the latency of the score loads and the warp sorting the window.
__global__ void __launch_bounds__(ranked_victims::kThreads, 4)
    reserve_wide_bucket_victims(CacheView cache, const int64_t *tids, Plan out,
                                int64_t n, const int64_t *bucket_ids,
                                const int64_t *order, FullBuckets queue) {
  namespace rv = ranked_victims;
  const auto q = blockIdx.x;
  if (q >= *queue.count)
    return;
  const auto begin = queue.starts[q];
  const auto id = bucket_ids[begin];
  const BucketGroup group{bucket_ids, order, begin, n, id};
  auto b = cache.map.table[id];
  const auto tid = tids[order[begin]];
  const auto base = (id - cache.map.offsets[tid]) * rv::kBucketSlots;
  const RankedReservations dest{out, b, base, order + begin};
  auto pins = cache.pins + id * rv::kBucketSlots;

  // Cap the run at one bucket. Any excess stays pending for overflow.
  int wanted = 0;
  do {
    const int count = __syncthreads_count(
        group.contains(begin + wanted + threadIdx.x));
    wanted += count;
    if (count < rv::kThreads)
      break;
  } while (wanted < rv::kBucketSlots);

  rv::Scores scores;
  rv::Slots slots;
#pragma unroll
  for (int j = 0; j < rv::kSlotsPerThread; ++j) {
    Bucket::Iterator slot = threadIdx.x * rv::kSlotsPerThread + j;
    slots[j] = slot;
    const bool protected_slot = b.is_locked(slot) || pinned(pins, slot);
    scores[j] = protected_slot ? rv::kNoVictim : *b.scores(slot);
  }
  rv::rank_scores(scores, slots, dest, wanted);
}

struct Pending {
  const int64_t *slots;
  __device__ bool operator()(int64_t i) const { return slots[i] == kPending; }
};

// All main buckets of a table share one overflow area. Select in original
// input order, then let one warp per table consume just its own requests.
// As in overflow_find, start at the exact hash slot, not the aligned segment.
__global__ void reserve_overflow_slots(CacheView cache, const Key *keys,
                                       const int64_t *tids, Plan out,
                                       const int64_t *pending, const int64_t *count) {
  auto warp = cg::tiled_partition<32>(cg::this_thread_block());
  const auto tid = (int64_t(blockIdx.x) * blockDim.x + threadIdx.x) / 32;
  if (tid >= cache.overflow.num_buckets_ || !*count)
    return;
  auto b = cache.overflow[tid];
  const auto width = b.capacity();
  auto pins = cache.pins + cache.map.table.capacity() + tid * width;
  const auto lane = warp.thread_rank();
  bool exhausted = false;
  for (int64_t start = 0; start < *count; start += 32) {
    const auto j = start + lane;
    const auto i = j < *count ? pending[j] : -1;
    auto mask = warp.ballot(i >= 0 && tids[i] == tid);
    while (mask) {
      const auto input = warp.shfl(i, __ffs(mask) - 1);
      mask &= mask - 1;
      const auto first = Table::hash(keys[input]) % width;
      int64_t slot = -1;
      // Match the cache's cyclic first-unpinned overflow policy.
      for (int64_t step = 0; !exhausted && step < width; step += 32) {
        const auto offset = step + lane;
        auto s = first + offset;
        if (s >= width)
          s -= width;
        const auto available = warp.ballot(
            offset < width && !b.is_locked(s) && !pinned(pins, s));
        if (available) {
          slot = warp.shfl(s, __ffs(available) - 1);
          break;
        }
      }
      exhausted = slot < 0;
      warp.sync();
      if (!lane) {
        if (exhausted) {
          out.slots[input] = -1;
          atomicAdd(out.refused, int64_t{1});
        } else {
          out.reserve_slot(b, cache.overflow_offsets[tid], slot, input);
        }
      }
      warp.sync();
    }
  }
}

inline void reserve_slots(CacheView cache, const int *sizes, const Tensor &tids,
                          const Key *keys, const uint8_t *status, Plan out,
                          ScoreType *now) {
  const auto n = tids.numel();
  const auto *tids_ptr = tids.data_ptr<int64_t>();
  const auto stream = at::cuda::getCurrentCUDAStream().stream();
  const int64_t buckets = cache.map.table.num_buckets_;
  const auto bits = BucketLayout{buckets, buckets}.sort_bits();
  auto bucket_ids = at::empty_like(tids), positions = at::empty_like(tids);
  auto sorted_bucket_ids = at::empty_like(tids),
       sorted_input_positions = at::empty_like(tids);
  auto counts = at::zeros({2}, tids.options());
  const bool use_victim_ranking =
      buckets > 0 && n >= FullBuckets::kMinRequests &&
      cache.map.table.bucket_capacity_ <= FullBuckets::kMaxWidth;
  // The two sort inputs become scratch for full buckets and overflow.
  FullBuckets queue{use_victim_ranking ? bucket_ids.data_ptr<int64_t>() : nullptr,
                    counts.data_ptr<int64_t>()};
  auto overflow_positions = positions.data_ptr<int64_t>();
  auto num_overflow_requests = counts.data_ptr<int64_t>() + 1;
  auto sort = [&](void *scratch, size_t &bytes) {
    return cub::DeviceRadixSort::SortPairs(
        scratch, bytes, bucket_ids.data_ptr<int64_t>(),
        sorted_bucket_ids.data_ptr<int64_t>(), positions.data_ptr<int64_t>(),
        sorted_input_positions.data_ptr<int64_t>(), n, 0, bits, stream);
  };
  auto select = [&](void *scratch, size_t &bytes) {
    return cub::DeviceSelect::If(scratch, bytes, thrust::counting_iterator<int64_t>(0),
                                 overflow_positions, num_overflow_requests, n,
                                 Pending{out.slots}, stream);
  };
  // Allocate before touching pins. All queue lengths remain on device.
  size_t sort_bytes = 0, select_bytes = 0;
  C10_CUDA_CHECK(sort(nullptr, sort_bytes));
  C10_CUDA_CHECK(select(nullptr, select_bytes));
  auto scratch = at::empty(
      {static_cast<int64_t>(std::max(sort_bytes, select_bytes))},
      tids.options().dtype(at::kByte));

  lookup_and_pin<<<(n + kBlock - 1) / kBlock, kBlock, 0, stream>>>(
      cache, n, keys, tids_ptr, status, out, bucket_ids.data_ptr<int64_t>(),
      positions.data_ptr<int64_t>(), now);
  DEMB_CUDA_KERNEL_LAUNCH_CHECK();
  C10_CUDA_CHECK(sort(scratch.data_ptr(), sort_bytes));
  constexpr int warps = kBlock / 32;
  reserve_main_slots<<<(n + warps - 1) / warps, kBlock, 0, stream>>>(
      cache, sizes, keys, tids_ptr, out, n, sorted_bucket_ids.data_ptr<int64_t>(),
      sorted_input_positions.data_ptr<int64_t>(), queue);
  DEMB_CUDA_KERNEL_LAUNCH_CHECK();
  if (use_victim_ranking) {
    const auto width = cache.map.table.bucket_capacity_;
    const bool wide = width == ranked_victims::kBucketSlots;
    auto replace = width <= FullBuckets::kThreads
                       ? reserve_main_victims<1>
                       : reserve_main_victims<FullBuckets::kMaxWidth /
                                              FullBuckets::kThreads>;
    if (wide)
      replace = reserve_wide_bucket_victims;

    // At most one queued run per bucket. The actual count stays on device.
    const auto grid = wide
        ? std::min<int64_t>(buckets, n / kWideMinRequests)
        : std::min<int64_t>(
              n / FullBuckets::kMinRequests,
              8 * at::cuda::getCurrentDeviceProperties()->multiProcessorCount);
    const int threads = wide ? ranked_victims::kThreads : FullBuckets::kThreads;
    replace<<<grid, threads, 0, stream>>>(
        cache, tids_ptr, out, n, sorted_bucket_ids.data_ptr<int64_t>(),
        sorted_input_positions.data_ptr<int64_t>(), queue);
    DEMB_CUDA_KERNEL_LAUNCH_CHECK();
  }
  C10_CUDA_CHECK(select(scratch.data_ptr(), select_bytes));
  const auto tables = cache.overflow.num_buckets_;
  if (tables) {
    reserve_overflow_slots<<<(tables + warps - 1) / warps, kBlock, 0, stream>>>(
        cache, keys, tids_ptr, out, overflow_positions, num_overflow_requests);
    DEMB_CUDA_KERNEL_LAUNCH_CHECK();
  }
}

} // namespace dyn_emb::placement::ordered::cache
