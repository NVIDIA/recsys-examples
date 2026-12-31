// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "../counts.cuh"
#include "../probe.cuh"
#include "../views.cuh"
#include "table_operation/bucket_sorted_lookup.cuh"
#include "table_operation/ranked_victims.cuh"

namespace dyn_emb::placement {
namespace {
__device__ int64_t claim_remaining(Bucket b, int64_t offset, int64_t hash) {
  const auto first =
      hash % b.capacity() / Bucket::BufferDim * Bucket::BufferDim;
  for (int64_t j = 0; j < b.capacity(); ++j) {
    const auto r = claim_if_vacant(b, offset, (first + j) % b.capacity());
    if (r >= 0)
      return r;
  }
  return kFull;
}

// The probe and pin launches finish before any victim selection (including
// overflow shared between buckets). Sort once and reuse that grouping to rank
// only as many victims as there are eligible misses in each bucket.
__global__ void count_cache_slot_requests(TableView map, const Key *keys,
                                          const int64_t *tids, int64_t n,
                                          const bool *hits,
                                          const uint8_t *status, int *needed) {
  auto i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n && !hits[i] && (status[i] != ProbeStatus::Skipped) &&
      Bucket::is_valid(keys[i])) {
    auto h = get_home_bucket(map, tids[i], Table::hash(keys[i]));
    if (h.capacity)
      atomicAdd(needed + h.id, 1);
  }
}
__global__ void rank_cache_victims(Table table, const int32_t *pins,
                                   const int *sizes, const uint64_t *words,
                                   int bits, const int *starts,
                                   const int *groups, const int *needed,
                                   int *slots, ScoreType *scores) {
  if (blockIdx.x >= *groups)
    return;
  int begin = starts[blockIdx.x];
  int64_t bucket = words[begin] >> bits;
  if (bucket >= table.num_buckets_ || !needed[bucket] ||
      sizes[bucket] != table.bucket_capacity())
    return;
  ranked_victims::rank_bucket(
      table, bucket, pins, {slots + begin, scores + begin},
      min(needed[bucket], ranked_victims::kBucketSlots));
}

template <typename Evictor>
__device__ int64_t claim_cache_slot(Bucket b, int64_t bucket_id, int64_t hash,
                                    bool full, int32_t *pins, ScoreType *scratch,
                                    const Evictor &evictor, Key &previous_key) {
  // KeyTable requires pin counters for caches with overflow. Keep the
  // optional-counter check out of the shared eviction scan's inner loop.
  __builtin_assume(pins != nullptr);
  const auto offset = bucket_id * b.capacity();
  if (!full) {
    auto r = claim_remaining(b, offset, hash);
    if (r >= 0) {
      previous_key = (r & 1) ? Bucket::ReclaimKey : Bucket::EmptyKey;
      return r / 2 - offset;
    }
  }
  int64_t s = 0;
  for (;;) {
    ScoreType score = UINT64_MAX;
    if (!evictor.template operator()<1, 8>(b, s, previous_key, score, scratch, pins,
                                           offset, 0))
      return -1;
    if (b.try_lock(s, previous_key)) {
      if (::atomicAdd(pins + offset + s, 0) == 0)
        return s;
      b.unlock(s, previous_key);
    }
  }
}

__device__ int64_t claim_overflow(Bucket b, int32_t *pins, int64_t hash,
                                  Key &previous_key) {
  for (int64_t j = 0; j < b.capacity(); ++j) {
    int64_t s = (hash % b.capacity() + j) % b.capacity();
    previous_key = reinterpret_cast<Bucket::AtomicKey *>(b.keys(s))->load(
        cuda::memory_order_relaxed);
    if (previous_key != Bucket::LockedKey && !::atomicAdd(pins + s, 0) &&
        b.try_lock(s, previous_key))
      return s;
  }
  return -1;
}

// A vacant slot is safe to reserve during lookup: no input can hit its
// sentinel. Live-key replacement waits until all main and overflow hits are
// pinned.
__global__ void lookup_pin_and_reserve_cache_slots(CacheView cache, const Key *keys,
                                                   const int64_t *tids, int64_t n,
                                                   const uint8_t *status, bool *hits,
                                                   int64_t *slots, Key *previous_keys) {
  const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= n)
    return;
  slots[i] = -1;
  hits[i] = false;
  previous_keys[i] = Bucket::EmptyKey;
  const Key key = keys[i];
  if (!Bucket::is_valid(key))
    return;
  const auto tid = tids[i], hash = Table::hash(key);
  const auto h = get_home_bucket(cache.map, tid, hash);
  if (!h.capacity)
    return;
  auto bucket = cache.map.table[h.id];
  const Probe candidate = probe(bucket, key, hash);
  auto score = Timer::get(nullptr, i);
  const auto hit =
      lookup_slot<Table, 1, ScorePolicyType::GlobalTimer, true, true>(
          cache.map.table, cache.map.offsets, key, tid, hash, score,
          cache.overflow, cache.overflow_offsets, candidate.hit, cache.pins);
  if (hit >= 0) {
    slots[i] = hit;
    hits[i] = true;
  } else if ((status[i] != ProbeStatus::Skipped) && candidate.vacant >= 0) {
    auto slot = candidate.vacant;
    auto previous_key = candidate.original;
    if (bucket.try_lock(slot, previous_key)) {
      previous_keys[i] = previous_key;
      slots[i] = (h.id - h.first) * bucket.capacity() + slot;
    }
  }
}

template <bool Ranked>
__global__ void reserve_pending_cache_slots(
    CacheView cache, const int *sizes, const Key *keys, const int64_t *tids, int64_t n,
    const uint8_t *status, const bool *hits, int64_t *slots, Key *previous_keys,
    int64_t *refused, ranked_victims::SortedRankedEvictor ranked) {
  __shared__ ScoreType scratch[kBlock * 8];
  int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= n)
    return;
  if constexpr (Ranked)
    previous_keys[i] = Bucket::EmptyKey;
  if (hits[i] || slots[i] >= 0 || status[i] == ProbeStatus::Skipped)
    return;
  const auto key = keys[i];
  if (!Bucket::is_valid(key))
    return;
  auto tid = tids[i];
  auto hash = Table::hash(key);
  auto h = get_home_bucket(cache.map, tid, hash);
  Key previous_key;
  int64_t slot = -1;
  if (h.capacity) {
    auto b = cache.map.table[h.id];
    bool full = sizes[h.id] == b.capacity();
    if (Ranked && full)
      slot = claim_cache_slot(b, h.id, hash, true, cache.pins, scratch, ranked,
                              previous_key);
    else
      slot = claim_cache_slot(b, h.id, hash, full, cache.pins, scratch,
                              DefaultEvictor{}, previous_key);
    if (slot >= 0)
      slot += (h.id - h.first) * b.capacity();
    else {
      auto ov = cache.overflow[tid];
      slot = claim_overflow(
          ov, cache.pins + cache.map.table.capacity() + tid * ov.capacity(), hash,
          previous_key);
      if (slot >= 0)
        slot += cache.overflow_offsets[tid];
    }
  }
  if (slot < 0)
    atomicAdd(refused, int64_t{1});
  else
    previous_keys[i] = previous_key;
  slots[i] = slot;
}
} // namespace
} // namespace dyn_emb::placement
