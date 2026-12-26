// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "digest.cuh"
#include "views.cuh"
#include "victim_selection.cuh"

namespace dyn_emb::placement::ordered {
constexpr int kBlock = 128;

// An input can request at most one new slot. Storage bucket IDs stay unchanged
// for the per-table row scan. Counter requests follow, then inactive inputs.
struct BucketLayout {
  int64_t counter_begin;
  int64_t sentinel;

  __host__ int sort_bits() const {
    // Include the sentinel, even when it is a power of two.
    int bits = 1;
    for (auto last = sentinel; last >>= 1;)
      ++bits;
    return bits;
  }
};

// Read all eight vectors before chasing the candidate keys.
__device__ __forceinline__ int find_slot_in_bucket_128(Bucket b, Key key,
                                                       uint32_t target) {
  auto p = bucket_sorted_evict::digest_vectors(b);
  uint32_t bits[4];
#pragma unroll
  for (int j = 0; j < 4; ++j)
    bits[j] = digest_matches(p[j], target) |
              (digest_matches(p[j + 4], target) << 4);
  int hit = -1;
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    int slot = verify_matches(b, key, bits[j], j * 16, 64);
    if (slot >= 0)
      hit = slot;
  }
  return hit;
}

// Each lane owns one query. Only the unresolved queries borrow the other
// lanes to scan their bucket. As in cache lookup, each lane checks 16 slots
// in each half. Broadcast the bucket as well as the key to avoid a pre-sort.
__device__ __forceinline__ int find_slot_in_bucket_1024(Table table, int64_t id,
                                                        Key key,
                                                        uint32_t target,
                                                        bool search, int hit) {
  constexpr unsigned all = 0xffffffffu;
  const int lane = threadIdx.x % 32;
  unsigned pending = __ballot_sync(all, search);
  while (pending) {
    const int owner = __ffs(pending) - 1;
    auto b = table[__shfl_sync(all, id, owner)];
    const auto query = __shfl_sync(all, key, owner);
    const auto digest = __shfl_sync(all, target, owner);
    auto p = bucket_sorted_evict::digest_vectors(b);
    uint32_t bits = digest_matches(p[lane], digest) |
                    (digest_matches(p[lane + 32], digest) << 4);
    const int found = verify_matches(b, query, bits, lane * 16, 512);
    const unsigned hits = __ballot_sync(all, found >= 0);
    const int slot = __shfl_sync(all, found, hits ? __ffs(hits) - 1 : 0);
    if (lane == owner && hits)
      hit = slot;
    pending &= pending - 1;
  }
  return hit;
}

// Called by every lane, including the tail and storage hits skipping the
// counter. An inactive lane may help another lane but never probes its own ID.
__device__ __forceinline__ int64_t find_slot(Table table, int64_t id, bool active,
                                              Key key, int64_t hash) {
  const auto width = table.bucket_capacity();
  if (width != 128 && width != 1024) {
    int64_t slot = -1, step = 0;
    if (active && table[id].probe(key, slot, step) == Bucket::ProbeResult::Existed)
      return slot;
    return -1;
  }

  const auto target = Bucket::digest_to_vector(Bucket::hashcode_to_digest(hash));
  int hit = -1;
  bool search = false;
  if (active) {
    auto b = table[id];
    const int first = (hash & (width - 1)) & ~15;
    auto v = bucket_sorted_evict::digest_vectors(b)[first / 16];
    hit = verify_matches(b, key, digest_matches(v, target), first);
    // A real empty key terminates a miss. A live key can share its digest.
    const auto empty = Bucket::digest_to_vector(Bucket::empty_digest());
    search = hit < 0 &&
             verify_matches(b, Bucket::EmptyKey, digest_matches(v, empty), first) < 0;
  }
  if (width == 1024)
    return find_slot_in_bucket_1024(table, id, key, target, search, hit);
  return search ? find_slot_in_bucket_128(table[id], key, target) : hit;
}

// The first vacancy in cyclic probe order is always reachable. Until the
// bucket is full, an empty slot must never be skipped for a later tombstone.
__device__ inline int64_t first_vacancy(Warp warp, Bucket b, int64_t hash) {
  const int64_t width = b.capacity();
  const auto first = hash % width / Bucket::BufferDim * Bucket::BufferDim;
  for (int64_t j = 0; j < width; j += 32) {
    const auto step = j + warp.thread_rank();
    auto s = first + step;
    if (s >= width)
      s -= width;
    const auto key = step < width ? *b.keys(s) : Bucket::LockedKey;
    auto vacant = warp.ballot(key == Bucket::EmptyKey || key == Bucket::ReclaimKey);
    if (vacant)
      return warp.shfl(s, __ffs(vacant) - 1);
  }
  return -1;
}
} // namespace dyn_emb::placement::ordered
