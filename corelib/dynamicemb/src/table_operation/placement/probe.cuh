// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "types.cuh"
#include <cooperative_groups.h>

namespace dyn_emb::placement {
namespace {
namespace cg = cooperative_groups;
constexpr int64_t kFull = -2, kRetry = -3;
using Timer = ScorePolicy<ScorePolicyType::GlobalTimer>;

// A nonnegative reservation encodes a physical slot and its original sentinel.
// The low bit distinguishes reclaimed slots in the probe status.
__device__ int64_t claim(Bucket bucket, int64_t base, int64_t slot, Key old) {
  if (!bucket.try_lock(slot, old))
    return kRetry;
  return 2 * (base + slot) + (old == Bucket::ReclaimKey);
}

struct Probe {
  int64_t hit = -1, vacant = -1;
  Key original = Bucket::EmptyKey;
};

// PTX models a vector load as accesses to its scalar elements. Match the
// one-byte store below so concurrent publication cannot race a wider element.
// Storage publishes new keys and the counter reclaims admitted keys. Keys
// sought by other inputs keep their digests. A sentinel is only a candidate:
// find_in_segment checks the physical key, and claim rechecks it with CAS.
__device__ uint32_t load_digest_bytes(const DigestType *ptr) {
  static_assert(sizeof(DigestType) == 1 && Bucket::BufferDim == 16);
  uint32_t word;
  asm volatile("{ .reg .b8 d<4>; "
               "ld.relaxed.gpu.global.v4.u8 {d0,d1,d2,d3}, [%1]; "
               "mov.b32 %0, {d0,d1,d2,d3}; }"
               : "=r"(word)
               : "l"(ptr)
               : "memory");
  return word;
}

__device__ void store_digest(Bucket b, int64_t slot, DigestType digest) {
  asm volatile("st.relaxed.gpu.global.u8 [%0], %1;" ::"l"(b.digests(slot)),
               "r"(uint32_t(digest))
               : "memory");
}

template <bool Publishing>
__device__ Bucket::DigestBuffer load_probe_digests(Bucket b, int64_t base) {
  auto ptr = b.digests(base);
  if constexpr (Publishing) {
    return make_uint4(load_digest_bytes(ptr), load_digest_bytes(ptr + 4),
                      load_digest_bytes(ptr + 8), load_digest_bytes(ptr + 12));
  } else {
    return *reinterpret_cast<const Bucket::DigestBuffer *>(ptr);
  }
}

template <bool Publishing = false>
__device__ Probe probe(Bucket b, Key key, int64_t hash) {
  Probe p;
  constexpr int stride = Bucket::BufferDim;
  const auto target =
      Bucket::digest_to_vector(Bucket::hashcode_to_digest(hash));
  const auto reclaimed = Bucket::digest_to_vector(Bucket::reclaimed_digest());
  const auto empty = Bucket::digest_to_vector(Bucket::empty_digest());
  int64_t base = hash % b.capacity() / stride * stride;
  for (int64_t step = 0; step < b.capacity(); step += stride) {
    const auto v = load_probe_digests<Publishing>(b, base);
    p.hit = b.find_in_segment(v, base, target, key);
    if (p.hit >= 0)
      return p;
    auto stop = b.find_in_segment(v, base, empty, Bucket::EmptyKey);
    if (p.vacant < 0) {
      auto tomb = b.find_in_segment(v, base, reclaimed, Bucket::ReclaimKey);
      if (tomb >= 0 && (stop < 0 || tomb < stop)) {
        p.vacant = tomb;
        p.original = Bucket::ReclaimKey;
      } else if (stop >= 0) {
        p.vacant = stop;
      }
    }
    if (stop >= 0)
      break;
    base = (base + stride) % b.capacity();
  }
  return p;
}

// A tile votes once per window, even if a lane read multiple segments.
// Keep the earliest vacancy across windows. A hit or a true empty slot
// terminates the probe at the first such segment in probe order.
template <int Lanes>
__device__ __forceinline__ bool finish_probe_window(
    const cg::thread_block_tile<Lanes, cg::thread_block> &tile, Probe &p,
    bool full, int hit, int stop, int vacant, bool reclaimed) {
  const auto events = tile.ballot(hit >= 0 || stop >= 0);
  if (!full && p.vacant < 0) {
    const auto vacancies = tile.ballot(vacant >= 0);
    if (vacancies) {
      const int owner = __ffs(vacancies) - 1;
      p.vacant = tile.shfl(vacant, owner);
      p.original = tile.shfl(int(reclaimed), owner) ? Bucket::ReclaimKey
                                                    : Bucket::EmptyKey;
    }
  }
  if (events)
    p.hit = tile.shfl(hit, __ffs(events) - 1);
  return events != 0;
}

// Four lanes examine four successive 16-digest segments in probe order.
// A hit wins within its segment. Earlier empty segments terminate the search.
template <int Lanes>
__device__ Probe placement_probe(
    const cg::thread_block_tile<Lanes, cg::thread_block> &tile, Bucket b,
    Key key, int64_t hash, int *sizes, int64_t bucket_id) {
  if constexpr (Lanes == 1) {
    return probe<true>(b, key, hash);
  } else {
    constexpr int stride = Bucket::BufferDim;
    const int width = b.capacity();
    // Counter reservations and admissions can change the size either way. All
    // lanes must agree on whether to enter the vacancy ballot below.
    int size = 0;
    if (tile.thread_rank() == 0)
      size = cuda::atomic_ref<int, cuda::thread_scope_device>(sizes[bucket_id])
                 .load(cuda::memory_order_relaxed);
    const bool full = tile.shfl(size, 0) == width;
    const int first = hash % width / stride * stride;
    const auto target =
        Bucket::digest_to_vector(Bucket::hashcode_to_digest(hash));
    const auto empty = Bucket::digest_to_vector(Bucket::empty_digest());
    const auto tomb = Bucket::digest_to_vector(Bucket::reclaimed_digest());
    Probe p;
    for (int step = 0; step < width; step += Lanes * stride) {
      const int offset = step + tile.thread_rank() * stride;
      int hit = -1, stop = -1, vacant = -1;
      bool reclaimed = false;
      if (offset < width) {
        int base = first + offset;
        if (base >= width)
          base -= width;
        const auto v = load_probe_digests<true>(b, base);
        hit = b.find_in_segment(v, base, target, key);
        if (!full && hit < 0) {
          stop = b.find_in_segment(v, base, empty, Bucket::EmptyKey);
          if (p.vacant < 0) {
            const int t = b.find_in_segment(v, base, tomb, Bucket::ReclaimKey);
            reclaimed = t >= 0 && (stop < 0 || t < stop);
            vacant = reclaimed ? t : stop;
          }
        }
      }
      if (finish_probe_window<Lanes>(tile, p, full, hit, stop, vacant,
                                     reclaimed))
        break;
    }
    return p;
  }
}

__device__ int64_t claim_if_vacant(Bucket b, int64_t offset, int64_t slot) {
  const auto *key = reinterpret_cast<const Bucket::AtomicKey *>(b.keys(slot));
  Key k = key->load(cuda::memory_order_relaxed);
  if (k == Bucket::EmptyKey || k == Bucket::ReclaimKey)
    return claim(b, offset, slot, k);
  return kRetry;
}
} // namespace
} // namespace dyn_emb::placement
