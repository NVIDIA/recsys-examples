// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "probe.cuh"
#include "eviction.cuh"

namespace dyn_emb::placement {
namespace {
// Recheck only slots with a sentinel digest. A released counter can be
// earlier than the failed claim, so restart at the first probe segment.
// Other retries publish digests concurrently, just as in the fused probe.
__device__ int64_t claim_counter_vacancy(Bucket b, int64_t offset, int64_t hash,
                                         int &bucket_size) {
  using Compare = Bucket::VectorComparator;
  constexpr int stride = Bucket::BufferDim;
  constexpr int kRecheckInterval = 128;
  static_assert(kRecheckInterval % stride == 0);
  cuda::atomic_ref<int, cuda::thread_scope_device> size(bucket_size);
  const auto empty = Bucket::digest_to_vector(Bucket::empty_digest());
  const auto tomb = Bucket::digest_to_vector(Bucket::reclaimed_digest());
  auto base = hash % b.capacity() / stride * stride;
  for (int64_t step = 0; step < b.capacity(); step += stride) {
    // All releases finished in the probe kernel. A bucket that fills during
    // this scan stays full, so we can stop even before wrapping around.
    if (step % kRecheckInterval == 0 &&
        size.load(cuda::memory_order_relaxed) >= b.capacity())
      return kFull;
    Bucket::DigestVector words[Bucket::NumVectorPerBuffer];
    Bucket::digest_buffer_to_vector(load_probe_digests<true>(b, base), words);
#pragma unroll
    for (int w = 0; w < Bucket::NumVectorPerBuffer; ++w) {
      auto candidates = Compare::compare(words[w], empty) |
                        Compare::compare(words[w], tomb);
      while (candidates) {
        const auto slot = base + w * Bucket::VectorDim +
                          Compare::equal_index(candidates);
        auto r = claim_if_vacant(b, offset, slot);
        if (r >= 0)
          return r;
      }
    }
    base = base + stride == b.capacity() ? 0 : base + stride;
  }
  return kFull;
}

__global__ void reserve_counter_slots(CounterWork c, const Key *keys,
                                      const int64_t *tids,
                                      const ScoreType *totals,
                                      CounterEvictions work) {
  const auto j = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (j >= *c.pending.size)
    return;
  const auto i = c.pending.positions[j], hash = Table::hash(keys[i]);
  const auto id = get_home_bucket(c.map, tids[i], hash).id;
  auto b = c.map.table[id];
  const auto offset = id * b.capacity();
  auto r = c.slots[i];
  if (r < 0) {
    r = claim_counter_vacancy(b, offset, hash, c.sizes[id]);
    if (r < 0) {
      c.slots[i] = work.request(id);
      return;
    }
    atomicAdd(c.sizes + id, 1);
  }
  const auto slot = r / 2 - offset;
  store_digest(b, slot, Bucket::hashcode_to_digest(hash));
  *b.scores(slot) = totals[i];
  c.slots[i] = offset + slot;
}
} // namespace
} // namespace dyn_emb::placement
