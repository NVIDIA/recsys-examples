// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "jit/evict_abi.cuh"
#include "types.cuh"
#include <cooperative_groups.h>
#include <type_traits>

namespace dyn_emb::inclusive {

struct SingleScoreComparator {
  // Preserve single-score eviction semantics for a real UINT64_MAX score.
  using Rank = uint64_t;
  __device__ static Rank worst() { return UINT64_MAX; }
  __device__ static bool less(Rank a, Rank b) { return a < b; }
  __device__ Rank rank(const uint64_t *scores, uint64_t) const {
    return scores[0];
  }
};

// Only full buckets reach this pass. The probe has locked every hit and
// reservation. Until publication a resident can only become LockedKey, and
// neither score word changes. A failed candidate stays invalid for all retries.
template <typename Comparator, bool Cache128>
__device__ void replace_storage_victims(const PlacementVictims &p) {
  using Bucket = LinearBucket<uint64_t>;
  using Rank = typename Comparator::Rank;
  namespace cg = cooperative_groups;
  const auto tile = cg::tiled_partition<32>(cg::this_thread_block());
  const int lane = tile.thread_rank();
  const int width = Cache128 ? 128 : p.bucket_capacity;
  const LinearBucketTable<Bucket> table(p.storage, p.num_buckets, width,
                                        p.num_scores);
  const auto count = *p.full_count;
  for (int64_t j = (int64_t(blockIdx.x) * blockDim.x + threadIdx.x) / 32;
       j < count; j += int64_t(gridDim.x) * blockDim.x / 32) {
    // The leader may reuse the queue entry for the retained victim key.
    const int64_t i = lane == 0 ? p.inputs[j] : 0;
    const int64_t bucket =
        tile.shfl(lane == 0 ? -1 - p.slots[i] : int64_t{0}, 0);
    auto b = table[bucket];
    uint64_t now = 0;
    if constexpr (!std::is_same_v<Comparator, SingleScoreComparator>) {
      if (lane == 0)
        now = ScorePolicy<ScorePolicyType::GlobalTimer>::get(nullptr, 0);
      now = tile.shfl(now, 0);
    }
    // One timestamp per decision, including retries with a custom decay.
    Comparator cmp;
    Rank ranks[Cache128 ? 4 : 1];
    unsigned eligible = 0;
    if constexpr (Cache128) {
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        int64_t slot = lane + k * 32;
        if (!b.is_locked(slot)) {
          ranks[k] = cmp.rank(b.scores(slot), now);
          eligible |= 1u << k;
        }
      }
    }
    while (true) {
      Rank best = Comparator::worst();
      int slot = -1;
      for (int k = 0; k < (width + 31) / 32; ++k) {
        int64_t s = lane + k * 32;
        Rank value;
        if constexpr (Cache128) {
          if (!(eligible & (1u << k)))
            continue;
          value = ranks[k];
        } else {
          if (s >= width || b.is_locked(s))
            continue;
          value = cmp.rank(b.scores(s), now);
        }
        if (Comparator::less(value, best)) {
          best = value;
          slot = s;
        }
      }
      for (int step = 16; step; step /= 2) {
        const auto other = tile.shfl_down(best, step);
        const int pos = tile.shfl_down(slot, step);
        if (Comparator::less(other, best) ||
            (!Comparator::less(best, other) && pos >= 0 && pos < slot)) {
          best = other;
          slot = pos;
        }
      }
      slot = tile.shfl(slot, 0);
      if (slot < 0) {
        if (lane == 0 && p.victim_tids) {
          p.victim_tids[j] = -1;
          atomicAdd(p.failed_count, int64_t{1});
        }
        break;
      }
      bool won = false;
      if (lane == 0) {
        auto *key = reinterpret_cast<Bucket::AtomicKey *>(b.keys(slot));
        // Only a resident or another warp's lock can be here. An exchange
        // both claims the slot and returns the exact key to retain.
        auto old = key->exchange(Bucket::LockedKey, cuda::memory_order_relaxed);
        won = old != Bucket::LockedKey;
        if (won) {
          const int64_t flat = bucket * width + slot;
          const int64_t tid = p.tids[i];
          if (p.victim_tids) {
            reinterpret_cast<uint64_t *>(p.inputs)[j] = old;
            p.victim_tids[j] = tid;
          }
          p.slots[i] = flat;
          p.output_rows[i] = p.rows ? p.rows[flat] : flat - p.offsets[tid] * width;
        }
      }
      if (tile.shfl(int(won), 0))
        break;
      if constexpr (Cache128) {
        if (lane == slot % 32)
          eligible &= ~(1u << (slot / 32));
      }
    }
  }
}

} // namespace dyn_emb::inclusive
