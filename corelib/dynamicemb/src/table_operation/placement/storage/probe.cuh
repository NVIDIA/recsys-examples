// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "row_allocator.cuh"
#include "../counter/probe.cuh"

namespace dyn_emb::placement {
namespace {
// During storage lookup vacancies can only disappear. The original probe
// selected the first reachable vacancy, so a lost CAS can skip that prefix.
__device__ int64_t retry_storage_reservation(Bucket b, int64_t offset,
                                             int64_t hash,
                                             int64_t failed_slot) {
  const auto width = b.capacity();
  const auto first = hash % width / Bucket::BufferDim * Bucket::BufferDim;
  int64_t s = failed_slot;
  for (;;) {
    s = s + 1 == width ? 0 : s + 1;
    if (s == first)
      return kFull;
    const auto r = claim_if_vacant(b, offset, s);
    if (r >= 0)
      return r;
  }
}

enum class Admission { Always, Mask, Frequency };

enum class ProbePhase { Fused, CollectMisses, ApplyAdmission };

template <ScorePolicyType Policy, int Lanes, Admission Mode,
          bool CooperativeCounter, ProbePhase Phase = ProbePhase::Fused>
__device__ __forceinline__ void
process_storage_key(StorageView st, CounterWork counter, int64_t n,
                    const Key *keys, const int64_t *tids, ScoreType *scores,
                    const int64_t *freq, const bool *admission_mask,
                    InsertBatch insert, Queue diagnostics, RowRequest *request,
                    Queue misses = {}) {
  const auto tile = cg::tiled_partition<Lanes>(cg::this_thread_block());
  constexpr bool apply = Phase == ProbePhase::ApplyAdmission;
  static_assert(Phase == ProbePhase::Fused ||
                (Mode == Admission::Frequency && Lanes == 1 && !CooperativeCounter));
  const int64_t pos = (int64_t(blockIdx.x) * blockDim.x + threadIdx.x) / Lanes;
  if constexpr (apply) {
    if (pos >= *misses.size)
      return;
  }
  const auto i = apply ? misses.positions[pos] : pos;
  // Mixed-width probes borrow the entire warp, including its tail.
  if (!CooperativeCounter && i >= n)
    return;
  const bool leader = tile.thread_rank() == 0;
  const Key key = i < n ? keys[i] : Bucket::EmptyKey;
  const bool valid = Bucket::is_valid(key);
  int64_t total = 0;
  if constexpr (Mode == Admission::Frequency) {
    if (i < n) {
      if constexpr (uses_frequency(Policy))
        total = scores[i];
      else
        total = freq ? freq[i] : 1;
    }
  }
  if (!apply && leader && i < n) {
    insert.status[i] = ProbeStatus::Skipped;
    insert.slots[i] = -1;
    insert.output_rows[i] = -1;
    if constexpr (Mode == Admission::Frequency)
      counter.slots[i] = -1;
  }
  if (!CooperativeCounter && !valid)
    return;
  const auto hash = Table::hash(key);
  const auto tid = valid ? tids[i] : 0;
  const auto h = valid ? get_home_bucket(st.map, tid, hash) : Home{};
  Probe p;
  if constexpr (apply) {
    p = decode_and_clear_probe_result(insert.slots[i]);
  } else if (h.capacity) {
    auto b = st.map.table[h.id];
    p = placement_probe<Lanes>(tile, b, key, hash, insert.sizes, h.id);
    if (p.hit >= 0) {
      if (leader) {
        // Unique inputs and the table gate give a hit one owner. Other
        // probes may still read this key, so use an atomic store, not CAS.
        auto *resident = reinterpret_cast<Bucket::AtomicKey *>(b.keys(p.hit));
        resident->store(Bucket::LockedKey, cuda::memory_order_relaxed);
        const int64_t flat = h.id * b.capacity() + p.hit;
        insert.status[i] = ProbeStatus::Hit;
        insert.slots[i] = flat;
        insert.output_rows[i] = st.row_from_flat(tid, flat);
        // Defer the read-modify-write for LFU to avoid serializing the
        // probe on a second random store. FLAG and CONST preserve hits.
        if constexpr (uses_frequency(Policy))
          insert.saved_scores[i] = scores[i] + *b.reduction_score(p.hit);
        else if constexpr (Policy == ScorePolicyType::GlobalTimer ||
                           Policy == ScorePolicyType::Assign)
          *b.scores(p.hit) = ScorePolicy<Policy>::get(scores, i);
      }
      if constexpr (!CooperativeCounter)
        return;
    }
  }

  if constexpr (Phase == ProbePhase::CollectMisses) {
    insert.slots[i] = encode_probe_result(p);
    misses.push(i);
    return;
  }

  bool accepted = true;
  if constexpr (Mode == Admission::Frequency) {
    const bool miss = valid && p.hit < 0;
    const auto ch = miss ? get_home_bucket(counter.map, tid, hash) : Home{};
    Probe cp;
    if constexpr (CooperativeCounter) {
      static_assert(Lanes == 1);
      cp = cooperative_counter_probe(counter, key, hash, ch);
      if (!miss)
        return;
    }
    if (ch.capacity) {
      auto b = counter.map.table[ch.id];
      if constexpr (apply)
        cp = decode_and_clear_probe_result(insert.output_rows[i]);
      else if constexpr (!CooperativeCounter)
        cp = placement_probe<Lanes>(tile, b, key, hash, counter.sizes, ch.id);
      if (!leader)
        return;
      const int64_t offset = ch.id * b.capacity();
      if (cp.hit >= 0) {
        Key expected = key;
        bool locked = b.try_lock(cp.hit, expected);
        CUDA_KERNEL_ASSERT(locked);
        total += *b.scores(cp.hit);
        if (total >= counter.threshold) {
          // Unique inputs cannot need this key again. Make the slot available
          // to pending misses, including probes that already saw a full bucket.
          *b.scores(cp.hit) = 0;
          store_digest(b, cp.hit, Bucket::reclaimed_digest());
          atomicSub(counter.sizes + ch.id, 1);
          b.unlock(cp.hit, Bucket::ReclaimKey);
        } else {
          // Protect this count from eviction until all pending misses finish.
          *b.scores(cp.hit) = total;
          counter.slots[i] = offset + cp.hit;
        }
      } else if (total < counter.threshold) {
        const auto r =
            cp.vacant < 0 ? kFull : claim(b, offset, cp.vacant, cp.original);
        // Count locked reservations now so retries see the remaining capacity
        // as soon as the probe kernel finishes.
        if (r >= 0)
          atomicAdd(counter.sizes + ch.id, 1);
        counter.slots[i] = r;
        counter.pending.push(i);
      }
    }
    accepted = total >= counter.threshold;
  } else if constexpr (Mode == Admission::Mask) {
    accepted = admission_mask[i];
  }
  if (!leader)
    return;
  if (!accepted) {
    // Rejected counter entries need their cumulative frequency. They never
    // own a storage slot, so publication will skip this word.
    if constexpr (Mode == Admission::Frequency)
      insert.saved_scores[i] = total;
    return;
  }
  if (!h.capacity) {
    insert.status[i] = ProbeStatus::NoCapacity;
    return;
  }
  auto b = st.map.table[h.id];
  const auto offset = h.id * b.capacity();
  auto r = kFull;
  if (p.vacant >= 0) {
    r = claim(b, offset, p.vacant, p.original);
    if (r == kRetry) {
      if (diagnostics.positions)
        diagnostics.push(i);
      r = retry_storage_reservation(b, offset, hash, p.vacant);
    }
  }
  // LFU starts at the full admission count. With a custom counter the
  // miss positions in scores already hold these totals.
  ScoreType score;
  if constexpr (Mode == Admission::Frequency && uses_frequency(Policy))
    score = total;
  else
    score = ScorePolicy<Policy>::get(scores, i);
  if (r >= 0) {
    record_storage_reservation(b, h.id, tid, i, r,
                               Bucket::hashcode_to_digest(hash), score, st,
                               insert, request);
  } else {
    insert.record(i, ProbeStatus::Full, -(h.id + 1), score);
  }
}

template <ScorePolicyType Policy, int Lanes, Admission Mode, bool BlockRows,
          bool CooperativeCounter = false>
__global__ void probe_admit_and_reserve_storage(
    StorageView st, CounterWork counter, int64_t n, const Key *keys,
    const int64_t *tids, ScoreType *scores, const int64_t *freq,
    const bool *admission_mask, InsertBatch insert, Queue diagnostics) {
  RowRequest request;
  process_storage_key<Policy, Lanes, Mode, CooperativeCounter>(
      st, counter, n, keys, tids, scores, freq, admission_mask, insert,
      diagnostics, BlockRows ? &request : nullptr);
  if constexpr (BlockRows) {
    const auto i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    allocate_block_rows(insert, i, request.flat, request.tid);
  }
}

template <ScorePolicyType Policy, ProbePhase Phase>
__global__ void process_split_admission(StorageView st, CounterWork counter,
                                        int64_t n, const Key *keys,
                                        const int64_t *tids, ScoreType *scores,
                                        const int64_t *freq, InsertBatch insert,
                                        Queue diagnostics, Queue misses) {
  process_storage_key<Policy, 1, Admission::Frequency, false, Phase>(
      st, counter, n, keys, tids, scores, freq, nullptr, insert, diagnostics,
      nullptr, misses);
}
} // namespace
} // namespace dyn_emb::placement
