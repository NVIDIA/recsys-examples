// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0
#include "../index_calculation.h"
#include "bucket_sorted_lookup.cuh"
#include "inclusive_table_view.cuh"
#include "jit/jit_link.h"
#include <ATen/cuda/CUDAContext.h>
#include <ATen/cuda/CUDAEvent.h>
#include <c10/cuda/CUDAGuard.h>
#include <cstdlib>
#include <cub/block/block_reduce.cuh>
#include <cub/block/block_scan.cuh>
#include <thrust/iterator/transform_iterator.h>

#ifdef DEMB_USE_PYBIND11
#include <pybind11/functional.h>
#include "counter_placement.cuh"
#include "storage_placement.cuh"
#include "cache_placement.cuh"
namespace dyn_emb::inclusive {
namespace {
constexpr int kBlock = 128;
constexpr int64_t kFull = -2, kRetry = -3;
using Timer = ScorePolicy<ScorePolicyType::GlobalTimer>;

enum class WorkList { Miss, Initialize, Backfill, Rejected, Victim, Count };
constexpr int kLists = static_cast<int>(WorkList::Count);
enum CountIndex {
  kRefusedCount = kLists,
  kFullCount,
  kRetryCount,
  kCounterCount,
  kCountWords
};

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

// During storage lookup vacancies can only disappear. The original probe
// selected the first reachable vacancy, so a lost CAS can skip that prefix.
__device__ int64_t claim_after_collision(Bucket b, int64_t offset, int64_t hash,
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

struct Queue {
  int64_t *positions, *size;
  __device__ void push(int64_t i) const {
    positions[atomicAdd(size, int64_t{1})] = i;
  }
};

struct CounterWork : CounterView {
  Queue pending;
};

// Only successful tile leaders without a reusable row participate. An active
// warp can span tables, so reserve one range per group of matching table IDs.
__device__ int64_t allocate_row(int64_t *counts, int64_t tid) {
  const unsigned peers = __match_any_sync(__activemask(), tid);
  const int lane = threadIdx.x % warpSize;
  const int leader = __ffs(peers) - 1;
  int64_t base = 0;
  if (lane == leader)
    base = atomicAdd(counts + tid, int64_t{__popc(peers)});
  base = __shfl_sync(peers, base, leader);
  return base + __popc(peers & ((1u << lane) - 1));
}

// One thread per key on the low-load path. All threads must reach the
// barriers, including hits, rejected keys and the tail of a partial block.
__device__ void allocate_block_rows(InsertBatch out, int64_t i, int64_t flat,
                                    int64_t tid) {
  __shared__ int requests[kBlock];
  __shared__ int64_t bases[kBlock];
  const int thread = threadIdx.x;
  requests[thread] = 0;
  if (!__syncthreads_or(flat >= 0))
    return;
  int rank = 0;
  if (flat >= 0)
    rank = ::atomicAdd(requests + tid, 1);
  __syncthreads();
  // Each table with requests has exactly one thread reserving its range.
  if (requests[thread])
    bases[thread] = atomicAdd(out.row_counts + thread, int64_t{requests[thread]});
  __syncthreads();
  if (flat >= 0) {
    const int64_t row = bases[tid] + rank;
    CUDA_KERNEL_ASSERT(row < out.row_limits[tid]);
    out.output_rows[i] = out.rows[flat] = row;
  }
}

struct RowRequest {
  int64_t flat = -1;
  int64_t tid = 0;
};

__device__ void finish_storage_insert(Bucket b, int64_t bucket, int64_t tid,
                                      int64_t i, int64_t r, DigestType digest,
                                      ScoreType score,
                                      StorageView storage, InsertBatch insert,
                                      RowRequest *request) {
  const auto flat = r / 2;
  auto slot = flat - bucket * b.capacity();
  int64_t row = storage.row_from_flat(tid, flat);
  if (insert.rows && row < 0) {
    if (request) {
      *request = {flat, tid};
    } else {
      row = allocate_row(insert.row_counts, tid);
      CUDA_KERNEL_ASSERT(row < insert.row_limits[tid]);
      insert.rows[flat] = row;
    }
  }
  insert.record(i, (r & 1) ? ProbeStatus::Reclaimed : ProbeStatus::Empty, flat,
                score);
  // Remove the stale vacancy from subsequent probes. The key stays locked
  // until all victims have been selected.
  store_digest(b, slot, digest);
  atomicAdd(insert.sizes + bucket, 1);
  insert.output_rows[i] = row;
}

enum class Admission { Always, Mask, Frequency };

// Every lane participates, including storage hits and lanes past the end.
// A group of four threads takes one miss per round. The original owner
// keeps its storage probe and performs the admission update exactly once.
__device__ Probe cooperative_counter_probe(CounterWork c, Key key, int64_t hash,
                                            Home ch) {
  constexpr unsigned all = 0xffffffffu;
  const int lane = threadIdx.x % 32;
  const int base = threadIdx.x - lane;
  const bool search = ch.capacity != 0;
  const unsigned misses = __ballot_sync(all, search);
  __shared__ int owners[kBlock];
  __shared__ int64_t hits[kBlock], vacancies[kBlock];
  auto tile = cg::tiled_partition<4>(cg::this_thread_block());
  if (search)
    owners[base + __popc(misses & ((1u << lane) - 1))] = lane;
  __syncwarp();
  // Eight tiles per warp. Shuffle sources must participate even after
  // their own request has completed.
  const int count = __popc(misses);
  for (int j = 0; j < count; j += 8) {
    const int rank = j + lane / 4;
    const int owner = rank < count ? owners[base + rank] : 0;
    const auto q = __shfl_sync(all, key, owner);
    const auto h = __shfl_sync(all, hash, owner);
    const auto id = __shfl_sync(all, ch.id, owner);
    if (rank < count) {
      auto probe = placement_probe<4>(tile, c.map.table[id], q, h, c.sizes, id);
      if (tile.thread_rank() == 0) {
        hits[base + owner] = probe.hit;
        // As in claim(), the low bit distinguishes reclaimed slots.
        vacancies[base + owner] =
            2 * probe.vacant + (probe.original == Bucket::ReclaimKey);
      }
    }
  }
  __syncwarp();
  Probe result;
  if (search) {
    result.hit = hits[threadIdx.x];
    const auto vacant = vacancies[threadIdx.x];
    result.vacant = vacant / 2;
    result.original = (vacant & 1) ? Bucket::ReclaimKey : Bucket::EmptyKey;
  }
  return result;
}

// For a wide counter, separate read-only lookup from both mutations.
// A storage miss temporarily owns its unused slot and row outputs. Keep a
// positive code for hits and a negative code for vacancies, with a low
// bit for the sentinel the later CAS must verify. Zero means a full miss.
__device__ int64_t encode_probe(Probe p) {
  return p.hit >= 0 ? p.hit + 1
                    : -(2 * (p.vacant + 1) + (p.original == Bucket::ReclaimKey));
}

__device__ Probe consume_probe(int64_t &code) {
  Probe p;
  if (code > 0) {
    p.hit = code - 1;
  } else if (code < 0) {
    p.vacant = -code / 2 - 1;
    if (code & 1)
      p.original = Bucket::ReclaimKey;
  }
  code = -1;
  return p;
}

constexpr int kWideCounter = 1024;
constexpr int kCounterLanes = 8;

// Each tile probes 256 digests per round. Load both vectors before
// following any candidate key. Preserve the first terminating segment
// and the earliest usable vacancy, including across the wraparound.
__device__ Probe probe_wide_counter(
    const cg::thread_block_tile<kCounterLanes, cg::thread_block> &tile,
    Bucket b, Key key, int64_t hash, bool full) {
  constexpr int stride = Bucket::BufferDim;
  constexpr int span = 2 * stride;
  constexpr int mask = kWideCounter - 1;
  static_assert(kWideCounter % (span * kCounterLanes) == 0);
  const auto target = Bucket::digest_to_vector(Bucket::hashcode_to_digest(hash));
  const auto empty = Bucket::digest_to_vector(Bucket::empty_digest());
  const auto tomb = Bucket::digest_to_vector(Bucket::reclaimed_digest());
  const int first = ((hash & mask) & ~(stride - 1)) + span * tile.thread_rank();
  Probe p;
#pragma unroll 1
  for (int step = 0; step < kWideCounter; step += kCounterLanes * span) {
    const int base = first + step;
    uint4 data[2];
    unsigned matches[2];
#pragma unroll
    for (int j = 0; j < 2; ++j)
      data[j] = load_probe_digests<false>(b, (base + j * stride) & mask);
#pragma unroll
    for (int j = 0; j < 2; ++j)
      matches[j] = ordered::digest_matches(data[j], target);
    int hit = -1, stop = -1, vacant = -1;
    bool reclaimed = false;
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      const int segment = (base + j * stride) & mask;
      if (hit < 0 && stop < 0) {
        hit = ordered::verify_matches(b, key, matches[j], segment);
        if (!full && hit < 0) {
          stop = b.find_in_segment(data[j], segment, empty, Bucket::EmptyKey);
          if (p.vacant < 0 && vacant < 0) {
            const int t = b.find_in_segment(data[j], segment, tomb, Bucket::ReclaimKey);
            reclaimed = t >= 0 && (stop < 0 || t < stop);
            vacant = reclaimed ? t : stop;
          }
        }
      }
    }
    if (finish_probe_window<kCounterLanes>(tile, p, full, hit, stop, vacant,
                                         reclaimed))
      break;
  }
  return p;
}

__global__ void lookup_wide_counters(CounterWork counter, const Key *keys,
                                     const int64_t *tids, int64_t *probes,
                                     Queue misses) {
  auto tile = cg::tiled_partition<kCounterLanes>(cg::this_thread_block());
  const auto pos =
      (int64_t(blockIdx.x) * blockDim.x + threadIdx.x) / kCounterLanes;
  if (pos >= *misses.size)
    return;
  const auto i = misses.positions[pos];
  const auto key = keys[i];
  const auto hash = Table::hash(key);
  const auto ch = home(counter.map, tids[i], hash);
  if (!ch.capacity)
    return;
  // No counter key, digest or size changes until the apply kernel.
  const int count = tile.thread_rank() == 0 ? counter.sizes[ch.id] : 0;
  auto p = probe_wide_counter(tile, counter.map.table[ch.id], key, hash,
                              tile.shfl(count, 0) == kWideCounter);
  if (tile.thread_rank() == 0)
    probes[i] = encode_probe(p);
}

enum class ProbePhase { Fused, CollectMisses, ApplyAdmission };

template <ScorePolicyType Policy, int Lanes, Admission Mode, bool CooperativeCounter,
          ProbePhase Phase = ProbePhase::Fused>
__device__ __forceinline__ void probe_one(
    StorageView st, CounterWork counter, int64_t n, const Key *keys,
    const int64_t *tids, ScoreType *scores, const int64_t *freq,
    const bool *admission_mask, InsertBatch insert, Queue diagnostics,
    RowRequest *request, Queue misses = {}) {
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
  const auto h = valid ? home(st.map, tid, hash) : Home{};
  Probe p;
  if constexpr (apply) {
    p = consume_probe(insert.slots[i]);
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
    insert.slots[i] = encode_probe(p);
    misses.push(i);
    return;
  }

  bool accepted = true;
  if constexpr (Mode == Admission::Frequency) {
    const bool miss = valid && p.hit < 0;
    const auto ch = miss ? home(counter.map, tid, hash) : Home{};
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
        cp = consume_probe(insert.output_rows[i]);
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
      r = claim_after_collision(b, offset, hash, p.vacant);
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
    finish_storage_insert(b, h.id, tid, i, r, Bucket::hashcode_to_digest(hash),
                          score, st, insert, request);
  } else {
    insert.record(i, ProbeStatus::Full, -(h.id + 1), score);
  }
}

template <ScorePolicyType Policy, int Lanes, Admission Mode, bool BlockRows,
          bool CooperativeCounter = false>
__global__ void storage_lookup_admit_kernel(
    StorageView st, CounterWork counter, int64_t n, const Key *keys,
    const int64_t *tids, ScoreType *scores, const int64_t *freq,
    const bool *admission_mask, InsertBatch insert, Queue diagnostics) {
  RowRequest request;
  probe_one<Policy, Lanes, Mode, CooperativeCounter>(
      st, counter, n, keys, tids, scores, freq, admission_mask, insert,
      diagnostics, BlockRows ? &request : nullptr);
  if constexpr (BlockRows) {
    const auto i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    allocate_block_rows(insert, i, request.flat, request.tid);
  }
}

template <ScorePolicyType Policy, ProbePhase Phase>
__global__ void wide_counter_placement(
    StorageView st, CounterWork counter, int64_t n, const Key *keys,
    const int64_t *tids, ScoreType *scores, const int64_t *freq,
    InsertBatch insert, Queue diagnostics, Queue misses) {
  probe_one<Policy, 1, Admission::Frequency, false, Phase>(
      st, counter, n, keys, tids, scores, freq, nullptr, insert, diagnostics,
      nullptr, misses);
}

// Host metadata only. Query the sampler lazily so an unused table never
// incurs a bucket reduction or an asynchronous copy for this dispatch.
using PlacementTable = std::tuple<TableLayout, Tensor, std::function<double()>,
                                  const EvictionPolicy *>;
using PlacementCounter = std::pair<PlacementTable, int64_t>;

enum class ProbeStrategy {
  Scalar, CooperativeCounter, CooperativeBoth, SplitCounter
};

ProbeStrategy select_probe_strategy(
    int64_t n, const PlacementTable &storage,
    const std::optional<PlacementCounter> &counter) {
  const auto &[layout, sizes, storage_load, eviction_policy] = storage;
  if (std::get<2>(layout) != 128)
    return ProbeStrategy::Scalar;

  // H100: short batches with frequency admission benefit from the larger
  // grid when either table is busy. Otherwise widen storage near saturation.
  const bool small = counter && n <= 32768;
  if (storage_load() >= (small ? 0.90 : 0.9999))
    return ProbeStrategy::CooperativeBoth;
  if (!counter)
    return ProbeStrategy::Scalar;

  const auto &[counter_layout, counter_sizes, counter_load, counter_policy] = counter->first;
  if (small)
    return counter_load() >= 0.80 ? ProbeStrategy::CooperativeBoth
                                  : ProbeStrategy::Scalar;
  // Wide buckets develop long miss chains before saturation.
  const double cutoff = std::get<2>(counter_layout) >= 512 ? 0.875 : 0.95;
  if (counter_load() < cutoff)
    return ProbeStrategy::Scalar;
  return std::get<2>(counter_layout) == kWideCounter
             ? ProbeStrategy::SplitCounter
             : ProbeStrategy::CooperativeCounter;
}

template <ScorePolicyType Policy, int Lanes, bool BlockRows = false>
auto placement_kernel(ProbeStrategy strategy, bool frequency_admission,
                      bool masked) {
  if constexpr (Lanes == 1) {
    if (strategy == ProbeStrategy::CooperativeCounter)
      return storage_lookup_admit_kernel<Policy, 1, Admission::Frequency,
                                         BlockRows, true>;
  }
  if (frequency_admission)
    return storage_lookup_admit_kernel<Policy, Lanes, Admission::Frequency,
                                       BlockRows>;
  if (masked)
    return storage_lookup_admit_kernel<Policy, Lanes, Admission::Mask, BlockRows>;
  return storage_lookup_admit_kernel<Policy, Lanes, Admission::Always, BlockRows>;
}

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

__global__ void place_counter_misses(CounterWork c, const Key *keys,
                                     const int64_t *tids,
                                     const ScoreType *totals,
                                     CounterEvictions work) {
  const auto j = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (j >= *c.pending.size)
    return;
  const auto i = c.pending.positions[j], hash = Table::hash(keys[i]);
  const auto id = home(c.map, tids[i], hash).id;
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

const Key *key_vector(const Tensor &keys) {
  TORCH_CHECK(keys.is_cuda() && keys.dim() == 1 && keys.is_contiguous() &&
                  (keys.scalar_type() == at::kLong ||
                   keys.scalar_type() == at::kUInt64),
              "invalid placement keys");
  return reinterpret_cast<const Key *>(keys.data_ptr());
}
ScoreType *score_vector(const OptionalTensor &s, const Tensor &keys,
                        ScorePolicyType p) {
  if (!s) {
    TORCH_CHECK(p != ScorePolicyType::Assign &&
                    p != ScorePolicyType::Accumulate &&
                    p != ScorePolicyType::LruLfu,
                "missing placement scores");
    return nullptr;
  }
  TORCH_CHECK(s->scalar_type() == at::kLong || s->scalar_type() == at::kUInt64,
              "invalid scores");
  return reinterpret_cast<ScoreType *>(
      vector_on(*s, keys.device(), s->scalar_type(), keys.numel(), "scores")
          .data_ptr());
}

template <bool Cache128>
__global__ void replace_single_score_victims(PlacementVictims p) {
  replace_storage_victims<SingleScoreComparator, Cache128>(p);
}

template <typename Kernel> int victim_grid_size(int64_t n, Kernel kernel) {
  int per_sm;
  C10_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, kernel,
                                                               kBlock, 0));
  const auto resident =
      per_sm * at::cuda::getCurrentDeviceProperties()->multiProcessorCount;
  return std::min<int64_t>(resident, (n + kBlock / 32 - 1) / (kBlock / 32));
}

// All victim selection has finished. Each slot owner completes any pending
// metadata writes and publishes the key with a release store.
template <ScorePolicyType Policy, bool HasCounter>
__global__ void publish_placement(Table table, int64_t n, const int64_t *slots,
                                  const ScoreType *scores, CounterWork c,
                                  const Key *keys, const uint8_t *status,
                                  const int64_t *tids, CounterEvictions work) {
  const auto i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= n)
    return;
  if (slots[i] >= 0) {
    const int64_t flat = slots[i], width = table.bucket_capacity();
    auto b = table[flat / width];
    int64_t slot = flat % width;
    const auto key = keys[i];
    if (status[i] == ProbeStatus::Full)
      *b.digests(slot) = Bucket::key_to_digest(key);
    if constexpr (Policy == ScorePolicyType::LruLfu) {
      *b.scores(slot, 0) = Timer::get(nullptr, i);
      *b.scores(slot, 1) = scores[i];
    } else if (uses_frequency(Policy) || status[i] != ProbeStatus::Hit) {
      *b.scores(slot) = scores[i];
    }
    b.unlock(slot, key);
  }
  if constexpr (HasCounter) {
    work.publish(c, i, keys, tids, scores);
  }
}

auto storage_lookup_admit_insert(
    const Tensor &keys, const Tensor &tids, const PlacementTable &table,
    const OptionalTensor &rows, const OptionalTensor &scores, ScorePolicyType policy,
    const std::optional<PlacementCounter> &frequency_admission,
    const OptionalTensor &increments, const OptionalTensor &admission_mask,
    const OptionalTensor &row_counts,
    const OptionalTensor &row_limits, const Tensor &work_counts,
    const OptionalTensor &retry_offsets,
    const std::optional<std::pair<Tensor, Tensor>> &retained,
    bool allow_eviction) {
  // Match segmented_unique: presence enables the mode, even for "0".
  const bool deterministic = std::getenv("DEMB_DETERMINISM_MODE") != nullptr;
  const auto *k = key_vector(keys);
  c10::cuda::CUDAGuard guard(keys.device());
  const auto &[layout, bucket_sizes, sample_load, eviction_policy] = table;
  const auto n = keys.numel(), num_tables = std::get<1>(layout).numel() - 1;
  const auto dev = keys.device();
  auto map = make_view(layout, dev, num_tables);
  const bool dual = policy == ScorePolicyType::LruLfu;
  TORCH_CHECK(map.table.num_scores_ == score_policy_num_scores(policy),
              "storage score layout does not match the placement policy");
  TORCH_CHECK(dual == (eviction_policy != nullptr),
              "two-column placement requires a matching EvictionPolicy");
  if (eviction_policy)
    eviction_policy->check_context();
  auto sizes = vector_on(bucket_sizes, dev, at::kInt, map.table.num_buckets_,
                         "bucket sizes")
                   .data_ptr<int>();
  TORCH_CHECK(!increments ||
                  (frequency_admission && !uses_frequency(policy)),
              "separate increments require a counter and a non-LFU score");
  TORCH_CHECK(rows.has_value() == row_counts.has_value() &&
                  rows.has_value() == row_limits.has_value(),
              "provide rows, row counts and row limits together");
  auto *row_data = rows ? vector_on(*rows, dev, at::kLong, table_capacity(map.table),
                                    "rows").data_ptr<int64_t>()
                        : nullptr;
  StorageView storage{map, row_data};
  auto t = vector_on(tids, dev, at::kLong, n, "table IDs").data_ptr<int64_t>();
  auto sc = score_vector(scores, keys, policy);
  auto f = increments ? vector_on(*increments, dev, at::kLong, n, "frequency")
                            .data_ptr<int64_t>()
                      : nullptr;
  auto mask = admission_mask
                ? vector_on(*admission_mask, dev, at::kBool, n, "decisions")
                      .data_ptr<bool>()
                : nullptr;
  TORCH_CHECK(!frequency_admission || !mask, "ambiguous admission");
  auto row = at::empty_like(tids);
  auto counts =
      vector_on(work_counts, dev, at::kLong, kCountWords + retained.has_value(),
                "placement counts")
          .data_ptr<int64_t>();
  // The retain path provides the queue storage; eviction overwrites each
  // consumed input offset with its victim key and writes a matching table ID.
  auto full_inputs = retained ? vector_on(retained->first, dev, at::kLong, n,
                                          "victim key buffer")
                              : at::empty_like(tids);
  auto victim_tids = retained ? vector_on(retained->second, dev, at::kLong, n,
                                          "victim table IDs")
                                    .data_ptr<int64_t>()
                              : nullptr;
  auto status = at::empty_like(tids, at::kByte);
  auto slot_indices = at::empty_like(tids);
  auto saved_scores = at::empty_like(tids, at::kUInt64);
  InsertBatch insert{
      sizes,
      row_data,
      row_counts ? vector_on(*row_counts, dev, at::kLong, num_tables,
                             "row counters").data_ptr<int64_t>() : nullptr,
      row_limits ? vector_on(*row_limits, dev, at::kLong, num_tables,
                             "row limits").data_ptr<int64_t>() : nullptr,
      saved_scores.data_ptr<ScoreType>(),
      row.data_ptr<int64_t>(),
      slot_indices.data_ptr<int64_t>(),
      status.data_ptr<uint8_t>()};
  Queue diagnostics{retry_offsets ? vector_on(*retry_offsets, dev, at::kLong, n,
                                              "retry offsets")
                                        .data_ptr<int64_t>()
                                  : nullptr,
                    counts + kRetryCount};
  CounterWork c{};
  Tensor slots, pending;
  if (frequency_admission) {
    const auto &[counter, threshold] = *frequency_admission;
    const auto &[cl, sizes, sample_counter_load, counter_policy] = counter;
    c.map = make_view(cl, dev, num_tables);
    TORCH_CHECK(c.map.table.num_scores_ == 1 && !counter_policy,
                "invalid counter score layout");
    c.sizes = vector_on(sizes, dev, at::kInt, c.map.table.num_buckets_,
                        "counter sizes")
                  .data_ptr<int>();
    c.threshold = threshold;
    slots = at::empty_like(tids);
    c.slots = slots.data_ptr<int64_t>();
    if (!deterministic) {
      pending = at::empty_like(tids);
      c.pending = {pending.data_ptr<int64_t>(), counts + kCounterCount};
    }
  }
  if (deterministic) {
    if (n)
      ordered::run(storage, tids, k, sc, policy, mask, c, f, num_tables, insert,
                   full_inputs.data_ptr<int64_t>(), counts + kFullCount,
                   victim_tids, retained ? counts + kCountWords : nullptr,
                   allow_eviction, counts + kCounterCount, eviction_policy);
  } else if (n) {
    const auto strategy = select_probe_strategy(n, table, frequency_admission);
    const bool four_lanes = strategy == ProbeStrategy::CooperativeBoth;
    const int blocks = (n + kBlock - 1) / kBlock;
    auto stream = at::cuda::getCurrentCUDAStream().stream();
    auto victim_kernel = map.table.bucket_capacity_ == 128
                             ? replace_single_score_victims<true>
                             : replace_single_score_victims<false>;
    // Only frequency admission needs the counter work queue. Its first two
    // words count active buckets and victim slots, followed by per-bucket
    // request counts that become offsets during victim selection.
    CounterEvictions evictions{};
    Tensor counter_counts, active_buckets, counter_victims;
    const auto width = c.map.table.bucket_capacity_;
    auto select = width <= CounterBuckets::kThreads
                      ? select_counter_victims<1>
                      : select_counter_victims<CounterBuckets::kMaxWidth /
                                               CounterBuckets::kThreads>;
    int counter_blocks = 0;
    if (frequency_admission) {
      const int64_t buckets = c.map.table.num_buckets_;
      const auto active = std::min(n, buckets);
      counter_counts = at::zeros({buckets + 2}, tids.options());
      active_buckets = at::empty({active}, tids.options());
      // The storage victim queue is dead after eviction unless retained.
      counter_victims = retained ? at::empty_like(tids) : full_inputs;
      auto ptr = counter_counts.data_ptr<int64_t>();
      evictions = {ptr + 2, active_buckets.data_ptr<int64_t>(), ptr, ptr + 1,
                   counter_victims.data_ptr<int64_t>()};
      counter_blocks = std::min<int64_t>(
          active, 8 * at::cuda::getCurrentDeviceProperties()->multiProcessorCount);
    }
    // Resolve a custom cubin before any table mutation. The device queue
    // length is unknown here, so cap both launches at one resident wave.
    PlacementLaunch ranked{};
    int victim_blocks = 0;
    if (allow_eviction) {
      if (dual)
        ranked = eviction_policy->placement(
            n, at::cuda::getCurrentDeviceProperties()->multiProcessorCount);
      else
        victim_blocks = victim_grid_size(n, victim_kernel);
    }
    auto flags =
        thrust::make_transform_iterator(status.data_ptr<uint8_t>(), NeedsStorageSlot{!allow_eviction});
    auto compact = [&](void *scratch, size_t &bytes) {
      return cub::DeviceSelect::Flagged(
          scratch, bytes, thrust::counting_iterator<int64_t>(0), flags,
          full_inputs.data_ptr<int64_t>(), counts + kFullCount, n, stream);
    };
    // Allocate the selection workspace before the probe changes the table.
    size_t scratch_bytes = 0;
    C10_CUDA_CHECK(compact(nullptr, scratch_bytes));
    auto scratch =
        at::empty({static_cast<int64_t>(std::max<size_t>(1, scratch_bytes))},
                  status.options());
    decltype(&publish_placement<ScorePolicyType::Const, false>) publish;
    DISPATCH_SCORE_POLICY(policy, P, [&] {
      const bool has_counter = frequency_admission.has_value();
      publish = has_counter ? publish_placement<P, true>
                            : publish_placement<P, false>;
      if (strategy == ProbeStrategy::SplitCounter) {
        // CUB overwrites this queue and its count after admission. Its
        // length stays on device, so size each launch for at most n misses.
        Queue misses{full_inputs.data_ptr<int64_t>(), counts + kFullCount};
        wide_counter_placement<P, ProbePhase::CollectMisses>
            <<<blocks, kBlock, 0, stream>>>(storage, c, n, k, t, sc, f,
                                            insert, diagnostics, misses);
        const auto grid = (n * kCounterLanes + kBlock - 1) / kBlock;
        lookup_wide_counters<<<grid, kBlock, 0, stream>>>(
            c, k, t, insert.output_rows, misses);
        wide_counter_placement<P, ProbePhase::ApplyAdmission>
            <<<blocks, kBlock, 0, stream>>>(storage, c, n, k, t, sc, f,
                                            insert, diagnostics, misses);
      } else {
        // Four lanes per key leave only 32 requests per block. Use warp
        // reservations there and when the table count exceeds shared scratch.
        const bool masked = mask != nullptr;
        auto kernel = four_lanes ? placement_kernel<P, 4>(strategy, has_counter, masked)
                                 : placement_kernel<P, 1>(strategy, has_counter, masked);
        if (!four_lanes && row_data && num_tables <= kBlock)
          kernel = placement_kernel<P, 1, true>(strategy, has_counter, masked);
        const int grid = (n * (four_lanes ? 4 : 1) + kBlock - 1) / kBlock;
        kernel<<<grid, kBlock, 0, stream>>>(storage, c, n, k, t, sc, f, mask,
                                            insert, diagnostics);
      }
    });
    C10_CUDA_CHECK(compact(scratch.data_ptr(), scratch_bytes));
    if (allow_eviction) {
      PlacementVictims victims{
          map.table.storage_, map.table.num_buckets_, map.table.bucket_capacity_,
          map.table.num_scores_, map.offsets, row_data,
          full_inputs.data_ptr<int64_t>(), counts + kFullCount, t, victim_tids,
          retained ? counts + kCountWords : nullptr,
          slot_indices.data_ptr<int64_t>(), row.data_ptr<int64_t>()};
      if (dual)
        ranked.launch(victims, stream);
      else
        victim_kernel<<<victim_blocks, kBlock, 0, stream>>>(victims);
    }
    if (counter_blocks) {
      auto totals = saved_scores.data_ptr<ScoreType>();
      place_counter_misses<<<blocks, kBlock, 0, stream>>>(
          c, k, t, totals, evictions);
      select<<<counter_blocks, CounterBuckets::kThreads, 0, stream>>>(
          c.map.table, evictions);
    }
    publish<<<blocks, kBlock, 0, stream>>>(
        map.table, n, slot_indices.data_ptr<int64_t>(),
        saved_scores.data_ptr<ScoreType>(), c, k, status.data_ptr<uint8_t>(),
        t, evictions);
    DEMB_CUDA_KERNEL_LAUNCH_CHECK();
  }
  if (n && !allow_eviction) {
    // Table-wide growth cannot guarantee a free slot in every bucket.
    // Only this policy needs a host decision before cache publication.
    const auto missing = work_counts[kFullCount].item<int64_t>();
    TORCH_CHECK(missing == 0, "NO_EVICTION storage could not place ", missing,
                " admitted keys after expansion. A target bucket has no space.");
  }
  return std::make_tuple(status, slot_indices, row);
}

// The probe and pin launches finish before any victim selection (including
// overflow shared between buckets). Sort once and reuse that grouping to rank
// only as many victims as there are eligible misses in each bucket.
__global__ void count_cache_misses(TableView map, const Key *keys,
                                   const int64_t *tids, int64_t n,
                                   const bool *hits, const uint8_t *status,
                                   int *needed) {
  auto i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n && !hits[i] && (status[i] != ProbeStatus::Skipped) &&
      Bucket::is_valid(keys[i])) {
    auto h = home(map, tids[i], Table::hash(keys[i]));
    if (h.capacity)
      atomicAdd(needed + h.id, 1);
  }
}
__global__ void rank_cache_misses(Table table, const int32_t *pins,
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
                                    bool full, int32_t *pins,
                                    ScoreType *scratch, const Evictor &evictor,
                                    Key &old) {
  const auto offset = bucket_id * b.capacity();
  if (!full) {
    auto r = claim_remaining(b, offset, hash);
    if (r >= 0) {
      old = (r & 1) ? Bucket::ReclaimKey : Bucket::EmptyKey;
      return r / 2 - offset;
    }
  }
  int64_t s = 0;
  for (;;) {
    ScoreType score = UINT64_MAX;
    if (!evictor.template operator()<1, 8>(b, s, old, score, scratch, pins,
                                           offset, 0))
      return -1;
    if (b.try_lock(s, old)) {
      if (::atomicAdd(pins + offset + s, 0) == 0)
        return s;
      b.unlock(s, old);
    }
  }
}

__device__ int64_t claim_overflow(Bucket b, int32_t *pins, int64_t hash,
                                  Key &old) {
  for (int64_t j = 0; j < b.capacity(); ++j) {
    int64_t s = (hash % b.capacity() + j) % b.capacity();
    old = reinterpret_cast<Bucket::AtomicKey *>(b.keys(s))->load(
        cuda::memory_order_relaxed);
    if (old != Bucket::LockedKey && !::atomicAdd(pins + s, 0) &&
        b.try_lock(s, old))
      return s;
  }
  return -1;
}

// A vacant slot is safe to reserve during lookup: no input can hit its
// sentinel. Live-key replacement waits until all main and overflow hits are
// pinned.
__global__ void cache_lookup_reserve_vacancy(CacheView cache, const Key *keys,
                                             const int64_t *tids, int64_t n,
                                             const uint8_t *status, bool *hits,
                                             int64_t *slots, Key *previous) {
  const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= n)
    return;
  slots[i] = -1;
  hits[i] = false;
  previous[i] = Bucket::EmptyKey;
  const Key key = keys[i];
  if (!Bucket::is_valid(key))
    return;
  const auto tid = tids[i], hash = Table::hash(key);
  const auto h = home(cache.map, tid, hash);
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
    auto old = candidate.original;
    if (bucket.try_lock(slot, old)) {
      previous[i] = old;
      slots[i] = (h.id - h.first) * bucket.capacity() + slot;
    }
  }
}

template <bool Ranked>
__global__ void
reserve_cache_misses(CacheView c, const int *sizes, const Key *keys,
                     const int64_t *tids, int64_t n, const uint8_t *status,
                     const bool *hits, int64_t *slots, Key *old_keys,
                     int64_t *refused,
                     ranked_victims::SortedRankedEvictor ranked) {
  __shared__ ScoreType scratch[kBlock * 8];
  int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= n)
    return;
  if constexpr (Ranked)
    old_keys[i] = Bucket::EmptyKey;
  if (hits[i] || slots[i] >= 0 || status[i] == ProbeStatus::Skipped)
    return;
  auto key = keys[i];
  auto tid = tids[i];
  auto hash = Table::hash(key);
  auto h = home(c.map, tid, hash);
  Key old;
  int64_t slot = -1;
  if (h.capacity) {
    auto b = c.map.table[h.id];
    bool full = sizes[h.id] == b.capacity();
    if (Ranked && full)
      slot =
          claim_cache_slot(b, h.id, hash, true, c.pins, scratch, ranked, old);
    else
      slot = claim_cache_slot(b, h.id, hash, full, c.pins, scratch,
                              DefaultEvictor{}, old);
    if (slot >= 0)
      slot += (h.id - h.first) * b.capacity();
    else {
      auto ov = c.overflow[tid];
      slot = claim_overflow(
          ov, c.pins + c.map.table.capacity() + tid * ov.capacity(), hash, old);
      if (slot >= 0)
        slot += c.overflow_offsets[tid];
    }
  }
  if (slot < 0)
    atomicAdd(refused, int64_t{1});
  else
    old_keys[i] = old;
  slots[i] = slot;
}

// One byte per work list. A block of at most 255 inputs can sum all five
// predicates in one integer reduction/scan without a carry between lists.
static_assert(kBlock <= 255 && kLists <= 8);
__device__ constexpr int field(WorkList list) {
  return 8 * static_cast<int>(list);
}
__device__ uint64_t placement_flags(bool hit, uint8_t status, Key old) {
  const bool skipped = status == ProbeStatus::Skipped;
  const bool fresh = is_admitted(status);
  return (uint64_t(!hit && !skipped) << field(WorkList::Miss)) |
         (uint64_t(!hit && fresh) << field(WorkList::Initialize)) |
         (uint64_t(hit && fresh) << field(WorkList::Backfill)) |
         (uint64_t(!hit && skipped) << field(WorkList::Rejected)) |
         (uint64_t(Bucket::is_valid(old)) << field(WorkList::Victim));
}

// No value has been overwritten during reservation. If any input was refused,
// restore *all* reservations and release this call's hit pins, including on a
// different bucket. Older batches retain their own pins.
__device__ void finish_cache_slot(int64_t i, CacheView c, int *sizes,
                                  int *overflow_sizes, const int64_t *tids,
                                  int64_t n, const bool *hits,
                                  const int64_t *slots, const Key *keys,
                                  const Key *old, const int64_t *refused,
                                  const ScoreType *batch_time) {
  if (i >= n || slots[i] < 0)
    return;
  const auto tid = tids[i], slot = slots[i];
  bool overflow = slot >= c.overflow_offsets[tid];
  const auto w =
      overflow ? c.overflow.bucket_capacity() : c.map.table.bucket_capacity();
  int64_t id = overflow ? tid : c.map.offsets[tid] + slot / w;
  auto b = overflow ? c.overflow[id] : c.map.table[id];
  int64_t s = overflow ? slot - c.overflow_offsets[tid] : slot % w;
  auto pin = c.pins + (overflow ? c.map.table.capacity() : 0) + id * w + s;
  if (*refused) {
    if (hits[i])
      atomicAdd(pin, -1);
    else
      b.unlock(s, old[i]);
    return;
  }
  if (hits[i]) {
    // Ordered lookup deferred the timestamp until every reservation succeeded.
    if (batch_time)
      *b.scores(s) = *batch_time;
    return;
  }
  if (!Bucket::is_valid(old[i]))
    atomicAdd((overflow ? overflow_sizes : sizes) + id, 1);
  *b.scores(s) = batch_time ? *batch_time : Timer::get(nullptr, i);
  *b.digests(s) = Bucket::key_to_digest(keys[i]);
  atomicAdd(pin, 1);
  b.unlock(s, keys[i]);
}

template <bool CountWork>
__global__ void
finish_cache_plan(CacheView cache, int *sizes, int *overflow_sizes,
                  const int64_t *tids, int64_t n, const bool *hits,
                  const int64_t *slots, const Key *keys, const Key *old,
                  const int64_t *refused, const uint8_t *status,
                  uint64_t *block_counts, const ScoreType *batch_time) {
  const int64_t i = int64_t(blockIdx.x) * kBlock + threadIdx.x;
  finish_cache_slot(i, cache, sizes, overflow_sizes, tids, n, hits, slots, keys,
                    old, refused, batch_time);
  if constexpr (CountWork) {
    // Hits, refusals and the partial final block all participate in the reduction.
    using Reduce = cub::BlockReduce<uint64_t, kBlock>;
    __shared__ typename Reduce::TempStorage scratch;
    const auto flags = i < n ? placement_flags(hits[i], status[i], old[i]) : 0;
    const auto counts = Reduce(scratch).Sum(flags);
    if (threadIdx.x == 0)
      block_counts[blockIdx.x] = counts;
  }
}

struct CacheArgs {
  CacheView cache;
  int *sizes, *overflow_sizes;
};
CacheArgs cache_args(const CacheLayout &layout, const Tensor &sizes,
                     const Tensor &ov_sizes, const c10::Device &dev) {
  const auto &[main, overflow, width, offsets, pins] = layout;
  auto num_tables = std::get<1>(main).numel() - 1;
  auto map = make_view(main, dev, num_tables);
  TORCH_CHECK(map.table.num_scores_ == 1, "cache must use timestamps");
  auto ov = make_table(overflow, width, 1, dev);
  TORCH_CHECK(ov.num_buckets_ == num_tables,
              "expected one overflow bucket per table");
  return {{map, ov,
           vector_on(offsets, dev, at::kLong, num_tables, "overflow offsets")
               .data_ptr<int64_t>(),
           vector_on(pins, dev, at::kInt,
                     table_capacity(map.table) + table_capacity(ov), "pins")
               .data_ptr<int>()},
          vector_on(sizes, dev, at::kInt, map.table.num_buckets_, "sizes")
              .data_ptr<int>(),
          vector_on(ov_sizes, dev, at::kInt, num_tables, "overflow sizes")
              .data_ptr<int>()};
}

auto cache_lookup_impl(const CacheLayout &layout, const Tensor &sizes,
                       const Tensor &ov_sizes, const Tensor &keys,
                       const Tensor &tids, const Tensor &status,
                       bool prefer_sorted, const Tensor &refused,
                       uint64_t *block_counts) {
  const auto *k = key_vector(keys);
  auto dev = keys.device();
  c10::cuda::CUDAGuard guard(dev);
  const auto n = keys.numel();
  auto ids =
      vector_on(tids, dev, at::kLong, n, "table IDs").data_ptr<int64_t>();
  auto st = vector_on(status, dev, at::kByte, n, "storage status")
                .data_ptr<uint8_t>();
  auto [c, sz, osz] = cache_args(layout, sizes, ov_sizes, dev);
  auto hits = at::empty_like(status, at::kBool), slots = at::empty_like(tids),
       old = at::empty_like(keys);
  if (n) {
    const auto blocks = (n + kBlock - 1) / kBlock;
    auto stream = at::cuda::getCurrentCUDAStream().stream();
    auto found = hits.data_ptr<bool>();
    auto dest = slots.data_ptr<int64_t>();
    auto old_data = reinterpret_cast<Key *>(old.data_ptr());
    auto failures = refused.data_ptr<int64_t>();
    Tensor timestamp;
    ScoreType *batch_time = nullptr;
    bucket_sorted_evict::SortedBatch batch;
    if (std::getenv("DEMB_DETERMINISM_MODE") != nullptr) {
      timestamp = at::empty({1}, tids.options().dtype(at::kUInt64));
      batch_time = timestamp.data_ptr<ScoreType>();
      ordered::cache::run(c, sz, tids, k, st, {found, dest, old_data, failures},
                          batch_time);
    } else if (bucket_sorted_lookup::use_sorted_lookup(c.map.table, prefer_sorted, n) &&
        bucket_sorted_evict::sort_batch_by_bucket(
            c.map.table, c.map.offsets, k, ids, n, true, stream, batch)) {
      auto scores = at::empty_like(tids);
      const auto buckets = c.map.table.num_buckets_;
      auto tickets = at::zeros({static_cast<int64_t>(buckets)}, tids.options());
      auto needed = at::zeros({static_cast<int64_t>(buckets)}, sizes.options());
      auto vslots = at::empty({n}, sizes.options()),
           vscores = at::empty_like(tids);
      ranked_victims::SortedRankedEvictor evictor{
          batch.bucket_start.data_ptr<int>(), needed.data_ptr<int>(),
          reinterpret_cast<unsigned long long *>(tickets.data_ptr()),
          vslots.data_ptr<int>(),
          reinterpret_cast<ScoreType *>(vscores.data_ptr())};
      constexpr int threads = bucket_sorted_lookup::kThreads;
      constexpr int warps = threads / 32;
      bucket_sorted_lookup::warp_lookup<Table, ScorePolicyType::GlobalTimer,
                                        true, true>
          <<<(batch.max_chunks + warps - 1) / warps, threads, 0, stream>>>(
              c.map.table, c.map.offsets, k, ids, found, dest, nullptr,
              scores.data_ptr<int64_t>(), c.overflow, c.overflow_offsets,
              batch.words(), batch.index_bits,
              batch.chunk_starts.data_ptr<int>(),
              batch.num_chunks.data_ptr<int>(),
              batch.bucket_start.data_ptr<int>(),
              batch.bucket_keys.data_ptr<int>(), c.pins);
      count_cache_misses<<<blocks, kBlock, 0, stream>>>(
          c.map, k, ids, n, found, st, needed.data_ptr<int>());
      rank_cache_misses<<<batch.max_groups, ranked_victims::kThreads, 0,
                          stream>>>(
          c.map.table, c.pins, sz, batch.words(), batch.index_bits,
          batch.group_starts.data_ptr<int>(), batch.num_groups.data_ptr<int>(),
          needed.data_ptr<int>(), evictor.slots, evictor.scores);
      reserve_cache_misses<true><<<blocks, kBlock, 0, stream>>>(
          c, sz, k, ids, n, st, found, dest, old_data, failures, evictor);
    } else {
      cache_lookup_reserve_vacancy<<<blocks, kBlock, 0, stream>>>(
          c, k, ids, n, st, found, dest, old_data);
      reserve_cache_misses<false><<<blocks, kBlock, 0, stream>>>(
          c, sz, k, ids, n, st, found, dest, old_data, failures, {});
    }
    // All reservations and the batch refusal count are ready on this stream.
    // The table gate orders later lookups after the caller has filled the values.
    auto finish =
        block_counts ? finish_cache_plan<true> : finish_cache_plan<false>;
    finish<<<blocks, kBlock, 0, stream>>>(c, sz, osz, ids, n, found, dest, k,
                                          old_data, failures, st, block_counts,
                                          batch_time);
    DEMB_CUDA_KERNEL_LAUNCH_CHECK();
  }
  return std::make_tuple(hits, slots, old, refused);
}

auto cache_lookup_insert_evict(const CacheLayout &layout, const Tensor &sizes,
                               const Tensor &ov_sizes, const Tensor &keys,
                               const Tensor &tids, const Tensor &status,
                               bool prefer_sorted) {
  return cache_lookup_impl(layout, sizes, ov_sizes, keys, tids, status,
                           prefer_sorted, at::zeros({1}, tids.options()),
                           nullptr);
}

// One CTA per list scans the much smaller array of block histograms. The
// final totals share the storage op's refusal and eviction count readback.
constexpr int kScanThreads = 256;
__global__ void placement_block_offsets(const uint64_t *packed, int64_t blocks,
                                        int64_t *offsets, int64_t *totals) {
  const int list = blockIdx.x;
  using Scan = cub::BlockScan<int64_t, kScanThreads>;
  __shared__ typename Scan::TempStorage scratch;
  int64_t base = 0;
  for (int64_t tile = 0; tile < blocks; tile += kScanThreads) {
    const auto i = tile + threadIdx.x;
    int64_t count = i < blocks ? (packed[i] >> (8 * list)) & 255 : 0;
    int64_t prefix, sum;
    Scan(scratch).ExclusiveSum(count, prefix, sum);
    if (i < blocks)
      offsets[list * blocks + i] = base + prefix;
    base += sum;
    __syncthreads();
  }
  if (threadIdx.x == 0)
    totals[list] = base;
}

struct PlacementOutputs {
  int64_t *read_rows, *miss_slots, *miss_tids;
  Key *victims;
  int64_t *victim_slots, *victim_tids;
  int64_t *init_entries, *init_tids;
  Key *init_keys;
  int64_t *rejected, *ready, *pending;
};

__device__ int64_t work_index(WorkList list, const int64_t *offsets,
                              uint64_t local) {
  return offsets[int64_t(list) * gridDim.x + blockIdx.x] +
         ((local >> field(list)) & 255);
}

__global__ void prepare_placement_rows(const bool *hits, const uint8_t *status,
                                       const Key *old, const int64_t *slots,
                                       const int64_t *rows, const int64_t *tids,
                                       const Key *keys, int64_t n,
                                       const int64_t *offsets,
                                       PlacementOutputs out) {
  const auto i = int64_t(blockIdx.x) * kBlock + threadIdx.x;
  const bool valid = i < n;
  const bool hit = valid && hits[i];
  const auto state = valid ? status[i] : uint8_t(ProbeStatus::Skipped);
  const auto previous = valid ? old[i] : Bucket::EmptyKey;
  const auto flags = valid ? placement_flags(hit, state, previous) : 0;
  using Scan = cub::BlockScan<uint64_t, kBlock>;
  __shared__ typename Scan::TempStorage scratch;
  uint64_t local;
  Scan(scratch).ExclusiveSum(flags, local);
  if (!valid)
    return;
  const auto slot = slots[i];
  if (!hit && state != ProbeStatus::Skipped) {
    const auto j = work_index(WorkList::Miss, offsets, local);
    out.read_rows[j] = state == ProbeStatus::Hit ? rows[i] : -1;
    out.miss_slots[j] = slot;
    out.miss_tids[j] = tids[i];
  }
  if (!hit && is_admitted(state)) {
    const auto j = work_index(WorkList::Initialize, offsets, local);
    if (out.init_keys) {
      out.init_entries[j] = slot;
      out.init_tids[j] = tids[i];
      out.init_keys[j] = keys[i];
    } else {
      out.init_entries[j] = i;
    }
  }
  if (Bucket::is_valid(previous)) {
    const auto j = work_index(WorkList::Victim, offsets, local);
    out.victims[j] = previous;
    out.victim_slots[j] = slot;
    out.victim_tids[j] = tids[i];
  }
  if (out.rejected && !hit && state == ProbeStatus::Skipped)
    out.rejected[work_index(WorkList::Rejected, offsets, local)] = i;
  if (out.ready) {
    const bool ready = hit || is_admitted(state);
    out.ready[i] = ready ? slot : -1;
    out.pending[i] = ready ? -1 : slot;
  }
}

// Keep the exact lengths with the offsets that produced them. Mixing counts
// from a different batch could underallocate the outputs of prepare_cache_rows.
struct CachePlacement {
  Tensor keys, tids, status, rows, hits, slots, old, offsets, host_counts;
  c10::cuda::CUDAStream stream;
  at::cuda::CUDAEvent ready;
  bool synchronized = false;

  void synchronize() {
    {
      pybind11::gil_scoped_release release;
      ready.synchronize();
    }
    synchronized = true;
  }
};

CachePlacement cache_place(const CacheLayout &layout, const Tensor &sizes,
                           const Tensor &ov_sizes, const Tensor &keys,
                           const Tensor &tids, const Tensor &status,
                           const Tensor &rows, bool prefer_sorted,
                           const Tensor &work_counts) {
  const auto dev = keys.device();
  c10::cuda::CUDAGuard guard(dev);
  const int64_t n = keys.numel(), blocks = (n + kBlock - 1) / kBlock;
  vector_on(rows, dev, at::kLong, n, "storage rows");
  vector_on(work_counts, dev, at::kLong, -1, "placement counts");
  const bool retain = work_counts.numel() == kCountWords + 1;
  TORCH_CHECK(work_counts.numel() == kCountWords + retain,
              "invalid placement counts");
  auto longs = [&](int64_t count) {
    return at::empty({count}, tids.options());
  };
  auto packed = longs(blocks);
  auto packed_ptr = reinterpret_cast<uint64_t *>(packed.data_ptr<int64_t>());
  auto [hits, slots, old, refused] = cache_lookup_impl(
      layout, sizes, ov_sizes, keys, tids, status, prefer_sorted,
      work_counts.narrow(0, kRefusedCount, 1), packed_ptr);
  auto stream = at::cuda::getCurrentCUDAStream();
  auto offsets = longs(kLists * blocks);
  placement_block_offsets<<<kLists, kScanThreads, 0, stream.stream()>>>(
      packed_ptr, blocks, offsets.data_ptr<int64_t>(),
      work_counts.data_ptr<int64_t>());
  DEMB_CUDA_KERNEL_LAUNCH_CHECK();

  // The pinned allocator tracks the asynchronous copy even on early exit.
  auto host = at::empty_like(
      work_counts, work_counts.options().device(at::kCPU).pinned_memory(true));
  host.copy_(work_counts, /*non_blocking=*/true);
  CachePlacement placement{keys, tids, status, rows, hits, slots, old,
                           offsets, host, stream};
  placement.ready.record(stream);
  return placement;
}

auto prepare_cache_rows(const CachePlacement &placement, bool can_reject,
                        bool inplace, bool sequence) {
  TORCH_CHECK(placement.synchronized,
              "Call placement.synchronize() before prepare_cache_rows");
  const auto &keys = placement.keys;
  const auto &tids = placement.tids;
  c10::cuda::CUDAGuard guard(keys.device());
  auto stream = at::cuda::getCurrentCUDAStream();
  TORCH_CHECK(stream == placement.stream,
              "prepare_cache_rows must run on the cache_place stream");
  const int64_t n = keys.numel(), blocks = (n + kBlock - 1) / kBlock;
  auto longs = [&](int64_t count) {
    return at::empty({count}, tids.options());
  };
  const auto &host = placement.host_counts;
  const auto *counts = host.data_ptr<int64_t>();
  const bool retain = host.numel() == kCountWords + 1;
  // On refusal finish_cache_plan has released reservations. Do not read values.
  auto length = [&](WorkList list) {
    return counts[kRefusedCount] ? int64_t(0) : counts[int(list)];
  };
  const auto misses = length(WorkList::Miss),
             victims = length(WorkList::Victim);
  const auto fresh = length(WorkList::Initialize);
  auto read_rows = longs(misses), miss_slots = longs(misses),
       miss_tids = longs(misses);
  auto victim_keys = at::empty({victims}, keys.options());
  auto victim_slots = longs(victims), victim_tids = longs(victims);
  auto init_entries = longs(fresh), init_tids = longs(inplace ? 0 : fresh);
  auto init_keys = at::empty({inplace ? 0 : fresh}, keys.options());
  auto rejected = longs(can_reject ? length(WorkList::Rejected) : 0);
  auto ready = longs(sequence && misses ? n : 0),
       pending = at::empty_like(ready);
  if (misses || rejected.numel() || victims) {
    PlacementOutputs outputs{
        read_rows.data_ptr<int64_t>(),
        miss_slots.data_ptr<int64_t>(),
        miss_tids.data_ptr<int64_t>(),
        reinterpret_cast<Key *>(victim_keys.data_ptr()),
        victim_slots.data_ptr<int64_t>(),
        victim_tids.data_ptr<int64_t>(),
        init_entries.data_ptr<int64_t>(),
        init_tids.data_ptr<int64_t>(),
        inplace ? nullptr : reinterpret_cast<Key *>(init_keys.data_ptr()),
        can_reject ? rejected.data_ptr<int64_t>() : nullptr,
        ready.numel() ? ready.data_ptr<int64_t>() : nullptr,
        pending.data_ptr<int64_t>()};
    prepare_placement_rows<<<blocks, kBlock, 0, stream.stream()>>>(
        placement.hits.data_ptr<bool>(), placement.status.data_ptr<uint8_t>(),
        key_vector(placement.old), placement.slots.data_ptr<int64_t>(),
        placement.rows.data_ptr<int64_t>(), tids.data_ptr<int64_t>(),
        key_vector(keys), n, placement.offsets.data_ptr<int64_t>(), outputs);
    DEMB_CUDA_KERNEL_LAUNCH_CHECK();
  }
  return std::make_tuple(
      placement.slots, std::make_tuple(read_rows, miss_slots, miss_tids),
      std::make_tuple(victim_keys, victim_slots, victim_tids),
      std::make_tuple(init_entries, init_keys, init_tids), rejected,
      std::make_tuple(ready, pending), counts[int(WorkList::Backfill)] != 0,
      counts[kRefusedCount], counts[kFullCount],
      retain ? counts[kCountWords] : int64_t(0));
}

struct NeedsWork {
  WorkList list;
  const bool *hits;
  const uint8_t *status;
  const Key *old;
  __host__ __device__ bool operator()(int64_t i) const {
    switch (list) {
    case WorkList::Miss:
      return !hits[i] && (status[i] != ProbeStatus::Skipped);
    case WorkList::Initialize:
      return !hits[i] && is_admitted(status[i]);
    case WorkList::Backfill:
      return hits[i] && is_admitted(status[i]);
    case WorkList::Rejected:
      return !hits[i] && status[i] == ProbeStatus::Skipped;
    case WorkList::Victim:
      return (old[i] & Bucket::ReserveKeyMask) != Bucket::ReserveKeyMask;
    default:
      return false;
    }
  }
};

// Preserve input order for initialization and gather all exact lengths,
// including the failure count, with one device-to-host transfer for the Python
// value path.
auto compact_placement(const Tensor &hits, const Tensor &status,
                       const Tensor &old, const Tensor &refused,
                       bool can_reject, const OptionalTensor &work_counts) {
  const Key *previous = key_vector(old);
  auto device = old.device();
  c10::cuda::CUDAGuard guard(device);
  const auto n = old.numel();
  auto h = vector_on(hits, device, at::kBool, n, "cache hits").data_ptr<bool>();
  auto st = vector_on(status, device, at::kByte, n, "storage status")
                .data_ptr<uint8_t>();
  constexpr int lists = kLists;
  auto options = old.options().dtype(at::kLong);
  bool retaining = work_counts && work_counts->numel() == kCountWords + 1;
  auto counts = work_counts
                    ? vector_on(*work_counts, device, at::kLong,
                                kCountWords + retaining, "placement counts")
                    : at::zeros({kCountWords}, options);
  counts.narrow(0, lists, 1)
      .copy_(vector_on(refused, device, at::kLong, 1, "refused"));
  std::vector<Tensor> output;
  auto stream = at::cuda::getCurrentCUDAStream().stream();
  for (int i = 0; i < lists; ++i) {
    WorkList list = static_cast<WorkList>(i);
    bool enabled = can_reject || list != WorkList::Rejected;
    auto offsets = at::empty({enabled ? n : 0}, options);
    if (enabled && n) {
      auto flags =
          thrust::make_transform_iterator(thrust::counting_iterator<int64_t>(0),
                                          NeedsWork{list, h, st, previous});
      select_index_async<int64_t, int64_t>(
          n, flags, offsets.data_ptr<int64_t>(), counts.data_ptr<int64_t>() + i,
          device, stream);
    }
    output.push_back(offsets);
  }
  const auto host = counts.cpu();
  const auto *lengths = host.data_ptr<int64_t>();
  for (int i = 0; i < lists; ++i)
    output[i] = output[i].narrow(0, 0, lengths[i]);
  return std::make_tuple(output, lengths[kRefusedCount], lengths[kFullCount],
                         retaining ? lengths[kCountWords] : int64_t{0});
}

// Gather exchange metadata in input order. Newly placed rows can still hold
// the victim's value, so only pre-existing storage hits supply a read row.
__global__ void gather_miss_rows_kernel(
    const int64_t *positions, int64_t count, int64_t n, const int64_t *slots,
    const int64_t *tids, const int64_t *rows, const uint8_t *status,
    int64_t *miss_slots, int64_t *miss_tids, int64_t *read_rows) {
  const auto j = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (j < count) {
    const auto i = positions[j];
    CUDA_KERNEL_ASSERT(i >= 0 && i < n);
    miss_slots[j] = slots[i];
    miss_tids[j] = tids[i];
    read_rows[j] = status[i] == ProbeStatus::Hit ? rows[i] : -1;
  }
}

auto gather_cache_miss_rows(const Tensor &positions, const Tensor &slots,
                            const Tensor &tids, const Tensor &rows,
                            const Tensor &status) {
  auto dev = tids.device();
  c10::cuda::CUDAGuard guard(dev);
  const auto n = tids.numel(), count = positions.numel();
  auto src = vector_on(positions, dev, at::kLong, count, "positions")
                 .data_ptr<int64_t>();
  auto indices =
      vector_on(slots, dev, at::kLong, n, "cache slots").data_ptr<int64_t>();
  auto ids =
      vector_on(tids, dev, at::kLong, n, "table IDs").data_ptr<int64_t>();
  auto storage_rows =
      vector_on(rows, dev, at::kLong, n, "storage rows").data_ptr<int64_t>();
  auto states = vector_on(status, dev, at::kByte, n, "storage status")
                    .data_ptr<uint8_t>();
  auto miss_slots = at::empty_like(positions),
       miss_tids = at::empty_like(positions),
       read_rows = at::empty_like(positions);
  if (count) {
    gather_miss_rows_kernel<<<(count + kBlock - 1) / kBlock, kBlock, 0,
                              at::cuda::getCurrentCUDAStream().stream()>>>(
        src, count, n, indices, ids, storage_rows, states,
        miss_slots.data_ptr<int64_t>(), miss_tids.data_ptr<int64_t>(),
        read_rows.data_ptr<int64_t>());
    DEMB_CUDA_KERNEL_LAUNCH_CHECK();
  }
  return std::make_tuple(miss_slots, miss_tids, read_rows);
}

} // namespace
} // namespace dyn_emb::inclusive

void bind_inclusive_placement(pybind11::module &m) {
  using namespace dyn_emb::inclusive;
  using pybind11::arg;
  m.def("storage_lookup_admit_insert", &storage_lookup_admit_insert,
        "Use ordered storage placement when DEMB_DETERMINISM_MODE is set.",
        arg("keys"), arg("tids"), arg("table"), arg("rows"), arg("scores"),
        arg("policy"), arg("frequency_admission"), arg("increments"),
        arg("admission_mask"),
        arg("row_counts"), arg("row_limits"), arg("work_counts"),
        arg("retry_offsets") = std::nullopt, arg("retained") = std::nullopt,
        arg("allow_eviction") = true);
  pybind11::class_<CachePlacement>(m, "CachePlacement")
      .def("synchronize", &CachePlacement::synchronize,
           "Wait for this batch's placement counts, not later stream work.");
  m.def("cache_place", &cache_place);
  m.def("prepare_cache_rows", &prepare_cache_rows);
  m.def("cache_lookup_insert_evict",
        &cache_lookup_insert_evict,
        "Publish and pin placements, or release the batch's reservations on refusal. "
        "The caller must order later lookups after filling the reserved value rows.");
  m.def(
      "new_placement_counts",
      [](const Tensor &tids, bool retain) {
        return at::zeros({kCountWords + retain}, tids.options());
      },
      arg("tids"), arg("retain") = false);
  m.def("compact_placement", &compact_placement);
  m.def("compact_placement", [](const Tensor &hits, const Tensor &status,
                                const Tensor &old, const Tensor &refused,
                                bool can_reject) {
    auto [work, failures, full, failed] =
        compact_placement(hits, status, old, refused, can_reject, std::nullopt);
    return std::make_tuple(work, failures);
  });
  m.def("gather_cache_miss_rows", &gather_cache_miss_rows);
}
#endif
