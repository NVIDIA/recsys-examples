// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "inclusive_table_view.cuh"
#include "jit/evict_comparators.cuh"
#include "placement_victims.cuh"
#include <ATen/cuda/CUDAContext.h>
#include <cub/device/device_scan.cuh>
#include <cub/device/device_radix_sort.cuh>
#include <cub/device/device_select.cuh>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/iterator/transform_iterator.h>

namespace dyn_emb::inclusive {
struct Home {
  int64_t id, first, capacity;
};
__device__ inline Home home(TableView map, int64_t tid, int64_t hash) {
  Home h{};
  map.table.home_bucket(map.offsets, tid, hash, &h.id, &h.first, &h.capacity);
  return h;
}

// All statuses from Empty onwards represent an admitted storage miss.
enum ProbeStatus : uint8_t { Skipped, Hit, Empty, Reclaimed, Full, NoCapacity };
__host__ __device__ inline bool is_admitted(uint8_t status) {
  return status >= ProbeStatus::Empty;
}
__host__ __device__ constexpr bool uses_frequency(ScorePolicyType policy) {
  return policy == ScorePolicyType::Accumulate ||
         policy == ScorePolicyType::LruLfu;
}

struct NeedsStorageSlot {
  bool require_storage;
  __host__ __device__ bool operator()(uint8_t state) const {
    return state == ProbeStatus::Full ||
           (require_storage && state == ProbeStatus::NoCapacity);
  }
};

// The gate and unique inputs give each installed slot a single writer.
struct InsertBatch {
  int *sizes;
  int64_t *rows, *row_counts;
  const int64_t *row_limits;
  ScoreType *saved_scores;
  int64_t *output_rows;
  int64_t *slots;
  uint8_t *status;

  __device__ void record(int64_t i, ProbeStatus state, int64_t slot,
                         ScoreType score) const {
    status[i] = static_cast<uint8_t>(state);
    slots[i] = slot;
    saved_scores[i] = score;
  }
};

// Deterministic storage placement. The gate excludes independent writers and
// inputs are unique by (table, key). Only the bucket owner chooses new slots.
namespace ordered {
namespace cg = cooperative_groups;
constexpr int kBlock = 128;

__global__ void lookup(StorageView st, int64_t n, const Key *keys,
                       const int64_t *tids, const bool *mask, InsertBatch out,
                       int64_t *buckets, int64_t *positions, ScoreType *now) {
  const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= n)
    return;
  if (!i)
    *now = ScorePolicy<ScorePolicyType::GlobalTimer>::get(nullptr, 0);
  positions[i] = i;
  buckets[i] = st.map.table.num_buckets_; // non-participants sort last
  out.status[i] = ProbeStatus::Skipped;
  out.slots[i] = out.output_rows[i] = -1;
  if (!Bucket::is_valid(keys[i]))
    return;
  const auto hash = Table::hash(keys[i]);
  const auto h = home(st.map, tids[i], hash);
  if (h.capacity) {
    auto b = st.map.table[h.id];
    int64_t slot = -1, step = 0;
    if (b.probe(keys[i], slot, step) == Bucket::ProbeResult::Existed) {
      // Other threads may still probe these digests. Only this key's owner
      // can match it, and the digest is unchanged until all probes finish.
      reinterpret_cast<Bucket::AtomicKey *>(b.keys(slot))->store(
          Bucket::LockedKey, cuda::memory_order_relaxed);
      out.status[i] = ProbeStatus::Hit;
      out.slots[i] = h.id * b.capacity() + slot;
      out.output_rows[i] = st.row_from_flat(tids[i], out.slots[i]);
      return;
    }
  }
  if (mask && !mask[i])
    return;
  if (!h.capacity) {
    out.status[i] = ProbeStatus::NoCapacity;
    return;
  }
  buckets[i] = h.id;
}

// The first vacancy in cyclic probe order is always reachable. Until the
// bucket is full, an empty slot must never be skipped for a later tombstone.
__device__ int64_t first_vacancy(cg::thread_block_tile<32, cg::thread_block> warp,
                                 Bucket b, int64_t hash) {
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

template <class Compare>
__device__ int64_t victim(cg::thread_block_tile<32, cg::thread_block> warp,
                          Bucket b) {
  auto best = Compare::worst();
  int64_t slot = -1;
  for (int64_t s = warp.thread_rank(); s < b.capacity(); s += 32) {
    if (b.is_locked(s))
      continue;
    const auto rank = Compare{}.rank(b.scores(s), 0);
    if (Compare::less(rank, best)) {
      best = rank;
      slot = s;
    }
  }
  for (int step = 16; step; step /= 2) {
    const auto other = warp.shfl_down(best, step);
    const auto pos = warp.shfl_down(slot, step);
    if (Compare::less(other, best) ||
        (!Compare::less(best, other) && pos >= 0 && pos < slot)) {
      best = other;
      slot = pos;
    }
  }
  return warp.shfl(slot, 0);
}

template <class Compare>
__global__ void reserve(StorageView st, int64_t n, const Key *keys,
                        const int64_t *tids, const int64_t *buckets,
                        const int64_t *order, InsertBatch out, bool evict) {
  auto warp = cg::tiled_partition<32>(cg::this_thread_block());
  const auto begin = (int64_t(blockIdx.x) * blockDim.x + threadIdx.x) / 32;
  if (begin >= n)
    return;
  const auto id = buckets[begin];
  if (id == st.map.table.num_buckets_ || (begin && buckets[begin - 1] == id))
    return;
  auto b = st.map.table[id];
  for (auto j = begin; j < n && buckets[j] == id; ++j) {
    const auto i = order[j];
    const auto vacancy = first_vacancy(warp, b, Table::hash(keys[i]));
    auto slot = vacancy;
    if (slot < 0 && evict)
      slot = victim<Compare>(warp, b);
    warp.sync();
    if (warp.thread_rank() == 0) {
      out.status[i] = ProbeStatus::Full;
      out.slots[i] = -(id + 1);
      if (slot >= 0) {
        const auto old = *b.keys(slot);
        if (vacancy >= 0) {
          out.status[i] = old == Bucket::EmptyKey ? ProbeStatus::Empty
                                                 : ProbeStatus::Reclaimed;
          ++out.sizes[id];
        } else {
          // Reuse the ordinary path's score buffer for the displaced key.
          out.saved_scores[i] = old;
        }
        *b.keys(slot) = Bucket::LockedKey;
        out.slots[i] = id * b.capacity() + slot;
        out.output_rows[i] = st.row_from_flat(tids[i], out.slots[i]);
      }
    }
    warp.sync();
  }
}

// Allocate only never-used physical rows. The sorted misses of a table are
// contiguous even if the caller interleaved tables. Scan all tables together
// in (bucket, input position) order, then subtract the preceding tables' count.
struct NeedsRow {
  const int64_t *order, *slots, *rows;
  __device__ int64_t operator()(int64_t j) const {
    const auto i = order[j];
    return slots[i] >= 0 && rows[i] < 0;
  }
};

__device__ int64_t lower_bound_bucket(const int64_t *ids, int64_t n, int64_t id) {
  int64_t lo = 0;
  while (lo < n) {
    const auto mid = lo + (n - lo) / 2;
    if (ids[mid] < id)
      lo = mid + 1;
    else
      n = mid;
  }
  return lo;
}

__global__ void reserve_rows(const int64_t *offsets, int64_t num_tables,
                             int64_t n, const int64_t *buckets,
                             const int64_t *prefix, int64_t *counts,
                             int64_t *bases) {
  const auto tid = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  // Without fresh rows, publish never reads bases, even for a reused slot.
  if (tid >= num_tables || prefix[n - 1] == 0)
    return;
  const auto begin = tid == 0 ? 0 : lower_bound_bucket(buckets, n, offsets[tid]);
  // Non-participants have zero flags and sort after the last table.
  const auto end = tid + 1 == num_tables
                       ? n
                       : lower_bound_bucket(buckets, n, offsets[tid + 1]);
  const auto before = begin ? prefix[begin - 1] : 0;
  const auto through = end ? prefix[end - 1] : 0;
  bases[tid] = counts[tid] - before;
  counts[tid] += through - before;
}

__global__ void publish(Table table, int64_t n, const Key *keys,
                        const int64_t *tids, const ScoreType *scores,
                        ScorePolicyType policy, const ScoreType *now,
                        InsertBatch out, const int64_t *full_count,
                        int64_t *full_inputs, int64_t *victim_tids,
                        int64_t *failed_count, const int64_t *order,
                        const int64_t *prefix, const int64_t *bases) {
  const auto j = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (j >= n)
    return;
  if (victim_tids && j < *full_count) {
    const auto src = full_inputs[j];
    if (out.slots[src] >= 0) {
      reinterpret_cast<Key *>(full_inputs)[j] = out.saved_scores[src];
      victim_tids[j] = tids[src];
    } else {
      victim_tids[j] = -1;
      atomicAdd(failed_count, int64_t{1});
    }
  }
  const auto i = bases ? order[j] : j;
  const auto flat = out.slots[i];
  if (flat < 0)
    return;
  if (bases && out.output_rows[i] < 0) {
    const auto tid = tids[i];
    const auto row = bases[tid] + prefix[j] - 1;
    CUDA_KERNEL_ASSERT(row >= 0 && row < out.row_limits[tid]);
    out.output_rows[i] = out.rows[flat] = row;
  }
  auto b = table[flat / table.bucket_capacity()];
  auto slot = flat % table.bucket_capacity();
  const bool hit = out.status[i] == ProbeStatus::Hit;
  if (!hit)
    *b.digests(slot) = Bucket::key_to_digest(keys[i]);
  if (policy == ScorePolicyType::GlobalTimer || policy == ScorePolicyType::LruLfu)
    *b.scores(slot) = *now;
  if (uses_frequency(policy)) {
    auto *freq = b.reduction_score(slot);
    *freq = scores[i] + (hit ? *freq : 0);
  } else if (policy == ScorePolicyType::Assign) {
    *b.scores(slot) = scores[i];
  } else if (!hit && policy != ScorePolicyType::GlobalTimer) {
    *b.scores(slot) = policy == ScorePolicyType::Flag ? 1 : 0;
  }
  b.unlock(slot, keys[i]);
}

inline void run(StorageView storage, const Tensor &tids, const Key *keys,
                const ScoreType *scores, ScorePolicyType policy,
                const bool *mask, int64_t num_tables, InsertBatch out,
                int64_t *full_inputs, int64_t *full_count, int64_t *victim_tids,
                int64_t *failed_count, bool allow_eviction) {
  const auto n = tids.numel();
  const auto map = storage.map;
  const auto stream = at::cuda::getCurrentCUDAStream().stream();
  const auto blocks = (n + kBlock - 1) / kBlock;
  const auto *t = tids.data_ptr<int64_t>();
  auto timestamp = at::empty({1}, tids.options().dtype(at::kUInt64));
  auto *now = timestamp.data_ptr<ScoreType>();
  auto ids = at::empty_like(tids);
  auto sorted = at::empty_like(tids);
  auto order = at::empty_like(tids);
  // Include the sentinel even when the bucket count is a power of two.
  int bits = 1;
  for (auto last = map.table.num_buckets_; last >>= 1;)
    ++bits;
  auto sort = [&](void *scratch, size_t &bytes) {
    return cub::DeviceRadixSort::SortPairs(
        scratch, bytes, ids.data_ptr<int64_t>(), sorted.data_ptr<int64_t>(),
        full_inputs, order.data_ptr<int64_t>(), n, 0, bits, stream);
  };
  auto flags = thrust::make_transform_iterator(
      out.status, NeedsStorageSlot{!allow_eviction});
  auto compact = [&](void *scratch, size_t &bytes) {
    return cub::DeviceSelect::Flagged(
        scratch, bytes, thrust::counting_iterator<int64_t>(0), flags,
        full_inputs, full_count, n, stream);
  };
  // The unsorted bucket IDs are dead after SortPairs.
  auto *prefix = ids.data_ptr<int64_t>();
  auto bases = out.rows ? at::empty({num_tables}, tids.options()) : Tensor{};
  auto scan = [&](void *scratch, size_t &bytes) {
    auto fresh = thrust::make_transform_iterator(
        thrust::counting_iterator<int64_t>(0),
        NeedsRow{order.data_ptr<int64_t>(), out.slots, out.output_rows});
    return cub::DeviceScan::InclusiveSum(scratch, bytes, fresh, prefix, n, stream);
  };
  size_t sort_bytes = 0, select_bytes = 0, scan_bytes = 0;
  if (out.rows)
    C10_CUDA_CHECK(scan(nullptr, scan_bytes));
  C10_CUDA_CHECK(sort(nullptr, sort_bytes));
  C10_CUDA_CHECK(compact(nullptr, select_bytes));
  auto scratch = at::empty(
      {static_cast<int64_t>(std::max({sort_bytes, select_bytes, scan_bytes}))},
      tids.options().dtype(at::kByte));

  // The full-bucket queue can hold input positions until the sort is done.
  lookup<<<blocks, kBlock, 0, stream>>>(
      storage, n, keys, t, mask, out, ids.data_ptr<int64_t>(), full_inputs, now);
  DEMB_CUDA_KERNEL_LAUNCH_CHECK();
  C10_CUDA_CHECK(sort(scratch.data_ptr(), sort_bytes));
  auto kernel = policy == ScorePolicyType::LruLfu
                    ? reserve<LexFreqTsComparator>
                    : reserve<SingleScoreComparator>;
  constexpr int warps = kBlock / 32;
  kernel<<<(n + warps - 1) / warps, kBlock, 0, stream>>>(
      storage, n, keys, t, sorted.data_ptr<int64_t>(), order.data_ptr<int64_t>(),
      out, allow_eviction);
  DEMB_CUDA_KERNEL_LAUNCH_CHECK();
  if (out.rows) {
    C10_CUDA_CHECK(scan(scratch.data_ptr(), scan_bytes));
    reserve_rows<<<(num_tables + kBlock - 1) / kBlock, kBlock, 0, stream>>>(
        map.offsets, num_tables, n, sorted.data_ptr<int64_t>(), prefix,
        out.row_counts, bases.data_ptr<int64_t>());
    DEMB_CUDA_KERNEL_LAUNCH_CHECK();
  }
  // Retain victims in original input order, including failed reservations.
  C10_CUDA_CHECK(compact(scratch.data_ptr(), select_bytes));
  publish<<<blocks, kBlock, 0, stream>>>(
      map.table, n, keys, t, scores, policy, now, out, full_count, full_inputs,
      victim_tids, failed_count, order.data_ptr<int64_t>(), prefix,
      out.rows ? bases.data_ptr<int64_t>() : nullptr);
  DEMB_CUDA_KERNEL_LAUNCH_CHECK();
}
} // namespace ordered
} // namespace dyn_emb::inclusive
