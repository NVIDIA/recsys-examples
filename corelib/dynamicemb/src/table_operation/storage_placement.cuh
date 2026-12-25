// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "inclusive_table_view.cuh"
#include "jit/evict_comparators.cuh"
#include "jit/jit_link.h"
#include "placement_victims.cuh"
#include "ordered_lookup.cuh"
#include "ordered_victims.cuh"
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

struct CounterView {
  TableView map;
  int *sizes;
  int64_t threshold;
  // After placement, only keys awaiting publication have a nonnegative slot.
  int64_t *slots;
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

template <bool HasCounter>
__global__ void lookup(StorageView st, int64_t n, const Key *keys,
                       const int64_t *tids, const bool *mask, InsertBatch out,
                       int64_t *buckets, int64_t *positions, ScoreType *now,
                       CounterView c, BucketLayout layout, const ScoreType *freq,
                       const int64_t *increments) {
  const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  // Keep the warp intact through both probes. Only storage misses submit
  // a counter query. Neither table changes digests during this kernel.
  const Key key = i < n ? keys[i] : Bucket::EmptyKey;
  const bool valid = Bucket::is_valid(key);
  const auto tid = valid ? tids[i] : 0;
  const auto hash = Table::hash(key);
  const auto h = valid ? home(st.map, tid, hash) : Home{};
  const auto slot = find_slot(st.map.table, h.id, h.capacity, key, hash);
  Home ch{};
  int64_t counter_slot = -1;
  if constexpr (HasCounter) {
    if (valid && slot < 0)
      ch = home(c.map, tid, hash);
    counter_slot = find_slot(c.map.table, ch.id, ch.capacity, key, hash);
  }
  if (i >= n)
    return;
  if (!i)
    *now = ScorePolicy<ScorePolicyType::GlobalTimer>::get(nullptr, 0);
  if constexpr (HasCounter)
    c.slots[i] = -1;
  positions[i] = i;
  buckets[i] = layout.sentinel;
  out.status[i] = ProbeStatus::Skipped;
  out.slots[i] = out.output_rows[i] = -1;
  if (!valid)
    return;
  if (slot >= 0) {
    // Only this input can match the key, but other warps can still read it.
    auto b = st.map.table[h.id];
    reinterpret_cast<Bucket::AtomicKey *>(b.keys(slot))->store(
        Bucket::LockedKey, cuda::memory_order_relaxed);
    if constexpr (HasCounter) {
      if (freq)
        out.saved_scores[i] = freq[i];
    }
    out.status[i] = ProbeStatus::Hit;
    out.slots[i] = h.id * b.capacity() + slot;
    out.output_rows[i] = st.row_from_flat(tid, out.slots[i]);
    return;
  }
  if constexpr (HasCounter) {
    int64_t delta = freq ? static_cast<int64_t>(freq[i])
                         : increments ? increments[i] : 1;
    if (counter_slot >= 0) {
      auto b = c.map.table[ch.id];
      delta += *b.scores(counter_slot);
      c.slots[i] = ch.id * b.capacity() + counter_slot;
    } else if (ch.capacity && delta < c.threshold) {
      buckets[i] = layout.counter_begin + ch.id;
    }
    out.saved_scores[i] = delta;
    if (delta < c.threshold)
      return;
  } else if (mask && !mask[i]) {
    return;
  }
  if (!h.capacity) {
    out.status[i] = ProbeStatus::NoCapacity;
    return;
  }
  buckets[i] = h.id;
}

// The first vacancy in cyclic probe order is always reachable. Until the
// bucket is full, an empty slot must never be skipped for a later tombstone.
__device__ int64_t first_vacancy(Warp warp, Bucket b, int64_t hash) {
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

// Unique inputs own distinct hits. Finish every release before looking for
// vacancies, including releases from later inputs in a different block.
__global__ void update_counter_hits(CounterView c, int64_t n,
                                    const ScoreType *totals) {
  const auto i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= n || c.slots[i] < 0)
    return;
  const auto flat = c.slots[i], width = c.map.table.bucket_capacity();
  const auto id = flat / width;
  auto b = c.map.table[id];
  auto slot = flat % width;
  if (static_cast<int64_t>(totals[i]) >= c.threshold) {
    *b.scores(slot) = 0;
    *b.digests(slot) = Bucket::reclaimed_digest();
    *b.keys(slot) = Bucket::ReclaimKey;
    atomicSub(c.sizes + id, 1);
    c.slots[i] = -1;
  } else {
    *b.scores(slot) = totals[i];
    *b.keys(slot) = Bucket::LockedKey;
  }
}

__device__ void place_counter(CounterView c, Bucket b, int64_t id, int64_t slot,
                              int64_t i, Key key, ScoreType total) {
  *b.keys(slot) = Bucket::LockedKey;
  *b.digests(slot) = Bucket::key_to_digest(key);
  *b.scores(slot) = total;
  c.slots[i] = id * b.capacity() + slot;
}

__device__ void place_storage(StorageView st, Bucket b, int64_t id, int64_t slot,
                              int64_t i, const int64_t *tids, InsertBatch out,
                              Key *displaced, bool vacant) {
  out.status[i] = ProbeStatus::Full;
  if (slot < 0) {
    out.slots[i] = -(id + 1);
    return;
  }
  if (vacant) {
    out.status[i] = *b.keys(slot) == Bucket::EmptyKey ? ProbeStatus::Empty
                                                    : ProbeStatus::Reclaimed;
    ++out.sizes[id];
  } else if (displaced) {
    displaced[i] = *b.keys(slot);
  }
  *b.keys(slot) = Bucket::LockedKey;
  out.slots[i] = id * b.capacity() + slot;
  out.output_rows[i] = st.row_from_flat(tids[i], out.slots[i]);
}

// Custom ranking is linked into a separate cubin. The bucket owner passes
// it the remaining range only after all reachable vacancies have been taken.
struct DeferRanking {};

// Vacancies must be filled in probe order. Once none remain, all later
// requests compete for the same fixed set of unprotected victims.
template <class Compare, bool Counter>
__device__ void reserve_bucket(Warp warp, BucketGroup group, int64_t id,
                               StorageView st, CounterView c, const Key *keys,
                               const int64_t *tids, InsertBatch out,
                               Key *displaced, bool evict, FullBuckets queue) {
  auto b = Counter ? c.map.table[id] : st.map.table[id];
  for (auto j = group.begin; group.contains(j); ++j) {
    const auto i = group.order[j];
    const auto vacancy = first_vacancy(warp, b, Table::hash(keys[i]));
    auto slot = vacancy;
    if (slot < 0 && evict) {
      if constexpr (std::is_same_v<Compare, DeferRanking>) {
        queue.enqueue(j);
        return;
      } else {
        if (queue.starts && b.capacity() <= FullBuckets::kMaxWidth &&
            group.contains(j + FullBuckets::kMinRequests - 1)) {
          queue.enqueue(j);
          return;
        }
        slot = victim<Compare>(warp, b);
      }
    }
    if (Counter && slot < 0)
      return;
    warp.sync();
    if (warp.thread_rank() == 0) {
      if constexpr (Counter) {
        if (vacancy >= 0)
          ++c.sizes[id];
        place_counter(c, b, id, slot, i, keys[i], out.saved_scores[i]);
      } else {
        place_storage(st, b, id, slot, i, tids, out, displaced, vacancy >= 0);
      }
    }
    warp.sync();
  }
}

template <class Compare, bool HasCounter>
__global__ void reserve(StorageView st, CounterView c, BucketLayout layout,
                        int64_t n, const Key *keys, const int64_t *tids,
                        const int64_t *buckets, const int64_t *order,
                        InsertBatch out, Key *displaced, bool evict,
                        FullBuckets queue, FullBuckets storage_queue) {
  auto warp = cg::tiled_partition<32>(cg::this_thread_block());
  const auto begin = (int64_t(blockIdx.x) * blockDim.x + threadIdx.x) / 32;
  if (begin >= n)
    return;
  const auto id = buckets[begin];
  if (id == layout.sentinel || (begin && buckets[begin - 1] == id))
    return;
  const BucketGroup group{buckets, order, begin, n, id};
  if constexpr (HasCounter) {
    if (id >= layout.counter_begin) {
      reserve_bucket<SingleScoreComparator, true>(
          warp, group, id - layout.counter_begin, st, c, keys, tids, out,
          displaced, true, queue);
      return;
    }
  }
  // Built-in ranking without a counter stays entirely in the owning warp.
  constexpr bool use_queue = HasCounter || std::is_same_v<Compare, DeferRanking>;
  reserve_bucket<Compare, false>(warp, group, id, st, c, keys, tids, out,
                                 displaced, evict,
                                 use_queue ? storage_queue : FullBuckets{});
}

template <class Compare> auto reserve_kernel(bool has_counter) {
  return has_counter ? reserve<Compare, true> : reserve<Compare, false>;
}

// A block owns one queued bucket. Threads apply disjoint ranks directly to
// the stable input order. Surplus storage requests still need failure records.
template <int Items>
__device__ void replace_bucket(BucketGroup group, BucketLayout layout,
                               StorageView st, CounterView c, const Key *keys,
                               const int64_t *tids, InsertBatch out,
                               Key *displaced) {
  const bool counter = group.id >= layout.counter_begin;
  const auto id = counter ? group.id - layout.counter_begin : group.id;
  auto b = counter ? c.map.table[id] : st.map.table[id];
  using Order = VictimOrder<Items>;
  __shared__ typename Order::Scratch scratch;
  Order order;
  order.rank(b, scratch);
#pragma unroll
  for (int k = 0; k < Items; ++k) {
    const auto j = group.begin + threadIdx.x * Items + k;
    if (!group.contains(j))
      break;
    const auto i = group.order[j];
    const auto slot = order.slots[k];
    if (counter) {
      if (slot >= 0)
        place_counter(c, b, id, slot, i, keys[i], out.saved_scores[i]);
    } else {
      place_storage(st, b, id, slot, i, tids, out, displaced, false);
    }
  }
  if (!counter) {
    for (auto j = group.begin + Items * blockDim.x + threadIdx.x;
         group.contains(j); j += blockDim.x)
      place_storage(st, b, id, -1, group.order[j], tids, out, displaced, false);
  }
}

enum class BucketWidths { Small, Wide, Mixed };

template <BucketWidths Widths>
__global__ void replace_full_buckets(
    FullBuckets queue, BucketLayout layout, StorageView st, CounterView c,
    int64_t n, const Key *keys, const int64_t *tids, const int64_t *buckets,
    const int64_t *order, InsertBatch out, Key *displaced) {
  for (int64_t q = blockIdx.x; q < *queue.count; q += gridDim.x) {
    const auto begin = queue.starts[q];
    const BucketGroup group{buckets, order, begin, n, buckets[begin]};
    // Equal widths need no per-bucket dispatch. With mixed widths the
    // entire block chooses the sorter for the table it owns.
    bool small = Widths == BucketWidths::Small;
    if constexpr (Widths == BucketWidths::Mixed) {
      const auto width = group.id < layout.counter_begin
                             ? st.map.table.bucket_capacity()
                             : c.map.table.bucket_capacity();
      small = width <= FullBuckets::kThreads;
    }
    if (small)
      replace_bucket<1>(group, layout, st, c, keys, tids, out, displaced);
    else
      replace_bucket<FullBuckets::kMaxWidth / FullBuckets::kThreads>(
          group, layout, st, c, keys, tids, out, displaced);
    __syncthreads();
  }
}

inline auto replacement_kernel(int64_t storage_width, int64_t counter_width) {
  if (std::max(storage_width, counter_width) <= FullBuckets::kThreads)
    return replace_full_buckets<BucketWidths::Small>;
  if (std::min(storage_width, counter_width) > FullBuckets::kThreads)
    return replace_full_buckets<BucketWidths::Wide>;
  return replace_full_buckets<BucketWidths::Mixed>;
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
  // Counter requests and inactive inputs sort last with zero row flags.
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
                        InsertBatch out, const Key *displaced,
                        const int64_t *full_count,
                        int64_t *full_inputs, int64_t *victim_tids,
                        int64_t *failed_count, const int64_t *order,
                        const int64_t *prefix, const int64_t *bases,
                        CounterView c) {
  const auto j = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (j >= n)
    return;
  if (victim_tids && j < *full_count) {
    const auto src = full_inputs[j];
    if (out.slots[src] >= 0) {
      reinterpret_cast<Key *>(full_inputs)[j] = displaced[src];
      victim_tids[j] = tids[src];
    } else {
      victim_tids[j] = -1;
      atomicAdd(failed_count, int64_t{1});
    }
  }
  const auto i = bases ? order[j] : j;
  if (c.slots && c.slots[i] >= 0) {
    const auto flat = c.slots[i], width = c.map.table.bucket_capacity();
    auto slot = flat % width;
    c.map.table[flat / width].unlock(slot, keys[i]);
  }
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
                const bool *mask, CounterView c, const int64_t *increments,
                int64_t num_tables, InsertBatch out,
                int64_t *full_inputs, int64_t *full_count, int64_t *victim_tids,
                int64_t *failed_count, bool allow_eviction, int64_t *group_count,
                const EvictionPolicy *eviction_policy) {
  const auto custom = eviction_policy && allow_eviction
                          ? eviction_policy->ordered_placement()
                          : nullptr;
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
  // Each bucket occupies at least one full key in an int64-sized byte tensor,
  // so both bucket counts and their sum fit in int64_t.
  const int64_t storage_buckets = map.table.num_buckets_;
  const int64_t counter_buckets = c.slots ? c.map.table.num_buckets_ : 0;
  const BucketLayout layout{storage_buckets, storage_buckets + counter_buckets};
  const auto bits = layout.sort_bits();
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

  // LFU admission totals must survive storage eviction. For other policies
  // counter and storage reservations use disjoint indices in saved_scores.
  const bool use_totals = c.slots && uses_frequency(policy);
  Tensor victim_keys;
  Key *displaced = victim_tids ? out.saved_scores : nullptr;
  if (victim_tids && use_totals) {
    victim_keys = at::empty_like(tids, at::kUInt64);
    displaced = victim_keys.data_ptr<Key>();
  }

  auto probe = c.slots ? lookup<true> : lookup<false>;
  probe<<<blocks, kBlock, 0, stream>>>(
      storage, n, keys, t, mask, out, ids.data_ptr<int64_t>(), full_inputs, now,
      c, layout, use_totals ? scores : nullptr, increments);
  DEMB_CUDA_KERNEL_LAUNCH_CHECK();
  if (c.slots) {
    update_counter_hits<<<blocks, kBlock, 0, stream>>>(c, n, out.saved_scores);
    DEMB_CUDA_KERNEL_LAUNCH_CHECK();
  }
  C10_CUDA_CHECK(sort(scratch.data_ptr(), sort_bytes));
  auto kernel = reserve_kernel<SingleScoreComparator>(c.slots != nullptr);
  if (custom)
    kernel = reserve_kernel<DeferRanking>(c.slots != nullptr);
  else if (policy == ScorePolicyType::LruLfu)
    kernel = reserve_kernel<LexFreqTsComparator>(c.slots != nullptr);
  // Reuse the unsorted IDs between the sort and the INDIRECT row scan.
  const bool rank = c.slots && n >= FullBuckets::kMinRequests;
  const FullBuckets queue{rank ? ids.data_ptr<int64_t>() : nullptr, group_count};
  // Sort has consumed full_inputs. Its next use is DeviceSelect, which
  // overwrites full_count. Both buffers are available for the custom queue.
  const FullBuckets storage_queue =
      custom ? FullBuckets{full_inputs, full_count} : queue;
  constexpr int warps = kBlock / 32;
  kernel<<<(n + warps - 1) / warps, kBlock, 0, stream>>>(
      storage, c, layout, n, keys, t, sorted.data_ptr<int64_t>(),
      order.data_ptr<int64_t>(), out, displaced, allow_eviction, queue,
      storage_queue);
  DEMB_CUDA_KERNEL_LAUNCH_CHECK();
  if (custom) {
    OrderedPlacementVictims params{
        map.table.storage_, map.table.num_buckets_, map.table.bucket_capacity_,
        map.offsets, storage.rows, full_inputs, full_count,
        sorted.data_ptr<int64_t>(), order.data_ptr<int64_t>(), t, n, now,
        out.slots, out.output_rows, out.status, displaced};
    const auto grid = std::min<int64_t>(
        std::min<int64_t>(n, storage_buckets),
        8 * at::cuda::getCurrentDeviceProperties()->multiProcessorCount);
    demb_launch_ordered_victims(custom, params, std::max<int64_t>(grid, 1),
                                FullBuckets::kThreads, stream);
  }
  if (rank) {
    auto replace = replacement_kernel(map.table.bucket_capacity_,
                                      c.map.table.bucket_capacity_);
    const auto grid = std::min<int64_t>(
        n / FullBuckets::kMinRequests,
        8 * at::cuda::getCurrentDeviceProperties()->multiProcessorCount);
    replace<<<grid, FullBuckets::kThreads, 0, stream>>>(
        queue, layout, storage, c, n, keys, t, sorted.data_ptr<int64_t>(),
        order.data_ptr<int64_t>(), out, displaced);
    DEMB_CUDA_KERNEL_LAUNCH_CHECK();
  }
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
      map.table, n, keys, t, use_totals ? out.saved_scores : scores, policy,
      now, out, displaced, full_count, full_inputs, victim_tids, failed_count,
      order.data_ptr<int64_t>(), prefix,
      out.rows ? bases.data_ptr<int64_t>() : nullptr, c);
  DEMB_CUDA_KERNEL_LAUNCH_CHECK();
}
} // namespace ordered
} // namespace dyn_emb::inclusive
