// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0
#ifdef DEMB_USE_PYBIND11
#include "table_operation/placement/bindings.h"
#include "reservation.cuh"
#include "publish.cuh"
#include "../cache_placement.h"
#include "deterministic.cuh"
#include <c10/cuda/CUDAGuard.h>
#include <cstdlib>

namespace dyn_emb::placement {
namespace {
struct CacheArgs {
  CacheView cache;
  int *sizes, *overflow_sizes;
};
CacheArgs make_cache_view(const CacheLayout &layout, const Tensor &sizes,
                          const Tensor &overflow_bucket_sizes, const c10::Device &dev) {
  const auto &[main, overflow, width, offsets, pins] = layout;
  auto num_tables = std::get<1>(main).numel() - 1;
  auto map = make_view(main, dev, num_tables);
  TORCH_CHECK(map.table.num_scores_ == 1, "cache must use timestamps");
  auto ov = make_table(overflow, width, 1, dev);
  TORCH_CHECK(ov.num_buckets_ == num_tables,
              "expected one overflow bucket per table");
  return {{map, ov,
           check_tensor_vector(offsets, dev, at::kLong, num_tables, "overflow offsets")
               .data_ptr<int64_t>(),
           check_tensor_vector(pins, dev, at::kInt,
                               table_capacity(map.table) + table_capacity(ov), "pins")
               .data_ptr<int>()},
          check_tensor_vector(sizes, dev, at::kInt, map.table.num_buckets_, "sizes")
              .data_ptr<int>(),
          check_tensor_vector(overflow_bucket_sizes, dev, at::kInt, num_tables,
                              "overflow sizes")
              .data_ptr<int>()};
}

auto place_cache_keys(const CacheLayout &layout, const Tensor &sizes,
                      const Tensor &overflow_bucket_sizes, const Tensor &keys,
                      const Tensor &tids, const Tensor &status, bool prefer_sorted,
                      const Tensor &refused, uint64_t *block_counts) {
  const auto *keys_ptr = checked_key_ptr(keys);
  auto dev = keys.device();
  c10::cuda::CUDAGuard guard(dev);
  const auto n = keys.numel();
  auto tids_ptr =
      check_tensor_vector(tids, dev, at::kLong, n, "table IDs").data_ptr<int64_t>();
  auto storage_status = check_tensor_vector(status, dev, at::kByte, n, "storage status")
                            .data_ptr<uint8_t>();
  auto [cache, bucket_sizes, overflow_sizes] =
      make_cache_view(layout, sizes, overflow_bucket_sizes, dev);
  auto hits = at::empty_like(status, at::kBool), slots = at::empty_like(tids),
       previous_keys = at::empty_like(keys);
  if (n) {
    const auto blocks = (n + kBlock - 1) / kBlock;
    auto stream = at::cuda::getCurrentCUDAStream().stream();
    auto hits_ptr = hits.data_ptr<bool>();
    auto slots_ptr = slots.data_ptr<int64_t>();
    auto previous_keys_ptr = reinterpret_cast<Key *>(previous_keys.data_ptr());
    auto refusal_count = refused.data_ptr<int64_t>();
    Tensor timestamp;
    ScoreType *batch_time = nullptr;
    bucket_sorted_evict::SortedBatch batch;
    if (std::getenv("DEMB_DETERMINISM_MODE") != nullptr) {
      timestamp = at::empty({1}, tids.options().dtype(at::kUInt64));
      batch_time = timestamp.data_ptr<ScoreType>();
      ordered::cache::reserve_slots(
          cache, bucket_sizes, tids, keys_ptr, storage_status,
          {hits_ptr, slots_ptr, previous_keys_ptr, refusal_count}, batch_time);
    } else if (bucket_sorted_lookup::use_sorted_lookup(cache.map.table, prefer_sorted,
                                                       n) &&
               bucket_sorted_evict::sort_batch_by_bucket(
                   cache.map.table, cache.map.offsets, keys_ptr, tids_ptr, n, true,
                   stream, batch)) {
      auto scores = at::empty_like(tids);
      const auto buckets = cache.map.table.num_buckets_;
      auto tickets = at::zeros({static_cast<int64_t>(buckets)}, tids.options());
      auto slot_requests = at::zeros({static_cast<int64_t>(buckets)}, sizes.options());
      auto victim_slots = at::empty({n}, sizes.options()),
           victim_scores = at::empty_like(tids);
      ranked_victims::SortedRankedEvictor evictor{
          batch.bucket_start.data_ptr<int>(), slot_requests.data_ptr<int>(),
          reinterpret_cast<unsigned long long *>(tickets.data_ptr()),
          victim_slots.data_ptr<int>(),
          reinterpret_cast<ScoreType *>(victim_scores.data_ptr())};
      constexpr int threads = bucket_sorted_lookup::kThreads;
      constexpr int warps = threads / 32;
      bucket_sorted_lookup::warp_lookup<Table, ScorePolicyType::GlobalTimer, true, true>
          <<<(batch.max_chunks + warps - 1) / warps, threads, 0, stream>>>(
              cache.map.table, cache.map.offsets, keys_ptr, tids_ptr, hits_ptr,
              slots_ptr, nullptr, scores.data_ptr<int64_t>(), cache.overflow,
              cache.overflow_offsets, batch.words(), batch.index_bits,
              batch.chunk_starts.data_ptr<int>(), batch.num_chunks.data_ptr<int>(),
              batch.bucket_start.data_ptr<int>(), batch.bucket_keys.data_ptr<int>(),
              cache.pins);
      count_cache_slot_requests<<<blocks, kBlock, 0, stream>>>(
          cache.map, keys_ptr, tids_ptr, n, hits_ptr, storage_status,
          slot_requests.data_ptr<int>());
      rank_cache_victims<<<batch.max_groups, ranked_victims::kThreads, 0, stream>>>(
          cache.map.table, cache.pins, bucket_sizes, batch.words(), batch.index_bits,
          batch.group_starts.data_ptr<int>(), batch.num_groups.data_ptr<int>(),
          slot_requests.data_ptr<int>(), evictor.slots, evictor.scores);
      reserve_pending_cache_slots<true><<<blocks, kBlock, 0, stream>>>(
          cache, bucket_sizes, keys_ptr, tids_ptr, n, storage_status, hits_ptr,
          slots_ptr, previous_keys_ptr, refusal_count, evictor);
    } else {
      lookup_pin_and_reserve_cache_slots<<<blocks, kBlock, 0, stream>>>(
          cache, keys_ptr, tids_ptr, n, storage_status, hits_ptr, slots_ptr,
          previous_keys_ptr);
      reserve_pending_cache_slots<false><<<blocks, kBlock, 0, stream>>>(
          cache, bucket_sizes, keys_ptr, tids_ptr, n, storage_status, hits_ptr,
          slots_ptr, previous_keys_ptr, refusal_count, {});
    }
    // All reservations and the batch refusal count are ready on this stream.
    // The table gate orders later lookups after the caller has filled the values.
    auto finish = block_counts ? finalize_cache_placement<true>
                               : finalize_cache_placement<false>;
    finish<<<blocks, kBlock, 0, stream>>>(
        cache, bucket_sizes, overflow_sizes, tids_ptr, n, hits_ptr, slots_ptr, keys_ptr,
        previous_keys_ptr, refusal_count, storage_status, block_counts, batch_time);
    DEMB_CUDA_KERNEL_LAUNCH_CHECK();
  }
  return std::make_tuple(hits, slots, previous_keys, refused);
}

auto cache_lookup_insert_evict(const CacheLayout &layout, const Tensor &sizes,
                               const Tensor &overflow_bucket_sizes, const Tensor &keys,
                               const Tensor &tids, const Tensor &status,
                               bool prefer_sorted) {
  return place_cache_keys(layout, sizes, overflow_bucket_sizes, keys, tids, status,
                          prefer_sorted, at::zeros({1}, tids.options()), nullptr);
}

CachePlacement cache_key_placement(const CacheLayout &layout, const Tensor &sizes,
                                   const Tensor &overflow_bucket_sizes,
                                   const Tensor &keys, const Tensor &tids,
                                   const Tensor &status, const Tensor &rows,
                                   bool prefer_sorted, const Tensor &work_counts) {
  const auto dev = keys.device();
  c10::cuda::CUDAGuard guard(dev);
  const int64_t n = keys.numel(), blocks = (n + kBlock - 1) / kBlock;
  check_tensor_vector(rows, dev, at::kLong, n, "storage rows");
  check_tensor_vector(work_counts, dev, at::kLong, -1, "placement counts");
  const bool retain = work_counts.numel() == kCountWords + 1;
  TORCH_CHECK(work_counts.numel() == kCountWords + retain,
              "invalid placement counts");
  auto longs = [&](int64_t count) {
    return at::empty({count}, tids.options());
  };
  auto packed_counts = longs(blocks);
  auto packed_ptr = reinterpret_cast<uint64_t *>(packed_counts.data_ptr<int64_t>());
  auto [hits, slots, previous_keys, refused] = place_cache_keys(
      layout, sizes, overflow_bucket_sizes, keys, tids, status, prefer_sorted,
      work_counts.narrow(0, kRefusedCount, 1), packed_ptr);
  auto stream = at::cuda::getCurrentCUDAStream();
  auto offsets = longs(kLists * blocks);
  scan_placement_counts<<<kLists, kScanThreads, 0, stream.stream()>>>(
      packed_ptr, blocks, offsets.data_ptr<int64_t>(),
      work_counts.data_ptr<int64_t>());
  DEMB_CUDA_KERNEL_LAUNCH_CHECK();

  // The pinned allocator tracks the asynchronous copy even on early exit.
  auto host_counts = at::empty_like(
      work_counts, work_counts.options().device(at::kCPU).pinned_memory(true));
  host_counts.copy_(work_counts, /*non_blocking=*/true);
  CachePlacement placement{keys,  tids,          status,  rows,        hits,
                           slots, previous_keys, offsets, host_counts, stream};
  placement.counts_ready.record(stream);
  return placement;
}
} // namespace

void bind_cache_key_placement(pybind11::module &m) {
  pybind11::class_<CachePlacement>(m, "CachePlacement")
      .def("synchronize", &CachePlacement::synchronize,
           "Wait for this batch's placement counts, not later stream work.");
  m.def("cache_key_placement", &cache_key_placement);
  m.def("cache_lookup_insert_evict",
        &cache_lookup_insert_evict,
        "Publish and pin placements, or release the batch's reservations on refusal. "
        "The caller must order later lookups after filling the reserved value rows.");
}
} // namespace dyn_emb::placement
#endif
