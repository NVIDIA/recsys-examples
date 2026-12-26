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

CachePlacement cache_key_placement(
    const CacheLayout &layout, const Tensor &sizes, const Tensor &ov_sizes,
    const Tensor &keys, const Tensor &tids, const Tensor &status,
    const Tensor &rows, bool prefer_sorted, const Tensor &work_counts) {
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
