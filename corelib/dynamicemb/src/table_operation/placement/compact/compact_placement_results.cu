// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0
#ifdef DEMB_USE_PYBIND11
#include "table_operation/placement/bindings.h"
#include "worklists.cuh"
#include "../cache_placement.h"
#include "../views.cuh"
#include <c10/cuda/CUDAGuard.h>

namespace dyn_emb::placement {
namespace {
auto compact_placement_results(const CachePlacement &placement, bool can_reject,
                               bool early_gather) {
  TORCH_CHECK(placement.synchronized,
              "Call placement.synchronize() before compact_placement_results");
  const auto &keys = placement.keys;
  const auto &tids = placement.tids;
  c10::cuda::CUDAGuard guard(keys.device());
  auto stream = at::cuda::getCurrentCUDAStream();
  TORCH_CHECK(stream == placement.stream,
              "compact_placement_results must run on the "
              "cache_key_placement stream");
  const int64_t n = placement.actions.numel(), blocks = (n + kBlock - 1) / kBlock;
  TORCH_CHECK(keys.numel() == n, "placement keys changed size before compaction");
  check_tensor_vector(tids, keys.device(), at::kLong, n, "table IDs");
  check_tensor_vector(placement.rows, keys.device(), at::kLong, n, "storage rows");
  check_tensor_vector(placement.slots, keys.device(), at::kLong, n, "cache slots");
  auto longs = [&](int64_t count) {
    return at::empty({count}, tids.options());
  };
  const auto &host = placement.host_counts;
  const auto *counts = host.data_ptr<int64_t>();
  const bool retain = host.numel() == kCountWords + 1;
  // On refusal, finalize_cache_placement has released the reservations.
  // Do not read values from these slots.
  auto length = [&](WorkList list) {
    return counts[kRefusedCount] ? int64_t(0) : counts[int(list)];
  };
  const auto num_inserts = length(WorkList::Miss),
             num_victims = length(WorkList::Victim);
  const auto num_fresh = length(WorkList::Initialize);
  auto miss_read_rows = longs(num_inserts), miss_slots = longs(num_inserts),
       miss_tids = longs(num_inserts);
  auto victim_keys = at::empty({num_victims}, keys.options());
  auto victim_slots = longs(num_victims), victim_tids = longs(num_victims);
  auto init_slots = longs(num_fresh), init_tids = longs(num_fresh);
  auto init_keys = at::empty({num_fresh}, keys.options());
  auto non_admitted_positions = longs(can_reject ? length(WorkList::Rejected) : 0);
  auto ready_slots = longs(early_gather && num_inserts ? n : 0),
       pending_slots = at::empty_like(ready_slots);
  if (num_inserts || non_admitted_positions.numel() || num_victims) {
    PlacementOutputs outputs{
        miss_read_rows.data_ptr<int64_t>(),
        miss_slots.data_ptr<int64_t>(),
        miss_tids.data_ptr<int64_t>(),
        reinterpret_cast<Key *>(victim_keys.data_ptr()),
        victim_slots.data_ptr<int64_t>(),
        victim_tids.data_ptr<int64_t>(),
        init_slots.data_ptr<int64_t>(),
        init_tids.data_ptr<int64_t>(),
        reinterpret_cast<Key *>(init_keys.data_ptr()),
        can_reject ? non_admitted_positions.data_ptr<int64_t>() : nullptr,
        ready_slots.numel() ? ready_slots.data_ptr<int64_t>() : nullptr,
        pending_slots.data_ptr<int64_t>()};
    compact_placement_worklists<<<blocks, kBlock, 0, stream.stream()>>>(
        placement.actions.data_ptr<uint8_t>(),
        checked_key_ptr(placement.previous_keys), placement.slots.data_ptr<int64_t>(),
        placement.rows.data_ptr<int64_t>(), tids.data_ptr<int64_t>(),
        checked_key_ptr(keys), n, placement.offsets.data_ptr<int64_t>(), outputs);
    DEMB_CUDA_KERNEL_LAUNCH_CHECK();
  }
  return std::make_tuple(
      placement.slots, std::make_tuple(miss_read_rows, miss_slots, miss_tids),
      std::make_tuple(victim_keys, victim_slots, victim_tids),
      std::make_tuple(init_slots, init_keys, init_tids), non_admitted_positions,
      std::make_tuple(ready_slots, pending_slots), counts[int(WorkList::Backfill)] != 0,
      counts[kRefusedCount], counts[kUnplacedCount],
      retain ? counts[kCountWords] : int64_t(0));
}

} // namespace

void bind_compact_placement_results(pybind11::module &m) {
  m.def("compact_placement_results", &compact_placement_results);
}
} // namespace dyn_emb::placement
#endif
