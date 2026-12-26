// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0
#ifdef DEMB_USE_PYBIND11
#include "table_operation/placement/bindings.h"
#include "index_calculation.h"
#include "worklists.cuh"
#include "../cache_placement.h"
#include "../views.cuh"
#include <c10/cuda/CUDAGuard.h>
#include <thrust/iterator/transform_iterator.h>

namespace dyn_emb::placement {
namespace {
auto compact_placement_results(const CachePlacement &placement, bool can_reject,
                               bool init_in_place, bool prefill_sequence) {
  TORCH_CHECK(placement.synchronized,
              "Call placement.synchronize() before compact_placement_results");
  const auto &keys = placement.keys;
  const auto &tids = placement.tids;
  c10::cuda::CUDAGuard guard(keys.device());
  auto stream = at::cuda::getCurrentCUDAStream();
  TORCH_CHECK(stream == placement.stream,
              "compact_placement_results must run on the "
              "cache_key_placement stream");
  const int64_t n = keys.numel(), blocks = (n + kBlock - 1) / kBlock;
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
  auto init_indices = longs(num_fresh),
       init_tids = longs(init_in_place ? 0 : num_fresh);
  auto init_keys = at::empty({init_in_place ? 0 : num_fresh}, keys.options());
  auto non_admitted_positions = longs(can_reject ? length(WorkList::Rejected) : 0);
  auto ready_slots = longs(prefill_sequence && num_inserts ? n : 0),
       pending_slots = at::empty_like(ready_slots);
  if (num_inserts || non_admitted_positions.numel() || num_victims) {
    PlacementOutputs outputs{
        miss_read_rows.data_ptr<int64_t>(),
        miss_slots.data_ptr<int64_t>(),
        miss_tids.data_ptr<int64_t>(),
        reinterpret_cast<Key *>(victim_keys.data_ptr()),
        victim_slots.data_ptr<int64_t>(),
        victim_tids.data_ptr<int64_t>(),
        init_indices.data_ptr<int64_t>(),
        init_tids.data_ptr<int64_t>(),
        init_in_place ? nullptr : reinterpret_cast<Key *>(init_keys.data_ptr()),
        can_reject ? non_admitted_positions.data_ptr<int64_t>() : nullptr,
        ready_slots.numel() ? ready_slots.data_ptr<int64_t>() : nullptr,
        pending_slots.data_ptr<int64_t>()};
    compact_placement_worklists<<<blocks, kBlock, 0, stream.stream()>>>(
        placement.hits.data_ptr<bool>(), placement.status.data_ptr<uint8_t>(),
        checked_key_ptr(placement.previous_keys), placement.slots.data_ptr<int64_t>(),
        placement.rows.data_ptr<int64_t>(), tids.data_ptr<int64_t>(),
        checked_key_ptr(keys), n, placement.offsets.data_ptr<int64_t>(), outputs);
    DEMB_CUDA_KERNEL_LAUNCH_CHECK();
  }
  return std::make_tuple(
      placement.slots, std::make_tuple(miss_read_rows, miss_slots, miss_tids),
      std::make_tuple(victim_keys, victim_slots, victim_tids),
      std::make_tuple(init_indices, init_keys, init_tids), non_admitted_positions,
      std::make_tuple(ready_slots, pending_slots), counts[int(WorkList::Backfill)] != 0,
      counts[kRefusedCount], counts[kUnplacedCount],
      retain ? counts[kCountWords] : int64_t(0));
}

// Standalone compaction and gather are also exposed for direct callers.
struct NeedsWork {
  WorkList list;
  const bool *hits;
  const uint8_t *status;
  const Key *previous_keys;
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
      return (previous_keys[i] & Bucket::ReserveKeyMask) != Bucket::ReserveKeyMask;
    default:
      return false;
    }
  }
};

// Preserve input order for initialization and gather all exact lengths,
// including the failure count, with one device-to-host transfer for the Python
// value path.
auto compact_placement(const Tensor &hits, const Tensor &status,
                       const Tensor &previous_keys, const Tensor &refused,
                       bool can_reject, const OptionalTensor &work_counts) {
  const Key *previous_keys_ptr = checked_key_ptr(previous_keys);
  auto device = previous_keys.device();
  c10::cuda::CUDAGuard guard(device);
  const auto n = previous_keys.numel();
  auto cache_hits =
      check_tensor_vector(hits, device, at::kBool, n, "cache hits").data_ptr<bool>();
  auto storage_status =
      check_tensor_vector(status, device, at::kByte, n, "storage status")
          .data_ptr<uint8_t>();
  constexpr int lists = kLists;
  auto options = previous_keys.options().dtype(at::kLong);
  bool retaining = work_counts && work_counts->numel() == kCountWords + 1;
  auto counts =
      work_counts
          ? check_tensor_vector(*work_counts, device, at::kLong,
                                kCountWords + retaining, "placement counts")
          : at::zeros({kCountWords}, options);
  counts.narrow(0, lists, 1)
      .copy_(check_tensor_vector(refused, device, at::kLong, 1, "refused"));
  std::vector<Tensor> output;
  auto stream = at::cuda::getCurrentCUDAStream().stream();
  for (int i = 0; i < lists; ++i) {
    WorkList list = static_cast<WorkList>(i);
    bool enabled = can_reject || list != WorkList::Rejected;
    auto offsets = at::empty({enabled ? n : 0}, options);
    if (enabled && n) {
      auto flags = thrust::make_transform_iterator(
          thrust::counting_iterator<int64_t>(0),
          NeedsWork{list, cache_hits, storage_status, previous_keys_ptr});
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
  return std::make_tuple(output, lengths[kRefusedCount], lengths[kUnplacedCount],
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
  auto src = check_tensor_vector(positions, dev, at::kLong, count, "positions")
                 .data_ptr<int64_t>();
  auto indices = check_tensor_vector(slots, dev, at::kLong, n, "cache slots")
                     .data_ptr<int64_t>();
  auto ids = check_tensor_vector(tids, dev, at::kLong, n, "table IDs")
                 .data_ptr<int64_t>();
  auto storage_rows =
      check_tensor_vector(rows, dev, at::kLong, n, "storage rows")
          .data_ptr<int64_t>();
  auto states = check_tensor_vector(status, dev, at::kByte, n, "storage status")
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

void bind_compact_placement_results(pybind11::module &m) {
  m.def("compact_placement_results", &compact_placement_results);
  m.def("compact_placement", &compact_placement);
  m.def("compact_placement",
        [](const Tensor &hits, const Tensor &status, const Tensor &previous_keys,
           const Tensor &refused, bool can_reject) {
          auto [work, num_refused, num_eviction_requests, num_failed_evictions] =
              compact_placement(hits, status, previous_keys, refused, can_reject,
                                std::nullopt);
          return std::make_tuple(work, num_refused);
        });
  m.def("gather_cache_miss_rows", &gather_cache_miss_rows);
}
} // namespace dyn_emb::placement
#endif
