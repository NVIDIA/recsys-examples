// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0
#ifdef DEMB_USE_PYBIND11
#include "table_operation/placement/bindings.h"
#include "dispatch.cuh"
#include "../counter/insert.cuh"
#include "deterministic.cuh"
#include "eviction.cuh"
#include <c10/cuda/CUDAGuard.h>
#include <cstdlib>

namespace dyn_emb::placement {
namespace {
ScoreType *checked_score_ptr(const OptionalTensor &s, const Tensor &keys,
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
      check_tensor_vector(*s, keys.device(), s->scalar_type(), keys.numel(),
                          "scores")
          .data_ptr());
}

template <bool Cache128>
__global__ void reserve_single_score_victims(PlacementVictims p) {
  reserve_storage_victims<SingleScoreComparator, Cache128>(p);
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
__global__ void
publish_storage_and_counter(Table table, int64_t n, const int64_t *slots,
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

auto storage_key_placement(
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
  const auto *k = checked_key_ptr(keys);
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
  auto sizes = check_tensor_vector(bucket_sizes, dev, at::kInt,
                                   map.table.num_buckets_, "bucket sizes")
                   .data_ptr<int>();
  TORCH_CHECK(!increments ||
                  (frequency_admission && !uses_frequency(policy)),
              "separate increments require a counter and a non-LFU score");
  TORCH_CHECK(rows.has_value() == row_counts.has_value() &&
                  rows.has_value() == row_limits.has_value(),
              "provide rows, row counts and row limits together");
  auto *row_data = rows ? check_tensor_vector(*rows, dev, at::kLong,
                                              table_capacity(map.table), "rows")
                              .data_ptr<int64_t>()
                        : nullptr;
  StorageView storage{map, row_data};
  auto t = check_tensor_vector(tids, dev, at::kLong, n, "table IDs")
               .data_ptr<int64_t>();
  auto sc = checked_score_ptr(scores, keys, policy);
  auto f = increments ? check_tensor_vector(*increments, dev, at::kLong, n,
                                            "frequency")
                            .data_ptr<int64_t>()
                      : nullptr;
  auto mask = admission_mask ? check_tensor_vector(*admission_mask, dev,
                                                   at::kBool, n, "decisions")
                                   .data_ptr<bool>()
                             : nullptr;
  TORCH_CHECK(!frequency_admission || !mask, "ambiguous admission");
  auto row = at::empty_like(tids);
  auto counts = check_tensor_vector(work_counts, dev, at::kLong,
                                    kCountWords + retained.has_value(),
                                    "placement counts")
                    .data_ptr<int64_t>();
  // The retain path provides the queue storage; eviction overwrites each
  // consumed input offset with its victim key and writes a matching table ID.
  auto full_inputs = retained
                         ? check_tensor_vector(retained->first, dev, at::kLong,
                                               n, "victim key buffer")
                         : at::empty_like(tids);
  auto victim_tids = retained
                         ? check_tensor_vector(retained->second, dev, at::kLong,
                                               n, "victim table IDs")
                               .data_ptr<int64_t>()
                         : nullptr;
  auto status = at::empty_like(tids, at::kByte);
  auto slot_indices = at::empty_like(tids);
  auto saved_scores = at::empty_like(tids, at::kUInt64);
  InsertBatch insert{
      sizes,
      row_data,
      row_counts ? check_tensor_vector(*row_counts, dev, at::kLong, num_tables,
                                       "row counters")
                       .data_ptr<int64_t>()
                 : nullptr,
      row_limits ? check_tensor_vector(*row_limits, dev, at::kLong, num_tables,
                                       "row limits")
                       .data_ptr<int64_t>()
                 : nullptr,
      saved_scores.data_ptr<ScoreType>(),
      row.data_ptr<int64_t>(),
      slot_indices.data_ptr<int64_t>(),
      status.data_ptr<uint8_t>()};
  Queue diagnostics{retry_offsets
                        ? check_tensor_vector(*retry_offsets, dev, at::kLong, n,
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
    c.sizes = check_tensor_vector(sizes, dev, at::kInt,
                                  c.map.table.num_buckets_, "counter sizes")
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
      ordered::place_storage_keys(
          storage, tids, k, sc, policy, mask, c, f, num_tables, insert,
          full_inputs.data_ptr<int64_t>(), counts + kFullCount, victim_tids,
          retained ? counts + kCountWords : nullptr, allow_eviction,
          counts + kCounterCount, eviction_policy);
  } else if (n) {
    const auto strategy = select_probe_strategy(n, table, frequency_admission);
    const bool four_lanes = strategy == ProbeStrategy::CooperativeBoth;
    const int blocks = (n + kBlock - 1) / kBlock;
    auto stream = at::cuda::getCurrentCUDAStream().stream();
    auto victim_kernel = map.table.bucket_capacity_ == 128
                             ? reserve_single_score_victims<true>
                             : reserve_single_score_victims<false>;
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
        ranked = eviction_policy->make_victim_launch(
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
    decltype(&publish_storage_and_counter<ScorePolicyType::Const, false>)
        publish;
    DISPATCH_SCORE_POLICY(policy, P, [&] {
      const bool has_counter = frequency_admission.has_value();
      publish = has_counter ? publish_storage_and_counter<P, true>
                            : publish_storage_and_counter<P, false>;
      if (strategy == ProbeStrategy::SplitCounter) {
        // CUB overwrites this queue and its count after admission. Its
        // length stays on device, so size each launch for at most n misses.
        Queue misses{full_inputs.data_ptr<int64_t>(), counts + kFullCount};
        process_split_admission<P, ProbePhase::CollectMisses>
            <<<blocks, kBlock, 0, stream>>>(storage, c, n, k, t, sc, f, insert,
                                            diagnostics, misses);
        const auto grid = (n * kCounterLanes + kBlock - 1) / kBlock;
        lookup_wide_counters<<<grid, kBlock, 0, stream>>>(
            c, k, t, insert.output_rows, misses);
        process_split_admission<P, ProbePhase::ApplyAdmission>
            <<<blocks, kBlock, 0, stream>>>(storage, c, n, k, t, sc, f, insert,
                                            diagnostics, misses);
      } else {
        // Four lanes per key leave only 32 requests per block. Use warp
        // reservations there and when the table count exceeds shared scratch.
        const bool masked = mask != nullptr;
        auto kernel = four_lanes ? select_storage_probe_kernel<P, 4>(
                                       strategy, has_counter, masked)
                                 : select_storage_probe_kernel<P, 1>(
                                       strategy, has_counter, masked);
        if (!four_lanes && row_data && num_tables <= kBlock)
          kernel = select_storage_probe_kernel<P, 1, true>(strategy,
                                                           has_counter, masked);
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
      reserve_counter_slots<<<blocks, kBlock, 0, stream>>>(c, k, t, totals,
                                                           evictions);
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
} // namespace

void bind_storage_key_placement(pybind11::module &m) {
  using pybind11::arg;
  m.def("storage_key_placement", &storage_key_placement,
        "Use ordered storage placement when DEMB_DETERMINISM_MODE is set.",
        arg("keys"), arg("tids"), arg("table"), arg("rows"), arg("scores"),
        arg("policy"), arg("frequency_admission"), arg("increments"),
        arg("admission_mask"),
        arg("row_counts"), arg("row_limits"), arg("work_counts"),
        arg("retry_offsets") = std::nullopt, arg("retained") = std::nullopt,
        arg("allow_eviction") = true);
  m.def(
      "new_placement_counts",
      [](const Tensor &tids, bool retain) {
        return at::zeros({kCountWords + retain}, tids.options());
      },
      arg("tids"), arg("retain") = false);
}
} // namespace dyn_emb::placement
#endif
