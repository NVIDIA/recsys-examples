// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "probe.cuh"
#include "jit/jit_link.h"
#include <functional>
#include <pybind11/functional.h>

namespace dyn_emb::placement {
namespace {
// Host metadata only. Query load factors lazily to avoid reducing bucket
// sizes or copying counts for tables that cannot affect dispatch.
using PlacementTable = std::tuple<TableLayout, Tensor, std::function<double()>,
                                  const EvictionPolicy *>;
using PlacementCounter = std::pair<PlacementTable, int64_t>;

enum class ProbeStrategy {
  Scalar, CooperativeCounter, CooperativeBoth, SplitCounter
};

ProbeStrategy select_probe_strategy(
    int64_t n, const PlacementTable &storage,
    const std::optional<PlacementCounter> &counter) {
  const auto &[layout, sizes, get_storage_load_factor, eviction_policy] = storage;
  if (std::get<2>(layout) != 128)
    return ProbeStrategy::Scalar;

  // H100: short batches with frequency admission benefit from the larger
  // grid when either table is busy. Otherwise widen storage near saturation.
  const bool small = counter && n <= 32768;
  if (get_storage_load_factor() >= (small ? 0.90 : 0.9999))
    return ProbeStrategy::CooperativeBoth;
  if (!counter)
    return ProbeStrategy::Scalar;

  const auto &[counter_layout, counter_sizes, get_counter_load_factor, counter_policy] =
      counter->first;
  if (small)
    return get_counter_load_factor() >= 0.80 ? ProbeStrategy::CooperativeBoth
                                             : ProbeStrategy::Scalar;
  // Wide buckets develop long miss chains before saturation.
  const double cutoff = std::get<2>(counter_layout) >= 512 ? 0.875 : 0.95;
  if (get_counter_load_factor() < cutoff)
    return ProbeStrategy::Scalar;
  return std::get<2>(counter_layout) == kWideCounter
             ? ProbeStrategy::SplitCounter
             : ProbeStrategy::CooperativeCounter;
}

template <ScorePolicyType Policy, int Lanes, bool BlockRows = false>
auto select_storage_probe_kernel(ProbeStrategy strategy,
                                 bool frequency_admission, bool masked) {
  if constexpr (Lanes == 1) {
    if (strategy == ProbeStrategy::CooperativeCounter)
      return probe_admit_and_reserve_storage<Policy, 1, Admission::Frequency,
                                             BlockRows, true>;
  }
  if (frequency_admission)
    return probe_admit_and_reserve_storage<Policy, Lanes, Admission::Frequency,
                                           BlockRows>;
  if (masked)
    return probe_admit_and_reserve_storage<Policy, Lanes, Admission::Mask,
                                           BlockRows>;
  return probe_admit_and_reserve_storage<Policy, Lanes, Admission::Always,
                                         BlockRows>;
}
} // namespace
} // namespace dyn_emb::placement
