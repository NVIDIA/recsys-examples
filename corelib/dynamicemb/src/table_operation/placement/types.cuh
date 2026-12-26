// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "table_operation/types.cuh"

namespace dyn_emb::placement {
using table::Bucket;
using table::Key;
using table::Table;

// All statuses from Empty onwards represent an admitted storage miss.
enum ProbeStatus : uint8_t { Skipped, Hit, Empty, Reclaimed, Full, NoCapacity };

__host__ __device__ inline bool is_admitted(uint8_t status) {
  return status >= ProbeStatus::Empty;
}

struct SingleScoreComparator {
  // Preserve single-score eviction semantics for a real UINT64_MAX score.
  using Rank = uint64_t;
  __device__ static Rank worst() { return UINT64_MAX; }
  __device__ static bool less(Rank a, Rank b) { return a < b; }
  __device__ Rank rank(const uint64_t *scores, uint64_t) const {
    return scores[0];
  }
};
} // namespace dyn_emb::placement
