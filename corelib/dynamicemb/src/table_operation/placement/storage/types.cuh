// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "../views.cuh"

namespace dyn_emb::placement {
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
} // namespace dyn_emb::placement
