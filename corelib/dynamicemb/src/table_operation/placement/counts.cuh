// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "types.cuh"

namespace dyn_emb::placement {
// The cache publisher and result compaction must use identical block boundaries.
constexpr int kBlock = 128;

enum class WorkList { Miss, Initialize, Backfill, Rejected, Victim, Count };
constexpr int kLists = static_cast<int>(WorkList::Count);
enum CountIndex {
  kRefusedCount = kLists,
  kFullCount,
  kRetryCount,
  kCounterCount,
  kCountWords
};

// One byte per work list. A block of at most 255 inputs can sum all five
// predicates in one integer reduction/scan without a carry between lists.
static_assert(kBlock <= 255 && kLists <= 8);
__device__ constexpr int field(WorkList list) {
  return 8 * static_cast<int>(list);
}
__device__ inline uint64_t placement_flags(bool hit, uint8_t status, Key old) {
  const bool skipped = status == ProbeStatus::Skipped;
  const bool fresh = is_admitted(status);
  return (uint64_t(!hit && !skipped) << field(WorkList::Miss)) |
         (uint64_t(!hit && fresh) << field(WorkList::Initialize)) |
         (uint64_t(hit && fresh) << field(WorkList::Backfill)) |
         (uint64_t(!hit && skipped) << field(WorkList::Rejected)) |
         (uint64_t(Bucket::is_valid(old)) << field(WorkList::Victim));
}
} // namespace dyn_emb::placement
