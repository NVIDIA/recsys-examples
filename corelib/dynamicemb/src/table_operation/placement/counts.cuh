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
  kUnplacedCount, // Full requests, plus NoCapacity when eviction is disabled.
  kRetryCount,
  kCounterCount,
  kCountWords
};

// One byte per work list. A block of at most 255 inputs can sum all five
// predicates in one integer reduction/scan without a carry between lists.
static_assert(kBlock <= 255 && kLists <= 8);
__device__ constexpr int worklist_bit_offset(WorkList list) {
  return 8 * static_cast<int>(list);
}
__device__ inline uint64_t pack_worklist_flags(bool hit, uint8_t status,
                                               Key previous_key) {
  const bool skipped = status == ProbeStatus::Skipped;
  const bool fresh = is_admitted(status);
  return (uint64_t(!hit && !skipped) << worklist_bit_offset(WorkList::Miss)) |
         (uint64_t(!hit && fresh) << worklist_bit_offset(WorkList::Initialize)) |
         (uint64_t(hit && fresh) << worklist_bit_offset(WorkList::Backfill)) |
         (uint64_t(!hit && skipped) << worklist_bit_offset(WorkList::Rejected)) |
         (uint64_t(Bucket::is_valid(previous_key))
          << worklist_bit_offset(WorkList::Victim));
}
} // namespace dyn_emb::placement
