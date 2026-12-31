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

// Publication owns the classification used for both counting and compaction.
enum class CacheAction : uint8_t { Hit, Readmitted, Read, Initialize, Reject };

__device__ inline CacheAction classify_cache_key(bool hit, uint8_t status) {
  if (hit)
    return is_admitted(status) ? CacheAction::Readmitted : CacheAction::Hit;
  if (status == ProbeStatus::Skipped)
    return CacheAction::Reject;
  return status == ProbeStatus::Hit ? CacheAction::Read : CacheAction::Initialize;
}

__device__ inline bool needs_cache_slot(CacheAction action) {
  return action == CacheAction::Read || action == CacheAction::Initialize;
}

// One byte per work list. A block of at most 255 inputs can sum all five
// predicates in one integer reduction/scan without a carry between lists.
static_assert(kBlock <= 255 && kLists <= 8);
__device__ constexpr int worklist_bit_offset(WorkList list) {
  return 8 * static_cast<int>(list);
}
__device__ inline uint64_t pack_worklist_flags(CacheAction action, Key previous_key) {
  return (uint64_t(needs_cache_slot(action)) << worklist_bit_offset(WorkList::Miss)) |
         (uint64_t(action == CacheAction::Initialize) << worklist_bit_offset(WorkList::Initialize)) |
         (uint64_t(action == CacheAction::Readmitted) << worklist_bit_offset(WorkList::Backfill)) |
         (uint64_t(action == CacheAction::Reject) << worklist_bit_offset(WorkList::Rejected)) |
         (uint64_t(Bucket::is_valid(previous_key)) << worklist_bit_offset(WorkList::Victim));
}
} // namespace dyn_emb::placement
