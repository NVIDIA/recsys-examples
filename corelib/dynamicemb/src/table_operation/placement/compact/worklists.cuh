// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "../counts.cuh"
#include <cub/block/block_scan.cuh>

namespace dyn_emb::placement {
namespace {
struct PlacementOutputs {
  int64_t *miss_read_rows, *miss_slots, *miss_tids;
  Key *victim_keys;
  int64_t *victim_slots, *victim_tids;
  int64_t *init_slots, *init_tids;
  Key *init_keys;
  int64_t *non_admitted_positions, *ready_slots, *pending_slots;
};

__device__ int64_t worklist_offset(WorkList list, const int64_t *offsets,
                                   uint64_t local) {
  return offsets[int64_t(list) * gridDim.x + blockIdx.x] +
         ((local >> worklist_bit_offset(list)) & 255);
}

__global__ void compact_placement_worklists(const uint8_t *actions,
                                            const Key *previous_keys,
                                            const int64_t *slots, const int64_t *rows,
                                            const int64_t *tids, const Key *keys,
                                            int64_t n, const int64_t *offsets,
                                            PlacementOutputs out) {
  const auto i = int64_t(blockIdx.x) * kBlock + threadIdx.x;
  const bool valid = i < n;
  const auto action = valid ? static_cast<CacheAction>(actions[i]) : CacheAction::Reject;
  const auto previous = valid ? previous_keys[i] : Bucket::EmptyKey;
  const auto flags = valid ? pack_worklist_flags(action, previous) : 0;
  using Scan = cub::BlockScan<uint64_t, kBlock>;
  __shared__ typename Scan::TempStorage scratch;
  uint64_t local;
  Scan(scratch).ExclusiveSum(flags, local);
  if (!valid)
    return;
  const auto slot = slots[i];
  if (needs_cache_slot(action)) {
    const auto j = worklist_offset(WorkList::Miss, offsets, local);
    out.miss_read_rows[j] = action == CacheAction::Read ? rows[i] : -1;
    out.miss_slots[j] = slot;
    out.miss_tids[j] = tids[i];
  }
  if (action == CacheAction::Initialize) {
    const auto j = worklist_offset(WorkList::Initialize, offsets, local);
    out.init_slots[j] = slot;
    out.init_tids[j] = tids[i];
    out.init_keys[j] = keys[i];
  }
  if (Bucket::is_valid(previous)) {
    const auto j = worklist_offset(WorkList::Victim, offsets, local);
    out.victim_keys[j] = previous;
    out.victim_slots[j] = slot;
    out.victim_tids[j] = tids[i];
  }
  if (out.non_admitted_positions && action == CacheAction::Reject)
    out.non_admitted_positions[worklist_offset(WorkList::Rejected, offsets, local)] = i;
  if (out.ready_slots) {
    const bool ready = action != CacheAction::Read && action != CacheAction::Reject;
    out.ready_slots[i] = ready ? slot : -1;
    out.pending_slots[i] = ready ? -1 : slot;
  }
}
} // namespace
} // namespace dyn_emb::placement
