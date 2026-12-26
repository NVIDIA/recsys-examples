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
  int64_t *init_indices, *init_tids;
  Key *init_keys;
  int64_t *non_admitted_positions, *ready_slots, *pending_slots;
};

__device__ int64_t worklist_offset(WorkList list, const int64_t *offsets,
                                   uint64_t local) {
  return offsets[int64_t(list) * gridDim.x + blockIdx.x] +
         ((local >> worklist_bit_offset(list)) & 255);
}

__global__ void compact_placement_worklists(const bool *hits, const uint8_t *status,
                                            const Key *previous_keys,
                                            const int64_t *slots, const int64_t *rows,
                                            const int64_t *tids, const Key *keys,
                                            int64_t n, const int64_t *offsets,
                                            PlacementOutputs out) {
  const auto i = int64_t(blockIdx.x) * kBlock + threadIdx.x;
  const bool valid = i < n;
  const bool hit = valid && hits[i];
  const auto state = valid ? status[i] : uint8_t(ProbeStatus::Skipped);
  const auto previous = valid ? previous_keys[i] : Bucket::EmptyKey;
  const auto flags = valid ? pack_worklist_flags(hit, state, previous) : 0;
  using Scan = cub::BlockScan<uint64_t, kBlock>;
  __shared__ typename Scan::TempStorage scratch;
  uint64_t local;
  Scan(scratch).ExclusiveSum(flags, local);
  if (!valid)
    return;
  const auto slot = slots[i];
  if (!hit && state != ProbeStatus::Skipped) {
    const auto j = worklist_offset(WorkList::Miss, offsets, local);
    out.miss_read_rows[j] = state == ProbeStatus::Hit ? rows[i] : -1;
    out.miss_slots[j] = slot;
    out.miss_tids[j] = tids[i];
  }
  if (!hit && is_admitted(state)) {
    const auto j = worklist_offset(WorkList::Initialize, offsets, local);
    if (out.init_keys) {
      auto *init_slots = out.init_indices;
      init_slots[j] = slot;
      out.init_tids[j] = tids[i];
      out.init_keys[j] = keys[i];
    } else {
      auto *init_positions = out.init_indices;
      init_positions[j] = i;
    }
  }
  if (Bucket::is_valid(previous)) {
    const auto j = worklist_offset(WorkList::Victim, offsets, local);
    out.victim_keys[j] = previous;
    out.victim_slots[j] = slot;
    out.victim_tids[j] = tids[i];
  }
  if (out.non_admitted_positions && !hit && state == ProbeStatus::Skipped)
    out.non_admitted_positions[worklist_offset(WorkList::Rejected, offsets, local)] = i;
  if (out.ready_slots) {
    const bool ready = hit || is_admitted(state);
    out.ready_slots[i] = ready ? slot : -1;
    out.pending_slots[i] = ready ? -1 : slot;
  }
}
} // namespace
} // namespace dyn_emb::placement
