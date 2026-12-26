// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "../counts.cuh"
#include <cub/block/block_scan.cuh>

namespace dyn_emb::placement {
namespace {
struct PlacementOutputs {
  int64_t *read_rows, *miss_slots, *miss_tids;
  Key *victims;
  int64_t *victim_slots, *victim_tids;
  int64_t *init_entries, *init_tids;
  Key *init_keys;
  int64_t *rejected, *ready, *pending;
};

__device__ int64_t work_index(WorkList list, const int64_t *offsets,
                              uint64_t local) {
  return offsets[int64_t(list) * gridDim.x + blockIdx.x] +
         ((local >> field(list)) & 255);
}

__global__ void prepare_placement_rows(const bool *hits, const uint8_t *status,
                                       const Key *old, const int64_t *slots,
                                       const int64_t *rows, const int64_t *tids,
                                       const Key *keys, int64_t n,
                                       const int64_t *offsets,
                                       PlacementOutputs out) {
  const auto i = int64_t(blockIdx.x) * kBlock + threadIdx.x;
  const bool valid = i < n;
  const bool hit = valid && hits[i];
  const auto state = valid ? status[i] : uint8_t(ProbeStatus::Skipped);
  const auto previous = valid ? old[i] : Bucket::EmptyKey;
  const auto flags = valid ? placement_flags(hit, state, previous) : 0;
  using Scan = cub::BlockScan<uint64_t, kBlock>;
  __shared__ typename Scan::TempStorage scratch;
  uint64_t local;
  Scan(scratch).ExclusiveSum(flags, local);
  if (!valid)
    return;
  const auto slot = slots[i];
  if (!hit && state != ProbeStatus::Skipped) {
    const auto j = work_index(WorkList::Miss, offsets, local);
    out.read_rows[j] = state == ProbeStatus::Hit ? rows[i] : -1;
    out.miss_slots[j] = slot;
    out.miss_tids[j] = tids[i];
  }
  if (!hit && is_admitted(state)) {
    const auto j = work_index(WorkList::Initialize, offsets, local);
    if (out.init_keys) {
      out.init_entries[j] = slot;
      out.init_tids[j] = tids[i];
      out.init_keys[j] = keys[i];
    } else {
      out.init_entries[j] = i;
    }
  }
  if (Bucket::is_valid(previous)) {
    const auto j = work_index(WorkList::Victim, offsets, local);
    out.victims[j] = previous;
    out.victim_slots[j] = slot;
    out.victim_tids[j] = tids[i];
  }
  if (out.rejected && !hit && state == ProbeStatus::Skipped)
    out.rejected[work_index(WorkList::Rejected, offsets, local)] = i;
  if (out.ready) {
    const bool ready = hit || is_admitted(state);
    out.ready[i] = ready ? slot : -1;
    out.pending[i] = ready ? -1 : slot;
  }
}
} // namespace
} // namespace dyn_emb::placement
