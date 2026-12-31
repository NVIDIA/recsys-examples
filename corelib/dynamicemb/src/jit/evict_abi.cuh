/******************************************************************************
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
All rights reserved. # SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
******************************************************************************/

// ABI between the LruLfu evict cubin (evict_lrulfu.cu, compiled by nvcc) and the
// C++ launcher that loads/launches it (jit_link.cpp, compiled by the host
// compiler). It MUST be includable by both, so it uses only <cstdint> and plain
// POD -- no CUDA device headers, no dynamicemb type aliases. The struct layout
// is the launch contract: one struct passed by value as the single kernel arg
// (cuLaunchKernel kernelParams = { &params }), so there is no hand-packed
// per-argument void* list to get wrong.
//
// KeyType/IndexType/CounterType are all int64, ScoreType is uint64, InsertResult
// is a uint8 enum -- fixed for LruLfu (§11.2), so this ABI is monomorphic. The
// cubin exposes these entry points (one by-value parameter each, each name
// ends in _abi<DYN_EMB_EVICT_ABI>, below):
//   dyn_emb_evict_entry_ovf(EvictParams)     -- insert_and_evict, overflow tier
//   dyn_emb_evict_entry_noovf(EvictParams)   -- insert_and_evict, no overflow
//   dyn_emb_insert_entry(EvictParams)        -- plain insert (evicts a full
//       bucket via the ranked comparator but collects no evicted output;
//       the evicted_* and ovf_* fields are unused / may be null).
//   dyn_emb_insert_collect_entry(EvictParams) -- insert and retain victim keys
//   dyn_emb_placement_victims(PlacementVictims) -- reserve full-bucket victims
//   dyn_emb_ordered_victims(OrderedPlacementVictims) -- one owner per bucket
#pragma once

#include <cstdint>

// Bump the ABI version whenever a parameter layout changes. The
// cubin's entry points carry it in their names, so an image built against
// another layout does not export the names the launcher asks for, and the
// load raises (load_from_image, jit_link.cpp). Without it a stale fatbin
// paired with a newer extension would launch happily and read a struct it does
// not match: the fields it predates are ignored (a hash_bucket table's
// table_global_capacities, say) and keys are placed by the old rule.
//   1: the layout before table_global_capacities (entry points without suffix)
//   2: + table_global_capacities
#define DYN_EMB_EVICT_ABI 2
#define DYN_EMB_STR_(x) #x
#define DYN_EMB_STR(x) DYN_EMB_STR_(x)
// An entry point's identifier (device side) and its name string (host side).
// (The operands of ## are not macro-expanded, hence the extra level of CAT.)
#define DYN_EMB_CAT_(a, b) a##b
#define DYN_EMB_CAT(a, b) DYN_EMB_CAT_(a, b)
#define DYN_EMB_EVICT_SYM(base)                                                \
  DYN_EMB_CAT(DYN_EMB_CAT(base, _abi), DYN_EMB_EVICT_ABI)
#define DYN_EMB_EVICT_NAME(base) base "_abi" DYN_EMB_STR(DYN_EMB_EVICT_ABI)

namespace dyn_emb {

// Each start points at the first request without a vacancy in one storage
// bucket. The owner assigns victims in input order before row allocation.
struct OrderedPlacementVictims {
  uint8_t *storage;
  uint64_t num_buckets;
  int64_t width;
  const int64_t *offsets;
  const int64_t *rows;
  const int64_t *starts, *count;
  const int64_t *buckets, *order, *tids;
  int64_t n;
  const uint64_t *now;
  int64_t *slots, *output_rows;
  uint8_t *status;
  uint64_t *displaced;
};

// Per-warp replacement of already-probed full buckets. The queue length
// stays on the device. The caller publishes keys only after this pass.
struct PlacementVictims {
  uint8_t *storage;
  uint64_t num_buckets;
  int64_t bucket_capacity;
  int64_t num_scores;
  const int64_t *offsets;
  const int64_t *rows;
  int64_t *inputs;
  const int64_t *full_count;
  const int64_t *tids;
  int64_t *victim_tids;
  int64_t *failed_count;
  int64_t *slots;
  int64_t *output_rows;
};

struct EvictParams {
  // --- main table (reconstruct LinearBucketTable device-side) ---
  uint8_t *table_storage;
  uint64_t num_buckets;
  int64_t bucket_capacity;
  int64_t num_scores; // == 2 for LruLfu

  // --- per-op inputs/outputs (mirror table_insert_and_evict_kernel args) ---
  const int64_t *table_bucket_offsets;
  int *bucket_sizes;
  int64_t batch;
  const int64_t *input_keys;
  const int64_t *table_ids;
  uint8_t *insert_results; // InsertResult*
  int64_t *indices;        // IndexType*
  uint64_t *score_input;   // ScoreType* (frequency deltas)
  int64_t *score_output;   // nullable
  int64_t **table_key_slots;
  int64_t *evicted_counter; // CounterType*
  int64_t *evicted_keys;
  int64_t *evicted_scores;
  int64_t *evicted_indices; // IndexType*
  int64_t *evicted_table_ids;
  int32_t *counter;

  // --- overflow tier (fields ignored / may be null for the _noovf entry) ---
  uint8_t *ovf_storage;
  uint64_t ovf_num_buckets;
  int64_t ovf_bucket_capacity;
  int *ovf_bucket_sizes;
  int32_t *ovf_counter;
  const int64_t *ovf_output_offsets;

  // --- appended (keep last: the struct layout is the cubin launch contract) ---
  // Per logical table global capacity for LinearBucketTable::home_bucket;
  // nullptr == every table hashes within its own capacity.
  const int64_t *table_global_capacities;
};

} // namespace dyn_emb
