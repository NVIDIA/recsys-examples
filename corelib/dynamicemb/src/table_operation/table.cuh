/******************************************************************************
# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES.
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

#pragma once

#include "../check.h"
#include "torch_utils.h"
#include "types.cuh"

#include <iostream>
#include <tuple>
#include <type_traits>
#include <vector>

#include <cuda/std/tuple>

#ifdef DEMB_USE_PYBIND11
#include <torch/extension.h>
#endif
#include <torch/torch.h>

#ifdef DEMB_USE_PYBIND11
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#endif

#define DISPATCH_KEY_TYPE(DATA_TYPE, HINT, ...)                                \
  switch (DATA_TYPE) {                                                         \
    CASE_TYPE_USING_HINT(DataType::Int64, int64_t, HINT, __VA_ARGS__)          \
    CASE_TYPE_USING_HINT(DataType::UInt64, uint64_t, HINT, __VA_ARGS__)        \
  default:                                                                     \
    throw std::runtime_error("Not supported key type.");                       \
  }

#define DISPATCH_SCORE_TYPE(DATA_TYPE, HINT, ...)                              \
  switch (DATA_TYPE) {                                                         \
    CASE_TYPE_USING_HINT(DataType::UInt64, uint64_t, HINT, __VA_ARGS__)        \
    CASE_TYPE_USING_HINT(DataType::UInt32, uint32_t, HINT, __VA_ARGS__)        \
  default:                                                                     \
    throw std::runtime_error("Not supported score type.");                     \
  }

#define DISPATCH_SCORE_POLICY(SCORE_POLICY, HINT, ...)                         \
  switch (SCORE_POLICY) {                                                      \
    CASE_ENUM_USING_HINT(ScorePolicyType::Const, HINT, __VA_ARGS__)            \
    CASE_ENUM_USING_HINT(ScorePolicyType::Assign, HINT, __VA_ARGS__)           \
    CASE_ENUM_USING_HINT(ScorePolicyType::Accumulate, HINT, __VA_ARGS__)       \
    CASE_ENUM_USING_HINT(ScorePolicyType::GlobalTimer, HINT, __VA_ARGS__)      \
    CASE_ENUM_USING_HINT(ScorePolicyType::LruLfu, HINT, __VA_ARGS__)           \
    CASE_ENUM_USING_HINT(ScorePolicyType::Flag, HINT, __VA_ARGS__)             \
  default:                                                                     \
    throw std::runtime_error("Not supported score policy.");                   \
  }

namespace dyn_emb {
class EvictionPolicy;

// Validates the optional per-logical-table global capacities (int64 CUDA
// tensor, one entry per table, 0 == "own capacity") and returns its device
// pointer, or nullptr when absent. See LinearBucketTable::home_bucket.
inline int64_t const *
global_capacities_ptr(const std::optional<at::Tensor> &table_global_capacities,
                      const at::Tensor &table_bucket_offsets) {
  if (!table_global_capacities.has_value() ||
      !table_global_capacities.value().defined()) {
    return nullptr;
  }
  const at::Tensor &t = table_global_capacities.value();
  TORCH_CHECK(t.scalar_type() == at::kLong,
              "table_global_capacities must be int64");
  TORCH_CHECK(t.is_cuda(), "table_global_capacities must be a CUDA tensor");
  TORCH_CHECK(t.is_contiguous(), "table_global_capacities must be contiguous");
  TORCH_CHECK(t.numel() == table_bucket_offsets.numel() - 1,
              "table_global_capacities must have one entry per table (",
              table_bucket_offsets.numel() - 1, "), got ", t.numel());
  return t.data_ptr<int64_t>();
}

std::tuple<at::Tensor, at::Tensor, at::Tensor>
table_lookup(at::Tensor table_storage, at::Tensor table_bucket_offsets,
             int64_t bucket_capacity, at::Tensor keys, at::Tensor table_ids,
             std::optional<at::Tensor> score_input, ScorePolicyType policy_type,
             std::optional<at::Tensor> ovf_storage = std::nullopt,
             int64_t ovf_bucket_capacity = 0,
             std::optional<at::Tensor> ovf_output_offsets = std::nullopt,
             int64_t num_scores = 1,
             std::optional<at::Tensor> table_global_capacities = std::nullopt,
             // Look the batch up sorted by bucket (a table that is nearly full;
             // see bucket_sorted_lookup.cuh).
             bool sorted_lookup = false,
             std::optional<at::Tensor> pin_counter = std::nullopt,
             bool four_lane_lookup = false, bool exclusive_unique = false);

at::Tensor table_insert(at::Tensor table_storage,
                        at::Tensor table_bucket_offsets,
                        int64_t bucket_capacity, at::Tensor bucket_sizes,
                        at::Tensor keys, at::Tensor table_ids,
                        std::optional<at::Tensor> score_input,
                        ScorePolicyType policy_type, std::optional<at::Tensor> counter,
                        std::optional<at::Tensor> insert_results = std::nullopt,
                        std::optional<at::Tensor> score_output = std::nullopt,
                        int64_t num_scores = 1, const EvictionPolicy *eviction_policy = nullptr,
    std::optional<at::Tensor> table_global_capacities = std::nullopt);

// Plain insert that also retains each evicted victim's (key, table_id). Returns
// (indices, num_evicted[int64 scalar], evicted_keys, evicted_table_ids); the
// evicted_* tensors are sized at the batch upper bound -- slice to num_evicted.
std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor>
table_insert_collect_evicted(
    at::Tensor table_storage, at::Tensor table_bucket_offsets,
    int64_t bucket_capacity, at::Tensor bucket_sizes, at::Tensor keys,
    at::Tensor table_ids, std::optional<at::Tensor> score_input,
    ScorePolicyType policy_type, std::optional<at::Tensor> counter,
    std::optional<at::Tensor> insert_results = std::nullopt,
    std::optional<at::Tensor> score_output = std::nullopt,
    int64_t num_scores = 1, const EvictionPolicy *eviction_policy = nullptr,
    std::optional<at::Tensor> table_global_capacities = std::nullopt);

std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor,
           at::Tensor>
table_insert_and_evict(
    at::Tensor table_storage, at::Tensor table_bucket_offsets,
    int64_t bucket_capacity, at::Tensor bucket_sizes, at::Tensor keys,
    at::Tensor table_ids, std::optional<at::Tensor> score_input,
    ScorePolicyType policy_type, std::optional<at::Tensor> counter,
    std::optional<at::Tensor> insert_results = std::nullopt,
    std::optional<at::Tensor> score_output = std::nullopt,
    std::optional<at::Tensor> ovf_storage = std::nullopt,
    int64_t ovf_bucket_capacity = 0,
    std::optional<at::Tensor> ovf_bucket_sizes = std::nullopt,
    std::optional<at::Tensor> ovf_counter = std::nullopt,
    std::optional<at::Tensor> ovf_output_offsets = std::nullopt,
    int64_t num_scores = 1, const EvictionPolicy *eviction_policy = nullptr,
    std::optional<at::Tensor> refused = std::nullopt,
    std::optional<at::Tensor> table_global_capacities = std::nullopt,
    // The cache is nearly full (true), or has room (false): how the victims
    // are taken. Not said: as before. Only for the insert with overflow.
    std::optional<bool> sorted_insert = std::nullopt);

void table_erase_by_score(at::Tensor table_storage, torch::Dtype key_dtype,
                          int64_t bucket_capacity, at::Tensor bucket_sizes,
                          std::optional<at::Tensor> counter,
                          ScoreType threshold, int64_t begin, int64_t end,
                          int64_t num_scores, int64_t score_index,
                          at::Tensor counts);

void table_erase(at::Tensor table_storage, at::Tensor table_bucket_offsets,
                 int64_t bucket_capacity, at::Tensor bucket_sizes,
                 at::Tensor keys, at::Tensor table_ids,
                 std::optional<at::Tensor> indices, int64_t num_scores = 1,
                 std::optional<at::Tensor> table_global_capacities =
                     std::nullopt);

std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor>
table_export_batch(at::Tensor table_storage, int64_t bucket_capacity,
                   int64_t batch, int64_t offset, torch::Dtype key_dtype,
                   std::optional<ScoreType> threshold = std::nullopt,
                   int64_t table_begin = 0, int64_t num_scores = 1,
                   int64_t score_index = 0);

at::Tensor table_count_matched(at::Tensor table_storage, torch::Dtype key_dtype,
                               int64_t bucket_capacity, ScoreType threshold,
                               int64_t begin = -1, int64_t end = -1,
                               int64_t num_scores = 1, int64_t score_index = 0);

void table_copy_score_blocks(at::Tensor src_storage, int64_t src_bucket_capacity,
                             at::Tensor dst_storage, int64_t dst_bucket_capacity,
                             int64_t num_scores, int64_t src_bkt_begin,
                             int64_t dst_bkt_begin, at::Tensor src_slots,
                             at::Tensor dst_slots, torch::Dtype key_dtype);

at::Tensor table_gather_score_blocks(at::Tensor table_storage,
                                     int64_t bucket_capacity, int64_t num_scores,
                                     int64_t bkt_begin, at::Tensor slots,
                                     torch::Dtype key_dtype);

void table_scatter_score_blocks(at::Tensor table_storage,
                                int64_t bucket_capacity, int64_t num_scores,
                                int64_t bkt_begin, at::Tensor slots,
                                at::Tensor values, torch::Dtype key_dtype);

// Write-back for replay_increment: place (key, score words) at the given
// table-relative slots. Returns (status, same_key) -- status is the slot
// written, or -1 when the key's home bucket does not contain that slot (the
// caller raises), same_key marks slots that already held the same key.
std::tuple<at::Tensor, at::Tensor> table_scatter_keys_at_slots(
    at::Tensor table_storage, at::Tensor table_bucket_offsets,
    int64_t bucket_capacity, at::Tensor bucket_sizes, at::Tensor keys,
    at::Tensor table_ids, at::Tensor slots, at::Tensor scores,
    int64_t num_scores = 1,
    std::optional<at::Tensor> table_global_capacities = std::nullopt);

std::vector<at::Tensor> table_partition(at::Tensor storage,
                                        std::vector<torch::Dtype> dtypes,
                                        int64_t bucket_capacity,
                                        int64_t num_buckets);

std::vector<at::Tensor> tensor_partition(at::Tensor input,
                                         std::vector<int64_t> byte_range,
                                         std::vector<torch::Dtype> dtypes);

std::vector<at::Tensor> bucketize_keys(at::Tensor keys, at::Tensor table_ids,
                                       at::Tensor table_bucket_offsets,
                                       int64_t num_buckets,
                                       int64_t bucket_capacity,
                                       std::optional<at::Tensor>
                                           table_global_capacities =
                                               std::nullopt);

void table_update_counter_with_layout(
    at::Tensor counter, at::Tensor slot_indices, int32_t delta,
    at::Tensor table_bucket_offsets, int64_t bucket_capacity,
    int64_t main_capacity, int64_t num_tables,
    c10::optional<at::Tensor> table_ids,
    c10::optional<at::Tensor> overflow_output_offsets,
    int64_t overflow_bucket_capacity);

// Resolve table-relative hash slots to the value rows they own, taking the
// next row of the slot's table for a slot that has none yet when `allocate`;
// a row at or past the table's `row_limits` entry is asserted on the device.
at::Tensor table_resolve_rows(at::Tensor rows, at::Tensor row_counters,
                              at::Tensor row_limits,
                              at::Tensor table_bucket_offsets,
                              int64_t bucket_capacity, at::Tensor slots,
                              at::Tensor table_ids, bool allocate);

// Rehash support. table_collect_reclaimed_rows returns the rows owned by the
// reclaimed slots of buckets [bkt_begin, bkt_end) as int64[num_rows], where
// num_rows is how many there are (the table's row counter minus its live
// keys). table_place_reclaimed_rows then gives each of those rows a free slot
// of the (new) table's bucket range, marking the slot reclaimed: its key becomes
// ReclaimKey and its digest that key's.
at::Tensor table_collect_reclaimed_rows(at::Tensor keys, at::Tensor rows,
                                        int64_t bkt_begin, int64_t bkt_end,
                                        int64_t bucket_capacity,
                                        int64_t num_rows);
void table_place_reclaimed_rows(at::Tensor keys, at::Tensor digests,
                                at::Tensor rows, at::Tensor carried,
                                int64_t bkt_begin, int64_t bkt_end,
                                int64_t bucket_capacity);

// Restore the reclaimed slots a dump names ([n] slots or [n, 2] pairs) and any
// independent rows on a replica: an empty slot becomes reclaimed with the row, a
// reclaimed one must already own it, and a live key still in the slot is erased
// first (see table_rows.cu).
void table_restore_reclaimed_slots(at::Tensor table_storage,
                                   at::Tensor table_bucket_offsets,
                                   int64_t bucket_capacity,
                                   at::Tensor bucket_sizes,
                                   std::optional<at::Tensor> rows,
                                   at::Tensor slot_index, int64_t table_id,
                                   int64_t num_scores, torch::Dtype key_dtype);

} // namespace dyn_emb
