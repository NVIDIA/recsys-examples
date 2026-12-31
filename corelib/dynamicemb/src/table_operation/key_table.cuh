// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "table_view.cuh"
#include "jit/jit_link.h"
#include "table_occupancy.h"
#include <memory>

namespace dyn_emb::table {

struct RowAllocator {
  Tensor rows, counters, limits;
};

struct OverflowTable {
  Tensor storage, bucket_sizes, output_offsets;
  int64_t bucket_capacity;
};

// One physical hash table, shared by all launches until rehash replaces it.
// Keep tensor owners here. Only the short-lived device views contain pointers.
struct KeyTable {
  Tensor storage, bucket_offsets, bucket_sizes;
  int64_t bucket_capacity, num_scores;
  OptionalTensor global_capacities;
  std::shared_ptr<EvictionPolicy> eviction_policy;
  std::optional<RowAllocator> row_allocator;
  std::optional<OverflowTable> overflow;
  OptionalTensor ref_counts;
  mutable TableOccupancy occupancy;

  int64_t capacity() const { return bucket_sizes.numel() * bucket_capacity; }
  double cached_load_factor() const {
    return occupancy.cached_load_factor(bucket_sizes, capacity());
  }
  bool nearly_full() const { return occupancy.nearly_full(bucket_sizes, capacity()); }
  void record_cache_insert(int64_t inserted, int64_t evicted) {
    occupancy.record_cache_insert(inserted, evicted, capacity());
  }
  void invalidate_occupancy() { occupancy.invalidate(); }
  void record_key_erase(int64_t num_keys) { occupancy.record_key_erase(num_keys); }

  int64_t num_tables() const { return bucket_offsets.numel() - 1; }

  TableView view(const c10::Device &device) const {
    TORCH_CHECK(storage.device() == device, "keys and table must be on the same device");
    return {make_table(storage, bucket_capacity, num_scores, device,
                       global_capacities_ptr(global_capacities, bucket_offsets)),
            bucket_offsets.data_ptr<int64_t>()};
  }

  void validate() const {
    const auto device = storage.device();
    TORCH_CHECK(device.is_cuda() && num_tables() > 0, "invalid CUDA key table");
    check_tensor_vector(bucket_offsets, device, at::kLong, -1, "bucket offsets");
    if (global_capacities)
      check_tensor_vector(*global_capacities, device, at::kLong, num_tables(),
                          "global capacities");
    auto main = view(device).table;
    check_tensor_vector(bucket_sizes, device, at::kInt, main.num_buckets_, "bucket sizes");
    int64_t slots = table_capacity(main);
    if (row_allocator) {
      check_tensor_vector(row_allocator->rows, device, at::kLong, slots, "rows");
      check_tensor_vector(row_allocator->counters, device, at::kLong, num_tables(),
                          "row counters");
      check_tensor_vector(row_allocator->limits, device, at::kLong, num_tables(),
                          "row limits");
    }
    if (overflow) {
      TORCH_CHECK(ref_counts && !row_allocator,
                  "overflow requires pin counts and direct row mapping");
      auto extra = make_table(overflow->storage, overflow->bucket_capacity,
                              num_scores, device);
      TORCH_CHECK(extra.num_buckets_ == num_tables(),
                  "expected one overflow bucket per table");
      check_tensor_vector(overflow->bucket_sizes, device, at::kInt, num_tables(),
                          "overflow sizes");
      check_tensor_vector(overflow->output_offsets, device, at::kLong, num_tables(),
                          "overflow offsets");
      slots += table_capacity(extra);
    }
    if (ref_counts)
      check_tensor_vector(*ref_counts, device, at::kInt, slots, "pins");
  }
};
} // namespace dyn_emb::table
