// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "table_operation/table_view.cuh"
#include "types.cuh"

namespace dyn_emb::placement {
using table::Home;
using table::OptionalTensor;
using table::TableLayout;
using table::TableView;
using table::Tensor;
using table::get_home_bucket;
using table::make_table;
using table::make_view;
using table::table_capacity;
using table::check_tensor_vector;

using CacheLayout = std::tuple<TableLayout, Tensor, int64_t, Tensor, Tensor>;

struct CounterView {
  TableView map;
  int *sizes;
  int64_t threshold;
  // After placement, only keys awaiting publication have a nonnegative slot.
  int64_t *slots;
};

struct StorageView {
  TableView map;
  const int64_t *rows;

  // Physical slots span the fused group. Values are addressed per table.
  __device__ int64_t row_from_flat(int64_t tid, int64_t flat) const {
    return rows ? rows[flat]
                : flat - map.offsets[tid] * map.table.bucket_capacity();
  }
};

struct CacheView {
  TableView map;
  Table overflow;
  const int64_t *overflow_offsets;
  int32_t *pins;

  __device__ void pin(int64_t tid, int64_t slot) const {
    const auto main_capacity = overflow_offsets[tid];
    const int64_t flat =
        slot < main_capacity
            ? map.offsets[tid] * map.table.bucket_capacity() + slot
            : map.table.capacity() + tid * overflow.bucket_capacity() +
                  (slot - main_capacity);
    atomicAdd(pins + flat, 1);
  }
};

inline const Key *checked_key_ptr(const Tensor &keys) {
  TORCH_CHECK(keys.is_cuda() && keys.dim() == 1 && keys.is_contiguous() &&
                  (keys.scalar_type() == at::kLong ||
                   keys.scalar_type() == at::kUInt64),
              "invalid placement keys");
  return reinterpret_cast<const Key *>(keys.data_ptr());
}
} // namespace dyn_emb::placement
