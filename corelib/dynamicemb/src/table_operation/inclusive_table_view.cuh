// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "table.cuh"
#include "types.cuh"

namespace dyn_emb::inclusive {
using Tensor = at::Tensor;
using OptionalTensor = std::optional<Tensor>;
using Key = uint64_t;
using Bucket = LinearBucket<Key>;
using Table = LinearBucketTable<Bucket>;
using TableLayout =
    std::tuple<Tensor, Tensor, int64_t, int64_t, OptionalTensor>;
using CacheLayout = std::tuple<TableLayout, Tensor, int64_t, Tensor, Tensor>;
using FrequencyAdmission = std::tuple<TableLayout, Tensor, int64_t>;
using ProbabilityAdmission = std::tuple<double, double, OptionalTensor>;

struct TableView {
  Table table;
  const int64_t *offsets = nullptr;
};

struct StorageView {
  TableView map;
  const int64_t *rows;

  // Physical slots span the fused group. Values are addressed per table.
  __device__ int64_t row_from_flat(int64_t tid, int64_t flat) const {
    return rows ? rows[flat]
                : flat - map.offsets[tid] * map.table.bucket_capacity();
  }

  __device__ int64_t row(int64_t tid, int64_t slot) const {
    if (slot < 0 || !rows)
      return slot;
    return rows[map.offsets[tid] * map.table.bucket_capacity() + slot];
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

inline const Tensor &vector_on(const Tensor &t, const c10::Device &device,
                               at::ScalarType dtype, int64_t length,
                               const char *name) {
  TORCH_CHECK(t.device() == device && t.scalar_type() == dtype &&
                  t.dim() == 1 && t.is_contiguous() &&
                  (length < 0 || t.numel() == length),
              "invalid inclusive lookup ", name);
  return t;
}

inline Table make_table(const Tensor &bytes, int64_t width, int64_t scores,
                        const c10::Device &device,
                        const int64_t *global = nullptr) {
  vector_on(bytes, device, at::kByte, -1, "table");
  TORCH_CHECK(width > 0 && (scores == 1 || scores == 2),
              "invalid table layout");
  const int64_t bucket_bytes =
      (Bucket::ScoreOffset + scores * sizeof(ScoreType)) * width;
  TORCH_CHECK(bytes.numel() % bucket_bytes == 0, "incomplete lookup bucket");
  return {bytes.data_ptr<uint8_t>(), uint64_t(bytes.numel() / bucket_bytes),
          width, scores, global};
}

inline int64_t table_capacity(const Table &table) {
  return table.num_buckets_ * table.bucket_capacity_;
}

inline TableView make_view(const TableLayout &layout, const c10::Device &device,
                           int64_t num_tables) {
  const auto &[bytes, offsets, width, scores, global] = layout;
  vector_on(offsets, device, at::kLong, num_tables + 1, "bucket offsets");
  if (global)
    vector_on(*global, device, at::kLong, num_tables, "global capacities");
  return {make_table(bytes, width, scores, device,
                     global_capacities_ptr(global, offsets)),
          offsets.data_ptr<int64_t>()};
}

} // namespace dyn_emb::inclusive
