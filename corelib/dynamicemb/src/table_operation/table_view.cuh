// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "table.cuh"
#include <optional>

namespace dyn_emb::table {
using Tensor = at::Tensor;
using OptionalTensor = std::optional<Tensor>;
using TableLayout =
    std::tuple<Tensor, Tensor, int64_t, int64_t, OptionalTensor>;

struct TableView {
  Table table;
  const int64_t *offsets = nullptr;
};

struct Home {
  int64_t id, first, capacity;
};
__device__ inline Home get_home_bucket(TableView map, int64_t tid,
                                       int64_t hash) {
  Home h{};
  map.table.home_bucket(map.offsets, tid, hash, &h.id, &h.first, &h.capacity);
  return h;
}

inline const Tensor &check_tensor_vector(const Tensor &t,
                                         const c10::Device &device,
                                         at::ScalarType dtype, int64_t length,
                                         const char *name) {
  TORCH_CHECK(t.device() == device && t.scalar_type() == dtype &&
                  t.dim() == 1 && t.is_contiguous() &&
                  (length < 0 || t.numel() == length),
              "invalid table tensor for ", name);
  return t;
}

inline Table make_table(const Tensor &bytes, int64_t bucket_capacity,
                        int64_t num_scores, const c10::Device &device,
                        const int64_t *global_capacities = nullptr) {
  check_tensor_vector(bytes, device, at::kByte, -1, "table");
  TORCH_CHECK(bucket_capacity > 0 && (num_scores == 1 || num_scores == 2),
              "invalid table layout");
  const int64_t bucket_bytes =
      (Bucket::ScoreOffset + num_scores * sizeof(ScoreType)) * bucket_capacity;
  TORCH_CHECK(bytes.numel() % bucket_bytes == 0, "incomplete lookup bucket");
  return {bytes.data_ptr<uint8_t>(), uint64_t(bytes.numel() / bucket_bytes),
          bucket_capacity, num_scores, global_capacities};
}

inline int64_t table_capacity(const Table &table) {
  return table.num_buckets_ * table.bucket_capacity_;
}

inline TableView make_view(const TableLayout &layout, const c10::Device &device,
                           int64_t num_tables) {
  const auto &[bytes, offsets, bucket_capacity, num_scores, global_capacities] = layout;
  check_tensor_vector(offsets, device, at::kLong, num_tables + 1,
                      "bucket offsets");
  if (global_capacities)
    check_tensor_vector(*global_capacities, device, at::kLong, num_tables,
                        "global capacities");
  return {make_table(bytes, bucket_capacity, num_scores, device,
                     global_capacities_ptr(global_capacities, offsets)),
          offsets.data_ptr<int64_t>()};
}
} // namespace dyn_emb::table
