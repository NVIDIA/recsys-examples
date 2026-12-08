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

#include "check.h"
#include "index_calculation.h"
#include "utils.h"
#include <c10/cuda/CUDAGuard.h>
#ifdef DEMB_USE_PYBIND11
#include <torch/extension.h>
#endif
#include <thrust/iterator/transform_iterator.h>
#include <thrust/iterator/transform_output_iterator.h>
#include <tuple>

namespace dyn_emb {

namespace {

struct CastI32ToI64 {
  __host__ __device__ __forceinline__ int64_t operator()(int32_t x) const {
    return static_cast<int64_t>(x);
  }
};

struct CacheMiss {
  const bool *found;

  __host__ __device__ bool operator()(int64_t i) const { return !found[i]; }
};

struct BackfillCacheHit {
  const bool *found;
  const int64_t *storage_rows;

  __host__ __device__ bool operator()(int64_t i) const {
    return found[i] && storage_rows[i] < 0;
  }
};

struct NewCacheMiss {
  const int64_t *miss_count;
  const int64_t *storage_rows;
  const int64_t *miss_positions;

  __host__ __device__ bool operator()(int64_t i) const {
    // The miss positions outside the live prefix were not written.
    return i < *miss_count && storage_rows[miss_positions[i]] < 0;
  }
};

template <size_t... Fields> struct ReadSelectedCacheFields {
  const int64_t *input_positions;
  const int64_t *inputs[sizeof...(Fields)];

  __host__ __device__ auto operator()(int64_t i) const {
    const int64_t input = input_positions ? input_positions[i] : i;
    return thrust::make_tuple(i, inputs[Fields][input]...);
  }
};

template <typename Flags, typename Inputs, typename Outputs, size_t... Fields>
void select_cache_rows(Flags flags, const int64_t *input_positions,
                       int64_t *count, const at::Tensor &positions,
                       const Inputs &inputs, const Outputs &outputs,
                       cudaStream_t stream, std::index_sequence<Fields...>) {
  auto destination = thrust::make_zip_iterator(thrust::make_tuple(
      positions.data_ptr<int64_t>(),
      reinterpret_cast<int64_t *>(std::get<Fields>(outputs).data_ptr())...));
  // Read payloads only for positions selected by CUB.
  ReadSelectedCacheFields<Fields...> gather{
      input_positions,
      {reinterpret_cast<const int64_t *>(
          std::get<Fields>(inputs).data_ptr())...}};
  auto selected = thrust::make_transform_output_iterator(destination, gather);
  select_index_async<int64_t, int64_t>(positions.numel(), flags, selected, count,
                                      positions.device(), stream);
}

} // namespace

at::Tensor segmented_sum_cuda(at::Tensor data, at::Tensor offsets) {
  TORCH_CHECK(data.is_cuda(), "data must be on CUDA");
  TORCH_CHECK(offsets.is_cuda(), "offsets must be on CUDA");
  TORCH_CHECK(offsets.dtype() == at::kLong, "offsets must be int64");
  TORCH_CHECK(data.dtype() == at::kInt, "data must be int32");

  int64_t num_segments = offsets.size(0) - 1;
  TORCH_CHECK(num_segments > 0,
              "offsets size must be at least 2 (num_segments >= 1)");

  auto device = data.device();
  cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

  at::Tensor output = torch::empty(
      {num_segments}, at::TensorOptions().dtype(at::kLong).device(device));

  const int64_t *d_offsets = offsets.data_ptr<int64_t>();
  const int32_t *d_data = data.data_ptr<int32_t>();
  int64_t *d_out = output.data_ptr<int64_t>();

  auto cast_iter = thrust::make_transform_iterator(d_data, CastI32ToI64{});

  size_t temp_storage_bytes = 0;
  cub::DeviceSegmentedReduce::Sum(nullptr, temp_storage_bytes, cast_iter, d_out,
                                  static_cast<int>(num_segments), d_offsets,
                                  d_offsets + 1, stream);

  at::Tensor temp_storage =
      torch::empty({static_cast<int64_t>(temp_storage_bytes)},
                   at::TensorOptions().dtype(at::kByte).device(device));

  cub::DeviceSegmentedReduce::Sum(
      temp_storage.data_ptr(), temp_storage_bytes, cast_iter, d_out,
      static_cast<int>(num_segments), d_offsets, d_offsets + 1, stream);
  DEMB_CUDA_KERNEL_LAUNCH_CHECK();

  return output;
}

template <typename InT, typename OutT>
__global__ void get_table_range_kernel(int64_t num_table,
                                       int64_t feature_x_batch,
                                       InT const *__restrict__ offsets,
                                       OutT const *__restrict__ feature_offsets,
                                       OutT *__restrict__ table_range) {
  int tid = blockIdx.x * blockDim.x + threadIdx.x;
  if (tid < num_table + 1) {
    OutT num_feature = feature_offsets[num_table];
    int64_t batch = feature_x_batch / num_feature;
    OutT feature_offset = feature_offsets[tid];
    int64_t feature_x_batch_offset = feature_offset * batch;
    table_range[tid] = static_cast<OutT>(offsets[feature_x_batch_offset]);
  }
}

at::Tensor get_table_range(at::Tensor offsets, at::Tensor feature_offsets) {
  if (!offsets.is_cuda()) {
    throw std::runtime_error("Tensor <offsets> must be on CUDA device.");
  }
  if (!feature_offsets.is_cuda()) {
    throw std::runtime_error(
        "Tensor <feature_offsets> must be on CUDA device.");
  }
  int64_t feature_x_batch = offsets.size(0) - 1;
  int64_t num_table = feature_offsets.size(0) - 1;

  auto stream = at::cuda::getCurrentCUDAStream().stream();
  at::Tensor table_range = at::empty_like(feature_offsets);

  int block_size = 128;
  if (num_table + 1 < block_size) {
    block_size = num_table + 1;
  }
  int grid_size = (num_table + block_size) / block_size;
  auto offset_type = scalartype_to_datatype(offsets.dtype().toScalarType());
  auto range_type =
      scalartype_to_datatype(feature_offsets.dtype().toScalarType());
  DISPATCH_OFFSET_INT_TYPE(offset_type, offset_t, [&] {
    DISPATCH_OFFSET_INT_TYPE(range_type, range_t, [&] {
      get_table_range_kernel<offset_t, range_t>
          <<<grid_size, block_size, 0, stream>>>(
              num_table, feature_x_batch,
              reinterpret_cast<offset_t *>(offsets.data_ptr()),
              reinterpret_cast<range_t *>(feature_offsets.data_ptr()),
              reinterpret_cast<range_t *>(table_range.data_ptr()));
    });
  });
  DEMB_CUDA_KERNEL_LAUNCH_CHECK();
  return table_range;
}

std::tuple<int64_t, at::Tensor, std::vector<c10::optional<at::Tensor>>>
flagged_compact(at::Tensor flags,
                std::vector<c10::optional<at::Tensor>> inputs) {

  auto device = flags.device();
  auto stream = at::cuda::getCurrentCUDAStream().stream();
  int64_t num_total = flags.size(0);
  TORCH_CHECK(flags.dtype() == at::kBool, "flags must be bool");

  std::vector<at::Tensor> real_inputs;
  std::vector<size_t> real_positions;
  for (size_t i = 0; i < inputs.size(); i++) {
    if (inputs[i].has_value()) {
      auto &t = inputs[i].value();
      TORCH_CHECK(t.dim() == 1, "all inputs must be 1D");
      TORCH_CHECK(t.element_size() == 8,
                  "all inputs must be 8-byte elements (int64/uint64)");
      TORCH_CHECK(t.size(0) == num_total, "all inputs must match flags length");
      real_inputs.push_back(t);
      real_positions.push_back(i);
    }
  }
  size_t num_real = real_inputs.size();

  if (num_total == 0) {
    auto empty_idx =
        at::empty({0}, at::TensorOptions().dtype(at::kLong).device(device));
    std::vector<c10::optional<at::Tensor>> full_out(inputs.size(),
                                                    c10::nullopt);
    for (size_t j = 0; j < num_real; j++) {
      auto s = real_inputs[j].sizes().vec();
      s[0] = 0;
      full_out[real_positions[j]] = at::empty(s, real_inputs[j].options());
    }
    return {0, empty_idx, full_out};
  }

  auto num_selected =
      at::empty({1}, at::TensorOptions().dtype(at::kLong).device(device));
  auto out_indices = at::empty(
      {num_total}, at::TensorOptions().dtype(at::kLong).device(device));
  std::vector<at::Tensor> real_outputs;
  real_outputs.reserve(num_real);
  for (const auto &inp : real_inputs) {
    real_outputs.push_back(at::empty_like(inp));
  }

  std::vector<int64_t const *> in_ptrs(num_real);
  std::vector<int64_t *> out_ptrs(num_real);
  for (size_t i = 0; i < num_real; i++) {
    in_ptrs[i] = reinterpret_cast<int64_t const *>(real_inputs[i].data_ptr());
    out_ptrs[i] = reinterpret_cast<int64_t *>(real_outputs[i].data_ptr());
  }

  auto *d_flags = flags.data_ptr<bool>();
  auto *d_out_idx = out_indices.data_ptr<int64_t>();
  auto *d_num_sel = num_selected.data_ptr<int64_t>();

  switch (num_real) {
  case 0:
    select_index_async<int64_t, int64_t>(num_total, d_flags, d_out_idx,
                                         d_num_sel, device, stream);
    break;
  case 1:
    flagged_compact_cub<1>(num_total, d_flags, in_ptrs.data(), out_ptrs.data(),
                           d_out_idx, d_num_sel, device, stream);
    break;
  case 2:
    flagged_compact_cub<2>(num_total, d_flags, in_ptrs.data(), out_ptrs.data(),
                           d_out_idx, d_num_sel, device, stream);
    break;
  case 3:
    flagged_compact_cub<3>(num_total, d_flags, in_ptrs.data(), out_ptrs.data(),
                           d_out_idx, d_num_sel, device, stream);
    break;
  case 4:
    flagged_compact_cub<4>(num_total, d_flags, in_ptrs.data(), out_ptrs.data(),
                           d_out_idx, d_num_sel, device, stream);
    break;
  case 5:
    flagged_compact_cub<5>(num_total, d_flags, in_ptrs.data(), out_ptrs.data(),
                           d_out_idx, d_num_sel, device, stream);
    break;
  case 6:
    flagged_compact_cub<6>(num_total, d_flags, in_ptrs.data(), out_ptrs.data(),
                           d_out_idx, d_num_sel, device, stream);
    break;
  default:
    TORCH_CHECK(false,
                "flagged_compact supports at most 6 non-None input tensors");
  }

  int64_t h_count = num_selected.cpu().item<int64_t>();
  auto sliced_indices = out_indices.slice(0, 0, h_count);

  std::vector<c10::optional<at::Tensor>> full_outputs(inputs.size(),
                                                      c10::nullopt);
  for (size_t j = 0; j < num_real; j++) {
    full_outputs[real_positions[j]] = real_outputs[j].slice(0, 0, h_count);
  }

  return {h_count, sliced_indices, full_outputs};
}

using CacheMisses =
    std::tuple<int64_t, at::Tensor, at::Tensor, at::Tensor, at::Tensor>;
using NewCacheKeys = std::tuple<int64_t, at::Tensor, at::Tensor, at::Tensor,
                                c10::optional<at::Tensor>>;

std::tuple<CacheMisses, NewCacheKeys, at::Tensor>
compact_cache_lookup(const at::Tensor &founds, const at::Tensor &keys,
                     const at::Tensor &table_ids, const at::Tensor &storage_rows,
                     const c10::optional<at::Tensor> &scores,
                     bool collect_backfills) {
  TORCH_CHECK(founds.is_cuda() && founds.dim() == 1 &&
                  founds.is_contiguous() && founds.scalar_type() == at::kBool,
              "founds must be a contiguous CUDA bool vector");
  const auto device = founds.device();
  const int64_t capacity = founds.numel();
  const auto check_input = [&](const at::Tensor &input) {
    TORCH_CHECK(input.device() == device && input.dim() == 1 &&
                    input.numel() == capacity && input.is_contiguous() &&
                    input.element_size() == sizeof(int64_t),
                "cache miss fields must be contiguous 64-bit vectors matching founds");
  };
  check_input(keys);
  check_input(table_ids);
  check_input(storage_rows);
  TORCH_CHECK(storage_rows.scalar_type() == at::kLong,
              "storage rows must be int64");
  if (scores) {
    check_input(*scores);
  }

  c10::cuda::CUDAGuard guard(device);
  const auto index_options = keys.options().dtype(at::kLong);
  auto miss_pos = at::empty({capacity}, index_options);
  auto miss_keys = at::empty_like(keys);
  auto miss_tids = at::empty_like(table_ids);
  auto miss_rows = at::empty_like(storage_rows);
  auto new_pos = at::empty_like(miss_pos);
  auto new_keys = at::empty_like(keys);
  auto new_tids = at::empty_like(table_ids);
  c10::optional<at::Tensor> new_scores;
  if (scores) {
    new_scores = at::empty_like(*scores);
  }

  auto backfill_pos = at::empty({collect_backfills ? capacity : 0}, index_options);
  int64_t num_miss = 0, num_new = 0, num_backfill = 0;
  if (capacity > 0) {
    auto counts = at::empty({collect_backfills ? 3 : 2}, index_options);
    auto *d_counts = counts.data_ptr<int64_t>();
    const auto stream = at::cuda::getCurrentCUDAStream(device.index()).stream();
    const auto positions = thrust::counting_iterator<int64_t>(0);
    auto miss_flags = thrust::make_transform_iterator(
        positions, CacheMiss{founds.data_ptr<bool>()});
    select_cache_rows(miss_flags, nullptr, d_counts, miss_pos,
                      std::tie(keys, table_ids, storage_rows),
                      std::tie(miss_keys, miss_tids, miss_rows), stream,
                      std::make_index_sequence<3>{});

    // Keep the live miss count on the device until both selections have run.
    const auto *d_miss_pos = miss_pos.data_ptr<int64_t>();
    auto new_flags = thrust::make_transform_iterator(
        positions,
        NewCacheMiss{d_counts, storage_rows.data_ptr<int64_t>(), d_miss_pos});
    if (scores) {
      select_cache_rows(new_flags, d_miss_pos, d_counts + 1, new_pos,
                        std::tie(keys, table_ids, *scores),
                        std::tie(new_keys, new_tids, *new_scores), stream,
                        std::make_index_sequence<3>{});
    } else {
      select_cache_rows(new_flags, d_miss_pos, d_counts + 1, new_pos,
                        std::tie(keys, table_ids), std::tie(new_keys, new_tids),
                        stream, std::make_index_sequence<2>{});
    }
    if (collect_backfills) {
      auto backfill_flags = thrust::make_transform_iterator(
          positions, BackfillCacheHit{founds.data_ptr<bool>(),
                                      storage_rows.data_ptr<int64_t>()});
      select_index_async<int64_t, int64_t>(
          capacity, backfill_flags, backfill_pos.data_ptr<int64_t>(),
          d_counts + 2, device, stream);
    }
    DEMB_CUDA_KERNEL_LAUNCH_CHECK();
    const auto host_counts = counts.cpu();
    const auto *h_counts = host_counts.data_ptr<int64_t>();
    num_miss = h_counts[0];
    num_new = h_counts[1];
    if (collect_backfills) {
      num_backfill = h_counts[2];
    }
  }

  if (new_scores) {
    *new_scores = new_scores->narrow(0, 0, num_new);
  }
  CacheMisses misses{num_miss, miss_pos.narrow(0, 0, num_miss),
                     miss_keys.narrow(0, 0, num_miss),
                     miss_tids.narrow(0, 0, num_miss),
                     miss_rows.narrow(0, 0, num_miss)};
  NewCacheKeys new_keys_to_insert{
      num_new, new_pos.narrow(0, 0, num_new), new_keys.narrow(0, 0, num_new),
      new_tids.narrow(0, 0, num_new), new_scores};
  return {misses, new_keys_to_insert, backfill_pos.narrow(0, 0, num_backfill)};
}

std::pair<CacheMisses, NewCacheKeys>
compact_cache_misses(const at::Tensor &founds, const at::Tensor &keys,
                     const at::Tensor &table_ids, const at::Tensor &storage_rows,
                     const c10::optional<at::Tensor> &scores) {
  auto [misses, new_keys, backfills] =
      compact_cache_lookup(founds, keys, table_ids, storage_rows, scores, false);
  return {std::move(misses), std::move(new_keys)};
}

} // namespace dyn_emb

#ifdef DEMB_USE_PYBIND11
void bind_index_calculation_op(py::module &m) {
  m.def("get_table_range", &dyn_emb::get_table_range,
        "Make offsets from <feature, batch> scope into <table> scope",
        py::arg("offsets"), py::arg("feature_offsets"));

  m.def("flagged_compact", &dyn_emb::flagged_compact,
        "CUB stream compaction with zipped iterators. "
        "Accepts Optional[Tensor] in inputs; None passes through. "
        "Returns (count, indices[count], [opt_tensors[count]...]).",
        py::arg("flags"), py::arg("inputs"));

  m.def("compact_cache_misses", &dyn_emb::compact_cache_misses,
        "Select cache misses and their new backing keys, reading both counts once. "
        "The second selection's positions index the first selection.",
        py::arg("founds"), py::arg("keys"), py::arg("table_ids"),
        py::arg("storage_rows"), py::arg("scores") = py::none());

  m.def("compact_cache_lookup", &dyn_emb::compact_cache_lookup,
        "Select cache misses, new keys and cache-only positions in one readback.",
        py::arg("founds"), py::arg("keys"), py::arg("table_ids"),
        py::arg("storage_rows"), py::arg("scores"),
        py::arg("collect_backfills"));

  m.def("segmented_sum_cuda", &dyn_emb::segmented_sum_cuda,
        "Segmented sum: output[i] = sum(data[offsets[i]:offsets[i+1]]). data "
        "int32, offsets int64, output int64. Async.",
        py::arg("data"), py::arg("offsets"));
}
  #endif
