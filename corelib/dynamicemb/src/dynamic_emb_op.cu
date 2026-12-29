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

#include <pybind11/functional.h>
#include <pybind11/pybind11.h>
#include <torch/extension.h>

#include "ATen/ATen.h"
#include "ATen/cuda/CUDAContext.h"
#include "check.h"
#include "hier_output_dist/common/common.h"
#include "lookup_backward.h"
#include "lookup_forward.h"
#include "lookup_kernel.cuh"
#include "pooled_layout.cuh"
#include "state/mixed_dim_view.h"
#include "state/host_writeback.h"
#include "torch_utils.h"
#include "utils.h"
#include <c10/cuda/CUDAGuard.h>
#include <cub/cub.cuh>
#include <cstdint>
#include <limits>
#include <optional>
#include <stdexcept>
#include <torch/torch.h>

#include "table_operation/types.cuh"

namespace py = pybind11;
using namespace dyn_emb;

template <typename scalar_t>
__global__ void
compact_offsets(const scalar_t *offsets, scalar_t *features_offsets,
                const int64_t num_features, const int64_t batch_size) {
  for (int tid = threadIdx.x + blockIdx.x * blockDim.x; tid < num_features;
       tid += blockDim.x * gridDim.x) {
    features_offsets[tid] = offsets[tid * batch_size];
  }
  if (threadIdx.x == 0) {
    features_offsets[num_features] = offsets[num_features * batch_size];
  }
}

std::vector<int64_t> offsets_to_table_features_offsets(
    const at::Tensor &offsets, const std::vector<int> &table_offsets_in_feature,
    const int64_t batch_size, cudaStream_t stream) {
  int64_t table_num = table_offsets_in_feature.size() - 1;
  int64_t num_features = (offsets.numel() - 1) / batch_size;
  at::Tensor h_features_offsets =
      at::empty({num_features + 1},
                offsets.options().device(at::kCPU).pinned_memory(true));
  if (num_features == 0) {
    return {0, 0};
  }
  AT_DISPATCH_INTEGRAL_TYPES(offsets.scalar_type(), "compact_offsets", [&] {
    compact_offsets<<<num_features / 1024 + 1, 1024, 0, stream>>>(
        offsets.data_ptr<scalar_t>(), h_features_offsets.data_ptr<scalar_t>(),
        num_features, batch_size);
  });
  AT_CUDA_CHECK(cudaStreamSynchronize(stream));
  std::vector<int64_t> table_features_offsets(table_offsets_in_feature.size(),
                                              0);
  for (int i = 0; i < table_offsets_in_feature.size(); ++i) {
    table_features_offsets[i] =
        h_features_offsets[table_offsets_in_feature[i]].item<int64_t>();
  }
  return table_features_offsets;
}

// Row i of output (row out_row[i] with out_row, int32 [index.numel()]) gets
// row index[i] of input.
void gather_embedding(at::Tensor input, at::Tensor output, at::Tensor index,
                      const std::optional<at::Tensor> &out_row = std::nullopt) {
  TORCH_CHECK(output.is_contiguous(),
              "gather_embedding requires a contiguous output tensor");
  auto stream = at::cuda::getCurrentCUDAStream().stream();
  auto &device_prop = DeviceProp::getDeviceProp(index.device().index());
  int num_sms = device_prop.num_sms;
  auto src_type =
      scalartype_to_datatype(convertTypeMetaToScalarType(input.dtype()));
  auto dst_type =
      scalartype_to_datatype(convertTypeMetaToScalarType(output.dtype()));
  auto index_type =
      scalartype_to_datatype(convertTypeMetaToScalarType(index.dtype()));

  int64_t num_total = output.size(0);
  int64_t dim = output.size(1);
  if (num_total != index.numel()) {
    throw std::runtime_error(
        "Number rows of `output` must match with `index`.");
  }
  if (dim != input.size(1)) {
    throw std::runtime_error(
        "Number cols of `output` must match with `input`.");
  }
  TORCH_CHECK(!out_row.has_value() ||
                  (out_row->is_cuda() && out_row->is_contiguous() &&
                   out_row->scalar_type() == at::kInt &&
                   out_row->numel() == num_total),
              "out_row must be a contiguous CUDA int32 tensor of a row per "
              "index");
  int64_t src_stride = input.stride(0);
  dyn_emb::scatter_fused(
      input.data_ptr(), output.data_ptr(), index.data_ptr(), num_total, dim,
      src_stride, src_type, dst_type, index_type, num_sms, stream,
      out_row.has_value() ? out_row->data_ptr<int32_t>() : nullptr);
}

void gather_embedding_pooled(
    at::Tensor input, at::Tensor output, at::Tensor inverse_index,
    at::Tensor offsets, PoolingMode pooling_mode, int total_D, int batch_size,
    const std::optional<at::Tensor> &D_offsets = std::nullopt, int max_D = 0,
    const std::optional<at::Tensor> &weights = std::nullopt,
    bool feature_dims_vec4 = false) {
  auto stream = at::cuda::getCurrentCUDAStream().stream();
  const int num_slots = static_cast<int>(offsets.size(0)) - 1;

  // Nothing to pool: no bags at all, or a batch with no samples in it. The
  // output already has no rows to fill, so there is no kernel to launch. Note
  // this is not the same as an empty *key* set: a batch whose bags are all
  // empty still has rows, and they have to be written as zeros, which the
  // kernel does on its own.  Mirrors the early return in reduce_grads.
  if (num_slots <= 0 || batch_size <= 0 || output.numel() == 0) {
    return;
  }
  // offsets is F*B+1 entries, so this is a malformed input rather than an
  // empty one.  Check it before deriving anything from the shapes.
  TORCH_CHECK(num_slots % batch_size == 0, "offsets holds ", num_slots,
              " bags, which is not divisible by batch_size (", batch_size, ")");

  const auto src_type = get_data_type(input);
  const auto dst_type = get_data_type(output);
  // One index type serves both: the descriptor reads the offsets and the
  // inverse indices through the same pointer type, so a mismatch here would
  // reinterpret one of them rather than convert it.  reduce_grads converts
  // instead; the forward has no reason to allocate, so it refuses.
  TORCH_CHECK(inverse_index.scalar_type() == offsets.scalar_type(),
              "inverse_index and offsets must have the same dtype, got ",
              inverse_index.scalar_type(), " vs ", offsets.scalar_type());
  const auto offset_type = get_data_type(offsets);

  int dim = D_offsets.has_value() ? max_D : static_cast<int>(input.size(1));
  int src_stride = static_cast<int>(input.stride(0));
  if (D_offsets.has_value()) {
    TORCH_CHECK(D_offsets.value().scalar_type() == at::kInt,
                "D_offsets must be int32, got ",
                D_offsets.value().scalar_type());
  }
  // The optional overload yields nullptr when there is none, which is exactly
  // what a uniform-dim layout wants.
  const int *d_D_offsets = get_pointer<const int>(D_offsets);
  const float *d_weights = nullptr;
  at::Tensor w;
  if (weights.has_value()) {
    w = weights.value().contiguous();
    TORCH_CHECK(w.scalar_type() == at::kFloat,
                "weights must be float32, got ", w.scalar_type());
    TORCH_CHECK(w.is_cuda(), "weights must be a CUDA tensor");
    TORCH_CHECK(w.numel() == inverse_index.numel(),
                "weights.numel() (", w.numel(),
                ") must equal inverse_index.numel() (", inverse_index.numel(),
                ")");
    // MEAN divides the weighted sum by the pool size, which is neither a
    // weighted sum nor a weighted average -- reject it instead of silently
    // producing that.
    TORCH_CHECK(pooling_mode == PoolingMode::kSum,
                "weights require pooling_mode=SUM, got ",
                static_cast<int>(pooling_mode));
    d_weights = get_pointer<const float>(w);
  }
  // dim is the copy width and equals max_D either way: with D_offsets it is
  // max_D outright, without it it is the source row width, which is the
  // storage's max embedding dim -- the same number.
  const dyn_emb::PooledLayout layout{batch_size, num_slots / batch_size, total_D,
                                     dim, d_D_offsets};
  DISPATCH_INTEGER_DATATYPE_FUNCTION(offset_type, index_t, [&] {
    DISPATCH_VALUE_DATATYPE_FUNCTION(src_type, src_t, [&] {
      DISPATCH_VALUE_DATATYPE_FUNCTION(dst_type, dst_t, [&] {
        dyn_emb::scatter_combine<src_t, dst_t, index_t>(
            get_pointer<const src_t>(input),
            get_pointer<dst_t>(output),
            get_pointer<const index_t>(offsets),
            get_pointer<const index_t>(inverse_index),
            pooling_mode,
            layout, src_stride, feature_dims_vec4, stream, d_weights);
      });
    });
  });
}
// For every key, the row of grads its gradient comes from, plus its pooling
// weight.
//
// offsets numbers bags in the input's order, grads in the output's, so the row
// is the transpose (see pooled_layout.cuh).  Doing it here, once per key, is
// what lets LocalReduce read grads directly instead of materializing a permuted
// copy of it.  One thread per bag; every key in a bag shares the bag's row but
// keeps its own weight.
template <typename index_t>
__global__ void
generate_grad_infos_pooled_kernel(const index_t *__restrict__ offsets,
                                  GradInfo<index_t> *__restrict__ grad_infos,
                                  PooledLayout layout,
                                  const float *__restrict__ weights) {
  const int num_bags = layout.num_bags();
  for (int s = blockIdx.x * blockDim.x + threadIdx.x; s < num_bags;
       s += gridDim.x * blockDim.x) {
    const index_t row = static_cast<index_t>(layout.output_index_of_input(s));
    for (index_t j = offsets[s]; j < offsets[s + 1]; ++j) {
      grad_infos[j] = GradInfo<index_t>{row, weights ? weights[j] : 1.0f};
    }
  }
}

// Sequence lookups already have one grads row per key, so the row is the key's
// own index (grad_rows[i] when the output rows were placed by a row map) and
// nothing is pooled, hence no weight.
template <typename index_t>
__global__ void
generate_grad_infos_sequence_kernel(int64_t num_keys,
                                    const int32_t *__restrict__ grad_rows,
                                    GradInfo<index_t> *__restrict__ grad_infos) {
  for (int64_t i = blockIdx.x * (int64_t)blockDim.x + threadIdx.x; i < num_keys;
       i += (int64_t)gridDim.x * blockDim.x) {
    const int64_t row = grad_rows != nullptr ? grad_rows[i] : i;
    grad_infos[i] = GradInfo<index_t>{static_cast<index_t>(row), 1.0f};
  }
}

at::Tensor
reduce_grads(at::Tensor inverse_index, at::Tensor grads, int64_t num_unique,
             int batch_size, int64_t out_dim,
             const std::optional<at::Tensor> &offsets = std::nullopt,
             const std::optional<at::Tensor> &D_offsets = std::nullopt,
             PoolingMode pooling_mode = PoolingMode::kNone, int total_D = 0,
	     const std::optional<at::Tensor> &weights = std::nullopt,
             bool feature_dims_vec4 = false,
             const std::optional<at::Tensor> &grad_rows = std::nullopt) {
  // Pooled (offsets present): grads is [B, total_D], numbered in the output's
  // order, while offsets numbers bags in the input's.  grad_infos bridges the
  // two -- one entry per key, holding the grads row that key's gradient comes
  // from -- so LocalReduce reads grads in place and no permuted copy of it is
  // ever materialized.  Mixed dims only change how a feature's columns are
  // found (layout.col_begin/col_width vs a uniform stride); MEAN scaling is
  // fused into the stage-1 kernel either way.  See pooled_layout.cuh.
  //
  // Sequence (offsets absent): one grads row per key already, so the row is
  // just the key's index, or grad_rows[key] when the forward placed key i's
  // output row at grad_rows[i] (an output dist's row map): the sort by the
  // inverse index stays the same, so the sums are too.
  //
  // The pooling weight rides in the same GradInfo as the row, so the single
  // sort below carries it to the reduce; see GradInfo in lookup_backward.h for
  // why that beats sorting the weights separately.

  int64_t num_keys = inverse_index.size(0);

  if (!inverse_index.is_cuda() || !grads.is_cuda()) {
    throw std::runtime_error("All argument tensors should be on device");
  }

  auto device_ = inverse_index.device();
  auto stream = at::cuda::getCurrentCUDAStream().stream();
  const auto index_dtype = get_data_type(inverse_index);

  // Nothing to reduce.  No keys means no gradient reaches any row, and with no
  // unique rows there is nowhere to put one; num_unique is 0 whenever num_keys
  // is, so the answer really is an empty tensor rather than a shortcut.
  // Zeros rather than empty(): should a caller ever pass num_unique > 0 with no
  // keys, every row's gradient is genuinely zero, and handing back
  // uninitialized memory would feed garbage straight into the optimizer.
  // Mirrors the early return in gather_embedding_pooled.
  if (num_keys <= 0 || num_unique <= 0) {
    return at::zeros({num_unique, out_dim}, grads.options());
  }

  at::Tensor unique_grads = at::empty({num_unique, out_dim}, grads.options());

  TORCH_CHECK(!grad_rows.has_value() ||
                  (!offsets.has_value() && grad_rows->is_cuda() &&
                   grad_rows->is_contiguous() &&
                   grad_rows->scalar_type() == at::kInt &&
                   grad_rows->numel() == num_keys),
              "grad_rows must be a contiguous CUDA int32 tensor of a row per "
              "key, on the sequence path");
  const int32_t *d_grad_rows =
      grad_rows.has_value() ? grad_rows->data_ptr<int32_t>() : nullptr;

  // Validated before anything reads it, since the grad_infos kernel below is
  // the first consumer.
  const float *d_weights = nullptr;
  at::Tensor w;
  if (weights.has_value()) {
    w = weights.value().contiguous();
    TORCH_CHECK(w.scalar_type() == at::kFloat, "weights must be float32, got ",
                w.scalar_type());
    TORCH_CHECK(w.is_cuda(), "weights must be a CUDA tensor");
    TORCH_CHECK(w.numel() == num_keys, "weights.numel() (", w.numel(),
                ") must equal inverse_index.numel() (", num_keys, ")");
    TORCH_CHECK(offsets.has_value(),
                "weights are only supported for pooled (offsets) reduce");
    // Must match the forward: see gather_embedding_pooled.
    TORCH_CHECK(pooling_mode == PoolingMode::kSum,
                "weights require pooling_mode=SUM, got ",
                static_cast<int>(pooling_mode));
    d_weights = get_pointer<const float>(w);
  }

  // GradInfo::grad_index, the offsets and the inverse indices are all
  // IndexType, so the offsets are converted when the caller's type disagrees.
  // This is F*B+1 elements against num_keys of everything else, and it buys a
  // halving of the reduce's instantiations.
  std::optional<at::Tensor> offs_opt;
  if (offsets.has_value()) {
    at::Tensor o = offsets.value();
    if (o.scalar_type() != inverse_index.scalar_type()) {
      o = o.to(inverse_index.scalar_type());
    }
    offs_opt = o;
  }

  constexpr int kBlockSize = 256;
  auto &device_prop = DeviceProp::getDeviceProp();
  const int max_grid_size =
      device_prop.num_sms * (device_prop.max_thread_per_sm / kBlockSize);

  // Only meaningful on the pooled path; the sequence path never reads it.
  dyn_emb::PooledLayout layout{0, 0, 0, 0, nullptr};
  int num_slots = 0;
  if (offs_opt.has_value()) {
    const at::Tensor &offs = offs_opt.value();
    // PooledLayout numbers bags with ints, so the bag count has to fit in one.
    // grad_index is IndexType and no longer constrains this.
    TORCH_CHECK(offs.numel() - 1 <= std::numeric_limits<int32_t>::max(),
                "reduce_grads: ", offs.numel() - 1,
                " bags exceeds what PooledLayout (int) can number");
    num_slots = static_cast<int>(offs.numel() - 1);
    TORCH_CHECK(batch_size > 0, "batch_size must be greater than 0");
    TORCH_CHECK(num_slots % batch_size == 0, "num_slots (", num_slots,
                ") must be divisible by batch_size (", batch_size, ")");
    int num_features = num_slots / batch_size;
    if (D_offsets.has_value()) {
      TORCH_CHECK(D_offsets.value().scalar_type() == at::kInt,
                  "D_offsets must be int32, got ",
                  D_offsets.value().scalar_type());
      TORCH_CHECK(D_offsets.value().numel() == num_features + 1,
                  "D_offsets.numel() (", D_offsets.value().numel(),
                  ") must equal num_features + 1 (", num_features + 1, ")");
    }
    // nullopt gives nullptr, which is how the kernels tell mixed dims from
    // uniform ones.
    const int *d_D_ptr = get_pointer<const int>(D_offsets);
    layout = {batch_size, num_features, total_D, static_cast<int>(out_dim),
              d_D_ptr};
  }

  // grad_infos is packed, so it is sized in bytes rather than viewed as an
  // integer pair.  Everything downstream of it is typed on index_t, hence the
  // single dispatch covering the build, the sort and the reduce.
  int end_bit =
      (num_unique > 1)
          ? (64 - __builtin_clzll(static_cast<uint64_t>(num_unique - 1)))
          : 1;
  DISPATCH_INTEGER_DATATYPE_FUNCTION(index_dtype, index_t, [&] {
    using Info = dyn_emb::GradInfo<index_t>;

    // --- Generate grad_infos ---
    at::Tensor grad_infos =
        at::empty({static_cast<int64_t>(num_keys * sizeof(Info))},
                  at::TensorOptions().dtype(at::kByte).device(device_));
    auto *d_grad_infos = get_pointer<Info>(grad_infos);

    if (offs_opt.has_value()) {
      // One thread per bag; see the kernel for why this is done up front.
      int slot_grid = static_cast<int>(
          std::min(((int64_t)num_slots + kBlockSize - 1) / kBlockSize,
                   (int64_t)max_grid_size));
      generate_grad_infos_pooled_kernel<index_t>
          <<<slot_grid, kBlockSize, 0, stream>>>(
              get_pointer<const index_t>(offs_opt.value()), d_grad_infos,
              layout, d_weights);
    } else {
      int key_grid = static_cast<int>(
          std::min((num_keys + kBlockSize - 1) / kBlockSize,
                   (int64_t)max_grid_size));
      generate_grad_infos_sequence_kernel<index_t>
          <<<key_grid, kBlockSize, 0, stream>>>(num_keys, d_grad_rows,
                                                d_grad_infos);
    }
    DEMB_CUDA_KERNEL_LAUNCH_CHECK();

    // --- Sort (inverse_index, grad_infos) by inverse_index, so that every key
    //     landing on the same unique row ends up contiguous ---
    auto sorted_inverse_index = at::empty_like(inverse_index);
    auto sorted_grad_infos = at::empty_like(grad_infos);

    size_t temp_storage_bytes = 0;
    cub::DeviceRadixSort::SortPairs(
        nullptr, temp_storage_bytes, get_pointer<index_t>(inverse_index),
        get_pointer<index_t>(sorted_inverse_index), d_grad_infos,
        get_pointer<Info>(sorted_grad_infos), num_keys, 0, end_bit, stream);
    auto temp_storage =
        at::empty({static_cast<int64_t>(temp_storage_bytes)},
                  at::TensorOptions().dtype(at::kByte).device(device_));
    cub::DeviceRadixSort::SortPairs(
        temp_storage.data_ptr(), temp_storage_bytes,
        get_pointer<index_t>(inverse_index),
        get_pointer<index_t>(sorted_inverse_index), d_grad_infos,
        get_pointer<Info>(sorted_grad_infos), num_keys, 0, end_bit, stream);

    // --- LocalReduce ---
    // MEAN scaling and the pooling weights are both fused inside the reduce
    // kernel, so no separate scaling pass is needed.
    LocalReduce<index_t> localReduceOp(device_, num_keys, out_dim,
                                       DataType::Float32);
    if (offs_opt.has_value()) {
      localReduceOp.local_reduce(grads, unique_grads, sorted_grad_infos,
                                 sorted_inverse_index, stream, layout,
                                 feature_dims_vec4, offs_opt, pooling_mode);
    } else {
      localReduceOp.local_reduce(grads, unique_grads, sorted_grad_infos,
                                 sorted_inverse_index, stream);
    }
  });

  return unique_grads;
}

// ---------------------------------------------------------------------------
// Flat multi-table load / store
// ---------------------------------------------------------------------------

// NumRegions: 0 = contiguous, 1 = emb-only, 2 = two-region (emb + opt)
// When NumRegions==0, scalar_table_id is used directly (table_ids may be
// nullptr). Output row i takes entry entry_of_row[i] of indices and table_ids
// (entry i when entry_of_row is nullptr), and lies at row out_row[i] of output
// (row i when out_row is nullptr). A partial gather must preserve rows
// already written by another pass. A complete gather can zero missing rows.
template <int NumRegions, typename IndexT, typename ValueT, bool PDL, bool ZeroMissing>
__global__ void load_from_flat_table_kernel_vec4(
    int64_t batch, int64_t output_dim, int64_t output_stride,
    ValueT *__restrict__ output, IndexT const *__restrict__ indices,
    int64_t const *__restrict__ table_ids,
    FlatTablesParams params,
    int64_t scalar_table_id, int64_t const *__restrict__ entry_of_row,
    int32_t const *__restrict__ out_row) {
  int64_t const *__restrict__ table_ptrs = params.ptrs;
  int64_t const *__restrict__ table_value_dims = params.value_dims;
  int64_t const *__restrict__ table_emb_dims = params.emb_dims;
  const int64_t max_emb_dim = params.max_emb_dim;

  constexpr int kWarpSize = 32;
  constexpr int VecSize = 4;
  const int warp_num_per_block = blockDim.x / kWarpSize;
  const int warp_id_in_block = threadIdx.x / kWarpSize;
  const int lane_id = threadIdx.x % kWarpSize;

  auto copy_region_vec4 = [&](ValueT const *src, ValueT *dst, int64_t len) {
    Vec4T<ValueT> v;
    int64_t aligned = (len / VecSize) * VecSize;
    for (int i = 0; VecSize * (kWarpSize * i + lane_id) < aligned; ++i) {
      int idx4 = VecSize * (kWarpSize * i + lane_id);
      v.load(src + idx4);
      v.store(dst + idx4);
    }
    for (int64_t i = aligned + lane_id; i < len; i += kWarpSize) {
      dst[i] = src[i];
    }
  };

  for (int64_t emb_id = warp_num_per_block * blockIdx.x + warp_id_in_block;
       emb_id < batch; emb_id += gridDim.x * warp_num_per_block) {
    int64_t entry = entry_of_row != nullptr ? entry_of_row[emb_id] : emb_id;
    IndexT index = indices[entry];
    if (index < 0) {
      if constexpr (ZeroMissing) {
        const int64_t row = out_row != nullptr ? out_row[emb_id] : emb_id;
        for (int64_t i = lane_id; i < output_dim; i += kWarpSize)
          output[row * output_stride + i] = ValueT(0.0f);
      }
      continue;
    }

    int64_t table_id = NumRegions == 0 ? scalar_table_id : table_ids[entry];
    int64_t vdim = table_value_dims[table_id];
    ValueT const *src_base =
        reinterpret_cast<ValueT const *>(table_ptrs[table_id]) +
        static_cast<int64_t>(index) * vdim;
    const int64_t row = out_row != nullptr ? out_row[emb_id] : emb_id;
    ValueT *dst_base = output + row * output_stride;

    if constexpr (NumRegions == 0) {
      int64_t copy_len = vdim < output_dim ? vdim : output_dim;
      copy_region_vec4(src_base, dst_base, copy_len);
    } else if constexpr (NumRegions == 1) {
      int64_t edim = table_emb_dims[table_id];
      int64_t emb_copy = edim < output_dim ? edim : output_dim;
      copy_region_vec4(src_base, dst_base, emb_copy);
    } else {
      int64_t edim = table_emb_dims[table_id];
      copy_region_vec4(src_base, dst_base, edim);
      int64_t opt_dim = vdim - edim;
      if (opt_dim > 0) {
        copy_region_vec4(src_base + edim, dst_base + max_emb_dim, opt_dim);
      }
    }
  }
#if CUDART_VERSION >= 12000 && __CUDA_ARCH__ >= 900
  // Gather reads only ready slots disjoint from the exchange destinations.
  if constexpr (PDL)
    cudaGridDependencySynchronize();
#endif
}

template <int NumRegions, typename IndexT, typename ValueT, bool PDL, bool ZeroMissing>
__global__ void load_from_flat_table_kernel(
    int64_t batch, int64_t output_dim, int64_t output_stride,
    ValueT *__restrict__ output, IndexT const *__restrict__ indices,
    int64_t const *__restrict__ table_ids,
    FlatTablesParams params,
    int64_t scalar_table_id, int64_t const *__restrict__ entry_of_row,
    int32_t const *__restrict__ out_row) {
  int64_t const *__restrict__ table_ptrs = params.ptrs;
  int64_t const *__restrict__ table_value_dims = params.value_dims;
  int64_t const *__restrict__ table_emb_dims = params.emb_dims;
  const int64_t max_emb_dim = params.max_emb_dim;

  for (int64_t emb_id = blockIdx.x; emb_id < batch; emb_id += gridDim.x) {
    int64_t entry = entry_of_row != nullptr ? entry_of_row[emb_id] : emb_id;
    IndexT index = indices[entry];
    if (index < 0) {
      if constexpr (ZeroMissing) {
        const int64_t row = out_row != nullptr ? out_row[emb_id] : emb_id;
        for (int64_t i = threadIdx.x; i < output_dim; i += blockDim.x)
          output[row * output_stride + i] = ValueT(0.0f);
      }
      continue;
    }

    int64_t table_id = NumRegions == 0 ? scalar_table_id : table_ids[entry];
    int64_t vdim = table_value_dims[table_id];
    ValueT const *src_base =
        reinterpret_cast<ValueT const *>(table_ptrs[table_id]) +
        static_cast<int64_t>(index) * vdim;
    const int64_t row = out_row != nullptr ? out_row[emb_id] : emb_id;
    ValueT *dst_base = output + row * output_stride;

    if constexpr (NumRegions == 0) {
      int64_t copy_len = vdim < output_dim ? vdim : output_dim;
      for (int64_t i = threadIdx.x; i < copy_len; i += blockDim.x)
        dst_base[i] = src_base[i];
    } else if constexpr (NumRegions == 1) {
      int64_t edim = table_emb_dims[table_id];
      int64_t emb_copy = edim < output_dim ? edim : output_dim;
      for (int64_t i = threadIdx.x; i < emb_copy; i += blockDim.x)
        dst_base[i] = src_base[i];
    } else {
      int64_t edim = table_emb_dims[table_id];
      for (int64_t i = threadIdx.x; i < edim; i += blockDim.x)
        dst_base[i] = src_base[i];
      int64_t opt_dim = vdim - edim;
      if (opt_dim > 0) {
        for (int64_t i = threadIdx.x; i < opt_dim; i += blockDim.x)
          dst_base[max_emb_dim + i] = src_base[edim + i];
      }
    }
  }
#if CUDART_VERSION >= 12000 && __CUDA_ARCH__ >= 900
  // Gather reads only ready slots disjoint from the exchange destinations.
  if constexpr (PDL)
    cudaGridDependencySynchronize();
#endif
}

template <int NumRegions, typename IndexT, typename ValueT>
__global__ void store_to_flat_table_kernel_vec4(
    int64_t batch, int64_t input_dim, int64_t input_stride,
    ValueT const *__restrict__ input, IndexT const *__restrict__ indices,
    int64_t const *__restrict__ table_ids,
    FlatTablesParams params,
    int64_t scalar_table_id) {
  int64_t const *__restrict__ table_ptrs = params.ptrs;
  int64_t const *__restrict__ table_value_dims = params.value_dims;
  int64_t const *__restrict__ table_emb_dims = params.emb_dims;
  const int64_t max_emb_dim = params.max_emb_dim;

  constexpr int kWarpSize = 32;
  constexpr int VecSize = 4;
  const int warp_num_per_block = blockDim.x / kWarpSize;
  const int warp_id_in_block = threadIdx.x / kWarpSize;
  const int lane_id = threadIdx.x % kWarpSize;

  auto copy_region_vec4 = [&](ValueT const *src, ValueT *dst, int64_t len) {
    Vec4T<ValueT> v;
    int64_t aligned = (len / VecSize) * VecSize;
    for (int i = 0; VecSize * (kWarpSize * i + lane_id) < aligned; ++i) {
      int idx4 = VecSize * (kWarpSize * i + lane_id);
      v.load(src + idx4);
      v.store(dst + idx4);
    }
    for (int64_t i = aligned + lane_id; i < len; i += kWarpSize) {
      dst[i] = src[i];
    }
  };

  for (int64_t emb_id = warp_num_per_block * blockIdx.x + warp_id_in_block;
       emb_id < batch; emb_id += gridDim.x * warp_num_per_block) {
    IndexT index = indices[emb_id];
    if (index < 0)
      continue;

    int64_t table_id = NumRegions == 0 ? scalar_table_id : table_ids[emb_id];
    int64_t vdim = table_value_dims[table_id];
    ValueT const *src_base = input + emb_id * input_stride;
    ValueT *dst_base = reinterpret_cast<ValueT *>(table_ptrs[table_id]) +
                       static_cast<int64_t>(index) * vdim;

    if constexpr (NumRegions == 0) {
      int64_t copy_len = vdim < input_dim ? vdim : input_dim;
      copy_region_vec4(src_base, dst_base, copy_len);
    } else {
      int64_t edim = table_emb_dims[table_id];
      copy_region_vec4(src_base, dst_base, edim);
      int64_t opt_dim = vdim - edim;
      if (opt_dim > 0) {
        copy_region_vec4(src_base + max_emb_dim, dst_base + edim, opt_dim);
      }
    }
  }
}

template <int NumRegions, typename IndexT, typename ValueT>
__global__ void store_to_flat_table_kernel(
    int64_t batch, int64_t input_dim, int64_t input_stride,
    ValueT const *__restrict__ input, IndexT const *__restrict__ indices,
    int64_t const *__restrict__ table_ids,
    FlatTablesParams params,
    int64_t scalar_table_id) {
  int64_t const *__restrict__ table_ptrs = params.ptrs;
  int64_t const *__restrict__ table_value_dims = params.value_dims;
  int64_t const *__restrict__ table_emb_dims = params.emb_dims;
  const int64_t max_emb_dim = params.max_emb_dim;

  for (int64_t emb_id = blockIdx.x; emb_id < batch; emb_id += gridDim.x) {
    IndexT index = indices[emb_id];
    if (index < 0)
      continue;

    int64_t table_id = NumRegions == 0 ? scalar_table_id : table_ids[emb_id];
    int64_t vdim = table_value_dims[table_id];
    ValueT const *src_base = input + emb_id * input_stride;
    ValueT *dst_base = reinterpret_cast<ValueT *>(table_ptrs[table_id]) +
                       static_cast<int64_t>(index) * vdim;

    if constexpr (NumRegions == 0) {
      int64_t copy_len = vdim < input_dim ? vdim : input_dim;
      for (int64_t i = threadIdx.x; i < copy_len; i += blockDim.x)
        dst_base[i] = src_base[i];
    } else {
      int64_t edim = table_emb_dims[table_id];
      for (int64_t i = threadIdx.x; i < edim; i += blockDim.x)
        dst_base[i] = src_base[i];
      int64_t opt_dim = vdim - edim;
      if (opt_dim > 0) {
        for (int64_t i = threadIdx.x; i < opt_dim; i += blockDim.x)
          dst_base[edim + i] = src_base[max_emb_dim + i];
      }
    }
  }
}

template <int NumRegions, bool PDL = false, bool ZeroMissing = false>
void load_from_flat_table_impl(
    const FlatTablesView &view, at::Tensor indices,
    int64_t const *table_ids_ptr, int64_t scalar_table_id, at::Tensor output,
    c10::optional<at::Tensor> entry_of_row = c10::nullopt,
    c10::optional<at::Tensor> out_row = c10::nullopt, int max_blocks = 0) {

  int64_t num_total =
      entry_of_row.has_value() ? entry_of_row->size(0) : indices.size(0);
  if (num_total == 0)
    return;

  TORCH_CHECK(output.dim() == 2, "output must be 2-D");
  TORCH_CHECK(output.size(0) == num_total, "output.size(0) must match ",
              entry_of_row.has_value() ? "entry_of_row" : "indices",
              ".size(0)");
  TORCH_CHECK(!entry_of_row.has_value() ||
                  (entry_of_row->is_cuda() && entry_of_row->is_contiguous() &&
                   entry_of_row->scalar_type() == at::kLong),
              "entry_of_row must be a contiguous CUDA int64 tensor");
  int64_t const *entry_of_row_ptr =
      entry_of_row.has_value() ? entry_of_row->data_ptr<int64_t>() : nullptr;
  TORCH_CHECK(!out_row.has_value() ||
                  (out_row->is_cuda() && out_row->is_contiguous() &&
                   out_row->scalar_type() == at::kInt &&
                   out_row->numel() == num_total),
              "out_row must be a contiguous CUDA int32 tensor of a row per "
              "output row");
  int32_t const *out_row_ptr =
      out_row.has_value() ? out_row->data_ptr<int32_t>() : nullptr;

  int64_t output_dim = output.size(1);
  int64_t output_stride = output.stride(0);
  const FlatTablesParams params = view.params();
  const bool all_dims_vec4 = view.all_dims_vec4();

  auto val_type = get_data_type(output);
  auto index_type = get_data_type(indices);

  auto &device_prop = DeviceProp::getDeviceProp();

  constexpr int kWarpSize = 32;
  const int BLOCK_SIZE_VEC = max_blocks ? 128 : 64;
  const int WARP_PER_BLOCK = BLOCK_SIZE_VEC / kWarpSize;
  constexpr int MULTIPLIER = 4;
  const int max_grid_size =
      device_prop.num_sms * (device_prop.max_thread_per_sm / BLOCK_SIZE_VEC);

  auto stream = at::cuda::getCurrentCUDAStream().stream();

  DISPATCH_VALUE_DATATYPE_FUNCTION(val_type, ValueType, [&] {
    DISPATCH_OFFSET_INT_TYPE(index_type, IndexType, [&] {
      auto launch = [&](auto kernel, int grid, int block) {
#if CUDART_VERSION >= 12000
        if constexpr (PDL) {
          cudaLaunchAttribute attr{};
          attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
          attr.val.programmaticStreamSerializationAllowed = 1;
          cudaLaunchConfig_t config{};
          config.gridDim = dim3(grid);
          config.blockDim = dim3(block);
          config.stream = stream;
          config.attrs = &attr;
          config.numAttrs = 1;
          C10_CUDA_CHECK(cudaLaunchKernelEx(&config, kernel, num_total, output_dim,
              output_stride, get_pointer<ValueType>(output), get_pointer<IndexType>(indices),
              table_ids_ptr, params, scalar_table_id, entry_of_row_ptr, out_row_ptr));
          return;
        }
#endif
        kernel<<<grid, block, 0, stream>>>(num_total, output_dim, output_stride,
            get_pointer<ValueType>(output), get_pointer<IndexType>(indices),
            table_ids_ptr, params, scalar_table_id, entry_of_row_ptr, out_row_ptr);
      };
      if (all_dims_vec4 && output_dim >= 4 && output_stride % 4 == 0 &&
          reinterpret_cast<uintptr_t>(output.data_ptr()) % (4 * sizeof(ValueType)) == 0) {
        int grid_size;
        if (max_blocks) {
          grid_size = std::min<int64_t>(max_blocks, (num_total - 1) / WARP_PER_BLOCK + 1);
        } else if (num_total / WARP_PER_BLOCK < max_grid_size) {
          grid_size = (num_total - 1) / WARP_PER_BLOCK + 1;
        } else if (num_total / WARP_PER_BLOCK > max_grid_size * MULTIPLIER) {
          grid_size = max_grid_size * MULTIPLIER;
        } else {
          grid_size = max_grid_size;
        }
        launch(load_from_flat_table_kernel_vec4<NumRegions, IndexType, ValueType, PDL, ZeroMissing>,
               grid_size, BLOCK_SIZE_VEC);
      } else {
        int block_size = output_dim < device_prop.max_thread_per_block
                             ? static_cast<int>(output_dim)
                             : device_prop.max_thread_per_block;
        if (block_size < 1)
          block_size = 1;
        launch(load_from_flat_table_kernel<NumRegions, IndexType, ValueType, PDL, ZeroMissing>,
               max_blocks ? std::min<int64_t>(num_total, max_blocks) : num_total,
               block_size);
      }
    });
  });
  DEMB_CUDA_KERNEL_LAUNCH_CHECK();
}

void load_from_flat_table_contiguous(const FlatTablesView &view,
                                     at::Tensor indices, int64_t table_id,
                                     at::Tensor output) {
  load_from_flat_table_impl<0>(view, indices, nullptr, table_id, output);
}

void load_from_flat_table_emb(const FlatTablesView &view, at::Tensor indices,
                              at::Tensor table_ids, at::Tensor output,
                              c10::optional<at::Tensor> entry_of_row,
                              c10::optional<at::Tensor> out_row, int max_blocks,
                              bool zero_missing = false) {
  TORCH_CHECK(max_blocks >= 0, "max_blocks must be nonnegative");
  auto *tids = get_pointer<int64_t>(table_ids);
  if (zero_missing) {
    load_from_flat_table_impl<1, false, true>(view, indices, tids, 0, output,
                                             entry_of_row, out_row, max_blocks);
  } else {
    load_from_flat_table_impl<1>(view, indices, tids, 0, output, entry_of_row,
                                out_row, max_blocks);
  }
}

void load_from_flat_table_value(const FlatTablesView &view, at::Tensor indices,
                                at::Tensor table_ids, at::Tensor output) {
  load_from_flat_table_impl<2>(view, indices, get_pointer<int64_t>(table_ids),
                               0, output);
}

template <int NumRegions>
void store_to_flat_table_impl(const FlatTablesView &view, at::Tensor indices,
                              int64_t const *table_ids_ptr,
                              int64_t scalar_table_id, at::Tensor input) {

  int64_t num_total = indices.size(0);
  if (num_total == 0)
    return;

  TORCH_CHECK(input.dim() == 2, "input must be 2-D");
  TORCH_CHECK(input.size(0) == num_total,
              "input.size(0) must match indices.size(0)");

  int64_t input_dim = input.size(1);
  int64_t input_stride = input.stride(0);
  const FlatTablesParams params = view.params();
  const bool all_dims_vec4 = view.all_dims_vec4();

  auto val_type = get_data_type(input);
  auto index_type = get_data_type(indices);

  auto &device_prop = DeviceProp::getDeviceProp();

  constexpr int kWarpSize = 32;
  constexpr int BLOCK_SIZE_VEC = 64;
  constexpr int WARP_PER_BLOCK = BLOCK_SIZE_VEC / kWarpSize;
  constexpr int MULTIPLIER = 4;
  const int max_grid_size =
      device_prop.num_sms * (device_prop.max_thread_per_sm / BLOCK_SIZE_VEC);

  auto stream = at::cuda::getCurrentCUDAStream().stream();

  DISPATCH_VALUE_DATATYPE_FUNCTION(val_type, ValueType, [&] {
    DISPATCH_OFFSET_INT_TYPE(index_type, IndexType, [&] {
      if (all_dims_vec4 && input_dim >= 4) {
        int grid_size;
        if (num_total / WARP_PER_BLOCK < max_grid_size) {
          grid_size = (num_total - 1) / WARP_PER_BLOCK + 1;
        } else if (num_total / WARP_PER_BLOCK > max_grid_size * MULTIPLIER) {
          grid_size = max_grid_size * MULTIPLIER;
        } else {
          grid_size = max_grid_size;
        }
        store_to_flat_table_kernel_vec4<NumRegions, IndexType, ValueType>
            <<<grid_size, BLOCK_SIZE_VEC, 0, stream>>>(
                num_total, input_dim, input_stride,
                get_pointer<ValueType>(input), get_pointer<IndexType>(indices),
                table_ids_ptr, params, scalar_table_id);
      } else {
        int block_size = input_dim < device_prop.max_thread_per_block
                             ? static_cast<int>(input_dim)
                             : device_prop.max_thread_per_block;
        if (block_size < 1)
          block_size = 1;
        store_to_flat_table_kernel<NumRegions, IndexType, ValueType>
            <<<static_cast<int>(num_total), block_size, 0, stream>>>(
                num_total, input_dim, input_stride,
                get_pointer<ValueType>(input), get_pointer<IndexType>(indices),
                table_ids_ptr, params, scalar_table_id);
      }
    });
  });
  DEMB_CUDA_KERNEL_LAUNCH_CHECK();
}

void store_to_flat_table_contiguous(const FlatTablesView &view,
                                    at::Tensor indices, int64_t table_id,
                                    at::Tensor input) {
  store_to_flat_table_impl<0>(view, indices, nullptr, table_id, input);
}

void store_to_flat_table_value(const FlatTablesView &view, at::Tensor indices,
                               at::Tensor table_ids, at::Tensor input) {
  store_to_flat_table_impl<2>(view, indices, get_pointer<int64_t>(table_ids),
                              0, input);
}


// One kernel moves the rows a prefetch must bring into the cache from storage
// and the rows it evicted back to storage.
//   read  i: storage[read_tid[i]][read_row[i]] -> cache[read_tid[i]][read_dst[i]]
//   write j: padded row j of write_values      -> storage[write_tid[j]][write_row[j]]
// A negative row skips the entry. The cache and storage rows of a table must have
// the same width (checked by the caller).
//
// The entries are put in one list ordered by the region of host memory
// their storage row lies in (reads before writes inside a region, the rest in no
// order): the copy between random rows of a large table waits for the translation
// of the page of each row, and neighbours in the list share pages, and in a region
// both directions of the link are busy together. A warp takes four entries at a
// time (see the kernel).
constexpr int64_t kDefaultExchangeRegionBytes = 4 * 1024;
constexpr int kExchangeIndexBits = 34;
constexpr uint64_t kExchangeRegionMask = ~0ull >> (kExchangeIndexBits + 1);

// Store full source and destination addresses in input order (reads, then
// writes). Zero addresses mark entries for the copy kernel to skip.
template <typename ValueT>
__global__ void build_exchange_addresses_and_sort_keys(
    int region_bits, int64_t num_read_entries, int64_t const *__restrict__ read_rows,
    int64_t const *__restrict__ read_tids, int64_t const *__restrict__ read_dst_rows,
    int64_t num_write_entries, int64_t const *__restrict__ write_rows,
    int64_t const *__restrict__ write_tids, ValueT const *__restrict__ write_values,
    int64_t write_stride, FlatTablesParams storage, FlatTablesParams cache,
    uint64_t *__restrict__ sort_keys, uint64_t *__restrict__ src_addr,
    uint64_t *__restrict__ dst_addr) {
  int64_t total = num_read_entries + num_write_entries;
  for (int64_t k = (int64_t)blockIdx.x * blockDim.x + threadIdx.x; k < total;
       k += (int64_t)gridDim.x * blockDim.x) {
    bool is_write = k >= num_read_entries;
    int64_t request_idx = is_write ? k - num_read_entries : k;
    int64_t row = is_write ? write_rows[request_idx] : read_rows[request_idx];
    uint64_t region = kExchangeRegionMask;  // skipped
    uint64_t src = 0, dst = 0;
    if (row >= 0) {
      int64_t tid = is_write ? write_tids[request_idx] : read_tids[request_idx];
      uint64_t host = (uint64_t)storage.ptrs[tid] +
                      (uint64_t)row * storage.value_dims[tid] * sizeof(ValueT);
      // Region aliases only affect sort order. The copy uses the full addresses.
      region = (host >> region_bits) & kExchangeRegionMask;
      if (is_write) {
        src = reinterpret_cast<uint64_t>(write_values + request_idx * write_stride);
        dst = host;
      } else {
        int64_t dst_row = read_dst_rows[request_idx];
        if (dst_row >= 0) {
          src = host;
          dst = (uint64_t)cache.ptrs[tid] +
                (uint64_t)dst_row * cache.value_dims[tid] * sizeof(ValueT);
        }
      }
    }
    sort_keys[k] = (((region << 1) | (is_write ? 1u : 0u)) << kExchangeIndexBits) |
                   (uint64_t)request_idx;
    src_addr[k] = src;
    dst_addr[k] = dst;
  }
}

// A warp takes kRowsInFlight entries at a time, loads all of them, and only then
// stores: more rows are in flight for each warp, which is what the translation of
// the host pages needs. Entries that do not fit the registers are copied one by
// one afterwards.
constexpr int kRowsInFlight = 4;
constexpr int kMaxStripes = 4;  // a row of up to 4 * 128 elements stays in registers

template <typename ValueT, bool PDL>
__global__ void exchange_flat_rows_kernel(int64_t total, int64_t num_read_entries,
                                          uint64_t const *__restrict__ sort_keys,
                                          uint64_t const *__restrict__ src_addr,
                                          uint64_t const *__restrict__ dst_addr,
                                          int64_t const *__restrict__ read_tids,
                                          int64_t const *__restrict__ write_tids,
                                          FlatTablesParams storage, bool vec4) {
#if CUDART_VERSION >= 12000 && __CUDA_ARCH__ >= 900
  if constexpr (PDL)
    cudaTriggerProgrammaticLaunchCompletion();
#endif
  constexpr int kWarpSize = 32;
  const int lane = threadIdx.x % kWarpSize;
  const int warp = threadIdx.x / kWarpSize;
  const int warps = blockDim.x / kWarpSize;

  auto copy = [&](ValueT const *src, ValueT *dst, int64_t len) {
    if (vec4) {
      Vec4T<ValueT> v;
      int64_t aligned = (len / 4) * 4;
      for (int i = 0; 4 * (kWarpSize * i + lane) < aligned; ++i) {
        int idx4 = 4 * (kWarpSize * i + lane);
        v.load(src + idx4);
        v.store(dst + idx4);
      }
      for (int64_t i = aligned + lane; i < len; i += kWarpSize)
        dst[i] = src[i];
    } else {
      for (int64_t i = lane; i < len; i += kWarpSize)
        dst[i] = src[i];
    }
  };

  for (int64_t base = (int64_t)blockIdx.x * warps * kRowsInFlight; base < total;
       base += (int64_t)gridDim.x * warps * kRowsInFlight) {
    ValueT const *src[kRowsInFlight];
    ValueT *dst[kRowsInFlight];
    int64_t len[kRowsInFlight], edim[kRowsInFlight];  // edim < 0: one region
    Vec4T<ValueT> payload[kRowsInFlight][kMaxStripes];
    bool staged[kRowsInFlight];
#pragma unroll
    for (int r = 0; r < kRowsInFlight; ++r) {
      staged[r] = false;
      src[r] = nullptr;
      dst[r] = nullptr;
      const int64_t k = base + (int64_t)r * warps + warp;
      if (k >= total)
        continue;
      uint64_t sort_key = sort_keys[k];
      int64_t request_idx = sort_key & ((1ull << kExchangeIndexBits) - 1);
      bool is_write = (sort_key >> kExchangeIndexBits) & 1;
      const int64_t address_idx =
          is_write ? num_read_entries + request_idx : request_idx;
      const uint64_t src_address = src_addr[address_idx];
      const uint64_t dst_address = dst_addr[address_idx];
      if (src_address == 0 || dst_address == 0)
        continue;
      const int64_t tid = is_write ? write_tids[request_idx] : read_tids[request_idx];
      const int64_t vdim = storage.value_dims[tid];
      src[r] = reinterpret_cast<ValueT const *>(src_address);
      dst[r] = reinterpret_cast<ValueT *>(dst_address);
      len[r] = vdim;
      edim[r] = is_write ? storage.emb_dims[tid] : -1;
    }
    // Load phase
#pragma unroll
    for (int r = 0; r < kRowsInFlight; ++r) {
      if (src[r] == nullptr)
        continue;
      const bool fits = vec4 && len[r] <= kMaxStripes * kWarpSize * 4 &&
                        (edim[r] < 0 || (edim[r] % 4 == 0 &&
                                         storage.max_emb_dim % 4 == 0));
      if (!fits)
        continue;
      staged[r] = true;
#pragma unroll
      for (int v = 0; v < kMaxStripes; ++v) {
        int64_t e = 4 * (kWarpSize * v + lane);
        if (e < len[r]) {
          int64_t src_offset =
              (edim[r] < 0 || e < edim[r]) ? e : storage.max_emb_dim + (e - edim[r]);
          payload[r][v].load(src[r] + src_offset);
        }
      }
    }
    // Store phase
#pragma unroll
    for (int r = 0; r < kRowsInFlight; ++r) {
      if (src[r] == nullptr)
        continue;
      if (staged[r]) {
#pragma unroll
        for (int v = 0; v < kMaxStripes; ++v) {
          int64_t e = 4 * (kWarpSize * v + lane);
          if (e < len[r])
            payload[r][v].store(dst[r] + e);
        }
      } else if (edim[r] < 0) {
        copy(src[r], dst[r], len[r]);
      } else {
        copy(src[r], dst[r], edim[r]);
        if (len[r] > edim[r])
          copy(src[r] + storage.max_emb_dim, dst[r] + edim[r],
               len[r] - edim[r]);
      }
    }
  }
}

std::function<void()> exchange_flat_table_rows(
    const FlatTablesView &storage_view, const FlatTablesView &cache_view,
    at::Tensor read_rows, at::Tensor read_tids, at::Tensor read_dst_rows,
    at::Tensor write_rows, at::Tensor write_tids, at::Tensor write_values,
    c10::optional<at::Tensor> seq_slots, c10::optional<at::Tensor> seq_tids,
    c10::optional<at::Tensor> seq_reverse, c10::optional<at::Tensor> seq_out,
    const std::vector<at::Tensor> &host_tables, int64_t region_bytes,
    bool defer_host_writeback, bool pdl_sequence, std::function<void()> prepare_sequence) {
  int64_t num_read_entries = read_rows.size(0);
  int64_t num_write_entries = write_rows.size(0);
  TORCH_CHECK(region_bytes > 0 && (region_bytes & (region_bytes - 1)) == 0,
              "exchange region_bytes must be a positive power of two");
  const int region_bits = __builtin_ctzll(static_cast<uint64_t>(region_bytes));
  if (num_read_entries == 0 && num_write_entries == 0 && !seq_out.has_value())
    return {};
  for (const at::Tensor *t : {&read_rows, &read_tids, &read_dst_rows,
                              &write_rows, &write_tids}) {
    TORCH_CHECK(t->device() == read_rows.device() && t->is_cuda() &&
                    t->dim() == 1 && t->is_contiguous() && t->scalar_type() == at::kLong,
                "exchange_flat_table_rows takes contiguous CUDA int64 indices");
  }
  TORCH_CHECK(read_tids.numel() == num_read_entries &&
                  read_dst_rows.numel() == num_read_entries &&
                  write_tids.numel() == num_write_entries,
              "exchange row and table index lengths differ");
  TORCH_CHECK(write_values.layout() == at::kStrided && write_values.dim() == 2 &&
                  write_values.device() == read_rows.device(),
              "write_values must be a strided 2-D tensor on the exchange device");
  TORCH_CHECK(write_values.size(0) == num_write_entries,
              "write_values has a row per written index");
  // The exchange uses write_values' element type for both directions.
  TORCH_CHECK(write_values.scalar_type() == storage_view.dtype() &&
                  write_values.scalar_type() == cache_view.dtype(),
              "write_values, storage and cache must have the same dtype");
  if (num_write_entries > 0) {
    TORCH_CHECK(write_values.stride(1) == 1,
                "write_values must have contiguous columns");
    TORCH_CHECK(write_values.size(1) >= storage_view.max_value_dim(),
                "write_values must have at least ", storage_view.max_value_dim(),
                " columns for padded embeddings and optimizer state");
  }
  const c10::cuda::CUDAGuard guard(read_rows.device());
  auto producer = at::cuda::getCurrentCUDAStream();
  auto stream = producer.stream();
  const int num_sms = at::cuda::getCurrentDeviceProperties()->multiProcessorCount;
  constexpr int kPdlGatherBlocks = 264;
  bool pdl = false;
#if CUDART_VERSION >= 12000
  pdl = pdl_sequence && seq_out && seq_out->numel() &&
        at::cuda::getCurrentDeviceProperties()->major >= 9;
#endif
  if (seq_out) {
    // Without a reverse map, gather one padded embedding per unique key.
    TORCH_CHECK(seq_slots && seq_tids &&
                    seq_out->scalar_type() == write_values.scalar_type() &&
                    seq_out->dim() == 2 && seq_out->stride(1) == 1,
                "invalid gather arguments");
    TORCH_CHECK(seq_slots->device() == read_rows.device() &&
                    seq_tids->device() == read_rows.device() &&
                    seq_out->device() == read_rows.device() &&
                    (!seq_reverse || seq_reverse->device() == read_rows.device()),
                "gather tensors must be on the exchange device");
    TORCH_CHECK(seq_slots->is_contiguous() && seq_tids->is_contiguous() &&
                    seq_slots->numel() == seq_tids->numel(),
                "gather slots and table IDs must have matching lengths");
    if (!pdl || (num_read_entries == 0 && num_write_entries == 0)) {
      if (prepare_sequence) prepare_sequence();
      load_from_flat_table_emb(cache_view, *seq_slots, *seq_tids, *seq_out,
                               seq_reverse, c10::nullopt, pdl ? kPdlGatherBlocks : 2 * num_sms);
    }
  }
  if (num_read_entries == 0 && num_write_entries == 0)
    return {};
  const auto destinations = writeback_destinations(host_tables, write_values,
      storage_view.num_tables(), storage_view.max_value_dim(), producer);
  const int64_t num_gpu_writes = destinations.empty() ? num_write_entries : 0;
  // A slice can have an aligned row stride but start at an unaligned element.
  const bool aligned_write_values =
      num_gpu_writes == 0 ||
      (write_values.stride(0) % 4 == 0 &&
       reinterpret_cast<uintptr_t>(write_values.data_ptr()) %
               (4 * write_values.element_size()) == 0);
  const bool vec4 = storage_view.all_dims_vec4() && cache_view.all_dims_vec4() &&
                    aligned_write_values;
  TORCH_CHECK(num_read_entries <= (int64_t{1} << kExchangeIndexBits) &&
                  num_gpu_writes <= (int64_t{1} << kExchangeIndexBits),
              "exchange input index exceeds the sort key's 34-bit field");
  const int64_t total = num_read_entries + num_gpu_writes;
  at::cuda::CUDAEvent victims_ready;
  auto finish_writeback = [&]() -> std::function<void()> {
    if (destinations.empty())
      return {};
    if (!defer_host_writeback) {
      writeback_host_rows(destinations, write_rows, write_tids, write_values,
                          victims_ready);
      return {};
    }
    // Preserve mapped tables as well as GPU source tensors until scatter finishes.
    return [destinations, host_tables, write_rows, write_tids, write_values,
            event = std::make_shared<at::cuda::CUDAEvent>(std::move(victims_ready))] {
      py::gil_scoped_release release;
      const c10::cuda::CUDAGuard guard(write_values.device());
      writeback_host_rows(destinations, write_rows, write_tids, write_values, *event);
    };
  };
  if (!destinations.empty()) {
    victims_ready.record(producer); // victim values and indices precede the D2H copies
    if (total == 0) {
      if (pdl) {
        if (prepare_sequence) prepare_sequence();
        load_from_flat_table_emb(cache_view, *seq_slots, *seq_tids, *seq_out,
                                 seq_reverse, c10::nullopt, kPdlGatherBlocks);
      }
      return finish_writeback();
    }
  }
  auto val_type = get_data_type(write_values);
  auto u64 = at::TensorOptions().dtype(at::kUInt64).device(read_rows.device());
  at::Tensor sort_keys = at::empty({total}, u64);
  at::Tensor sorted_keys = at::empty({total}, u64);
  auto *sort_keys_ptr = reinterpret_cast<uint64_t *>(sort_keys.data_ptr());
  auto *sorted_keys_ptr = reinterpret_cast<uint64_t *>(sorted_keys.data_ptr());
  DISPATCH_VALUE_DATATYPE_FUNCTION(val_type, ValueType, [&] {
    int key_grid = static_cast<int>(
        std::max<int64_t>(1, std::min<int64_t>((total + 255) / 256, 1024)));
    at::Tensor src_addr = at::empty({std::max<int64_t>(total, 1)}, u64);
    at::Tensor dst_addr = at::empty({std::max<int64_t>(total, 1)}, u64);
    build_exchange_addresses_and_sort_keys<ValueType><<<key_grid, 256, 0, stream>>>(
        region_bits, num_read_entries, get_pointer<int64_t>(read_rows),
        get_pointer<int64_t>(read_tids), get_pointer<int64_t>(read_dst_rows),
        num_gpu_writes, get_pointer<int64_t>(write_rows),
        get_pointer<int64_t>(write_tids), get_pointer<ValueType>(write_values),
        write_values.stride(0), storage_view.params(), cache_view.params(),
        sort_keys_ptr, reinterpret_cast<uint64_t *>(src_addr.data_ptr()),
        reinterpret_cast<uint64_t *>(dst_addr.data_ptr()));
    DEMB_CUDA_KERNEL_LAUNCH_CHECK();
    size_t temp_bytes = 0;
    cub::DeviceRadixSort::SortKeys(nullptr, temp_bytes, sort_keys_ptr, sorted_keys_ptr,
                                   total, kExchangeIndexBits, 64, stream);
    at::Tensor temp = at::empty(
        {static_cast<int64_t>(temp_bytes)},
        at::TensorOptions().dtype(at::kByte).device(read_rows.device()));
    cub::DeviceRadixSort::SortKeys(temp.data_ptr(), temp_bytes, sort_keys_ptr,
                                   sorted_keys_ptr, total, kExchangeIndexBits, 64,
                                   stream);
    // Half a block of four warps per SM, which keeps about 264 warps and so
    // about 1000 rows in flight. More of them and the pages of the host mapping
    // they touch no longer stay translated; fewer and the link is not kept busy
    // (measured on 132 SMs: 33 blocks 8.2 ms, 66 blocks 7.4, 132 blocks 7.7, 264
    // blocks 8.0).
    const int grid_limit = destinations.empty() ? num_sms / 2 : std::min(48, num_sms / 2);
    int grid = static_cast<int>(std::max<int64_t>(
        1, std::min<int64_t>((total + 15) / 16, grid_limit)));
    auto exchange = pdl ? exchange_flat_rows_kernel<ValueType, true>
                        : exchange_flat_rows_kernel<ValueType, false>;
    exchange<<<grid, 128, 0, stream>>>(
        total, num_read_entries, sorted_keys_ptr,
        reinterpret_cast<uint64_t const *>(src_addr.data_ptr()),
        reinterpret_cast<uint64_t const *>(dst_addr.data_ptr()),
        get_pointer<int64_t>(read_tids), get_pointer<int64_t>(write_tids),
        storage_view.params(), vec4);
  });
  DEMB_CUDA_KERNEL_LAUNCH_CHECK();
  if (pdl) {
    if (prepare_sequence) prepare_sequence();
    load_from_flat_table_impl<1, true>(cache_view, *seq_slots, seq_tids->data_ptr<int64_t>(),
                                       0, *seq_out, seq_reverse, c10::nullopt, kPdlGatherBlocks);
  }
  return finish_writeback();
}

template <typename IndexT, typename ValueT>
__global__ void select_insert_failed_values_kernel_vec4(
    int64_t batch, int64_t stride, ValueT const *__restrict__ in_v_ptr,
    ValueT *__restrict__ out_v_ptr, IndexT *__restrict__ indices) {

  constexpr int kWarpSize = 32;
  constexpr int VecSize = 4;
  const int warp_num_per_block = blockDim.x / kWarpSize;
  const int warp_id_in_block = threadIdx.x / kWarpSize;
  const int lane_id = threadIdx.x % kWarpSize;

  Vec4T<ValueT> emb;
  for (int64_t dst_idx = warp_num_per_block * blockIdx.x + warp_id_in_block;
       dst_idx < batch; dst_idx += gridDim.x * warp_num_per_block) {
    IndexT in_idx = indices[dst_idx];
    if (in_idx >= 0) {
      continue;
    }
    IndexT in_idx_pos = -in_idx - 1;
    ValueT *dst = out_v_ptr + dst_idx * stride;
    ValueT const *src = in_v_ptr + in_idx_pos * stride;

    for (int i = 0; VecSize * (kWarpSize * i + lane_id) < stride; ++i) {
      int idx4 = VecSize * (kWarpSize * i + lane_id);
      emb.load(src + idx4);
      emb.store(dst + idx4);
    }

    if (lane_id == 0) {
      indices[dst_idx] = -1;
    }
  }
}

template <typename IndexT, typename ValueT>
__global__ void select_insert_failed_values_kernel(
    int64_t batch, int64_t stride, ValueT const *__restrict__ in_v_ptr,
    ValueT *__restrict__ out_v_ptr, IndexT *__restrict__ indices) {

  for (int64_t dst_idx = blockIdx.x; dst_idx < batch; dst_idx += gridDim.x) {

    IndexT in_idx = indices[dst_idx];
    if (in_idx >= 0) {
      continue;
    }
    IndexT in_idx_pos = -in_idx - 1;
    ValueT *dst = out_v_ptr + dst_idx * stride;
    ValueT const *src = in_v_ptr + in_idx_pos * stride;

    for (int i = threadIdx.x; i < stride; i += blockDim.x) {
      dst[i] = src[i];
    }

    if (threadIdx.x == 0) {
      indices[dst_idx] = -1;
    }
  }
}

void select_insert_failed_values(at::Tensor indices, at::Tensor input_values,
                                 at::Tensor evictd_values) {
  int64_t num_total = indices.numel();
  if (num_total == 0) {
    return;
  }

  int64_t dim = input_values.size(1);

  auto val_type = get_data_type(input_values);
  auto index_type = get_data_type(indices);

  constexpr int kWarpSize = 32;
  constexpr int MULTIPLIER = 4;
  constexpr int BLOCK_SIZE_VEC = 64;
  constexpr int WARP_PER_BLOCK = BLOCK_SIZE_VEC / kWarpSize;
  auto &device_prop = DeviceProp::getDeviceProp();
  const int max_grid_size =
      device_prop.num_sms * (device_prop.max_thread_per_sm / BLOCK_SIZE_VEC);

  int grid_size = 0;
  if (num_total / WARP_PER_BLOCK < max_grid_size) {
    grid_size = (num_total - 1) / WARP_PER_BLOCK + 1;
  } else if (num_total / WARP_PER_BLOCK > max_grid_size * MULTIPLIER) {
    grid_size = max_grid_size * MULTIPLIER;
  } else {
    grid_size = max_grid_size;
  }

  auto stream = at::cuda::getCurrentCUDAStream().stream();

  DISPATCH_VALUE_DATATYPE_FUNCTION(val_type, ValueType, [&] {
    DISPATCH_OFFSET_INT_TYPE(index_type, IndexType, [&] {
      auto in_v_ptr = get_pointer<ValueType>(input_values);
      auto out_v_ptr = get_pointer<ValueType>(evictd_values);
      auto index_ptr = get_pointer<IndexType>(indices);

      if (dim % 4 == 0) {
        select_insert_failed_values_kernel_vec4<IndexType, ValueType>
            <<<grid_size, BLOCK_SIZE_VEC, 0, stream>>>(num_total, dim, in_v_ptr,
                                                       out_v_ptr, index_ptr);
      } else {
        int block_size = dim < device_prop.max_thread_per_block
                             ? dim
                             : device_prop.max_thread_per_block;
        int grid_size = num_total;
        select_insert_failed_values_kernel<IndexType, ValueType>
            <<<grid_size, block_size, 0, stream>>>(num_total, dim, in_v_ptr,
                                                   out_v_ptr, index_ptr);
      }
    });
  });
  DEMB_CUDA_KERNEL_LAUNCH_CHECK();
}

// PYTHON WARP
void bind_dyn_emb_op(py::module &m) {

  py::enum_<dyn_emb::DataType>(m, "DynamicEmbDataType")
      .value("Float32", dyn_emb::DataType::Float32)
      .value("BFloat16", dyn_emb::DataType::BFloat16)
      .value("Float16", dyn_emb::DataType::Float16)
      .value("Float8", dyn_emb::DataType::Float8)
      .value("Int64", dyn_emb::DataType::Int64)
      .value("UInt64", dyn_emb::DataType::UInt64)
      .value("Int32", dyn_emb::DataType::Int32)
      .value("UInt32", dyn_emb::DataType::UInt32)
      .value("Size_t", dyn_emb::DataType::Size_t)
      .export_values();

  py::enum_<dyn_emb::EvictStrategy>(m, "EvictStrategy")
      .value("KLru", dyn_emb::EvictStrategy::kLru)
      .value("KLfu", dyn_emb::EvictStrategy::kLfu)
      .value("KEpochLru", dyn_emb::EvictStrategy::kEpochLru)
      .value("KEpochLfu", dyn_emb::EvictStrategy::kEpochLfu)
      .value("KCustomized", dyn_emb::EvictStrategy::kCustomized)
      .export_values();

  // Single source of truth for the pooling mode: DynamicEmbPoolingMode on the
  // Python side takes its values from here, the same way
  // DynamicEmbEvictStrategy does for EvictStrategy.  Python imports it under
  // the alias BagPoolingMode, since fbgemm already exports a PoolingMode.
  // Single source of truth for the key -> rank rule's numbering: the codes in
  // dynamicemb/input_dist.py are read from here, so the kernel and the host
  // cannot drift apart on what a 1 or a 2 means.
  py::enum_<dyn_emb::DistType>(m, "DistType")
      .value("KBlock", dyn_emb::DistType::kBlock)
      .value("KCyclic", dyn_emb::DistType::kCyclic)
      .value("KHashedCyclic", dyn_emb::DistType::kHashedCyclic)
      .value("KHashedBucket", dyn_emb::DistType::kHashedBucket)
      .export_values();

  py::enum_<dyn_emb::PoolingMode>(m, "PoolingMode")
      .value("KSum", dyn_emb::PoolingMode::kSum)
      .value("KMean", dyn_emb::PoolingMode::kMean)
      .value("KNone", dyn_emb::PoolingMode::kNone)
      .export_values();
  // Keep plain ints working at the boundary so existing callers -- and
  // DynamicEmbPoolingMode, which is an IntEnum -- can be passed straight through.
  py::implicitly_convertible<py::int_, dyn_emb::PoolingMode>();

  // Single source of truth for the bound of the hierarchical dist's
  // capacities (kMaxEntries): dynamicemb_config.py checks
  // output_dist_capacity against it. Bound here, in every build, since the
  // dist's own bindings (bind.cu) are built only with NCCL >= 2.30.7.
  m.def(
      "hier_output_dist_max_capacity",
      []() { return dyn_emb::hier_output_dist::kMaxEntries; },
      "Every capacity of the hierarchical dist stays below this many entries");

  m.def("reduce_grads", &reduce_grads, "reduce grads",
        py::arg("inverse_index"), py::arg("grads"), py::arg("num_unique"),
        py::arg("batch_size"), py::arg("out_dim"),
        py::arg("offsets") = py::none(), py::arg("D_offsets") = py::none(),
        py::arg("pooling_mode") = dyn_emb::PoolingMode::kNone,
        py::arg("total_D") = 0, py::arg("weights") = py::none(),
        py::arg("feature_dims_vec4") = false, py::arg("grad_rows") = py::none());

  m.def("gather_embedding", &gather_embedding,
        "Gather embedding based on index; output row out_row[i] (int32) takes "
        "index[i] if out_row is given.",
        py::arg("input"), py::arg("output"), py::arg("index"),
        py::arg("out_row") = py::none());

  m.def("gather_embedding_pooled", &gather_embedding_pooled,
        "Gather embedding with pooling (SUM/MEAN) based on the dedup inverse "
        "index and offsets.",
        py::arg("input"), py::arg("output"), py::arg("inverse_index"),
        py::arg("offsets"), py::arg("pooling_mode"), py::arg("total_D"),
        py::arg("batch_size"), py::arg("D_offsets") = py::none(),
        py::arg("max_D") = 0, py::arg("weights") = py::none(),
        py::arg("feature_dims_vec4") = false);

  m.def("load_from_flat_table_contiguous", &load_from_flat_table_contiguous,
        "Load from flat table: contiguous copy (NumRegions=0, single-table "
        "dump/load).",
        py::arg("view"), py::arg("indices"), py::arg("table_id"),
        py::arg("output"));

  m.def("load_from_flat_table_emb", &load_from_flat_table_emb,
        "Load from flat table: emb-only copy (NumRegions=1, EMBEDDING mode); "
        "output row i takes entry entry_of_row[i] of indices and table_ids if "
        "entry_of_row is given, and lies at row out_row[i] (int32) of output "
        "if out_row is given. Negative indices skip the destination unless "
        "zero_missing is set.",
        py::arg("view"), py::arg("indices"), py::arg("table_ids"),
        py::arg("output"), py::arg("entry_of_row") = py::none(),
        py::arg("out_row") = py::none(), py::arg("max_blocks") = 0,
        py::arg("zero_missing") = false);

  m.def("load_from_flat_table_value", &load_from_flat_table_value,
        "Load from flat table: 2-region copy (NumRegions=2, VALUE mode).",
        py::arg("view"), py::arg("indices"), py::arg("table_ids"),
        py::arg("output"));

  m.def("store_to_flat_table_contiguous", &store_to_flat_table_contiguous,
        "Store to flat table: contiguous copy (NumRegions=0, single-table "
        "dump/load).",
        py::arg("view"), py::arg("indices"), py::arg("table_id"),
        py::arg("input"));

  m.def("store_to_flat_table_value", &store_to_flat_table_value,
        "Store to flat table: 2-region copy (NumRegions=2, VALUE mode).",
        py::arg("view"), py::arg("indices"), py::arg("table_ids"),
        py::arg("input"));

  m.def("exchange_flat_table_rows", &exchange_flat_table_rows,
        "Read storage rows into cache rows and write padded rows "
        "back to storage rows (negative rows are skipped).",
        py::arg("storage_view"), py::arg("cache_view"), py::arg("read_rows"),
        py::arg("read_tids"), py::arg("read_dst_rows"), py::arg("write_rows"),
        py::arg("write_tids"), py::arg("write_values"),
        py::arg("seq_slots") = py::none(), py::arg("seq_tids") = py::none(),
        py::arg("seq_reverse") = py::none(), py::arg("seq_out") = py::none(),
        py::arg("host_tables") = std::vector<at::Tensor>{},
        py::arg("region_bytes") = kDefaultExchangeRegionBytes,
        py::arg("defer_host_writeback") = false, py::arg("pdl_sequence") = false,
        py::arg("prepare_sequence") = py::none());

  m.def("select_insert_failed_values", &select_insert_failed_values,
        "select_insert_failed_values", py::arg("indices"),
        py::arg("input_values"), py::arg("evicted_values"));
}
