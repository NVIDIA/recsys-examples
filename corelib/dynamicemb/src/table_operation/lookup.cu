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

#include "bucket_sorted_lookup.cuh"
#include "kernels.cuh"
#include "table.cuh"

namespace dyn_emb {

void table_lookup_single_score(
    at::Tensor table_storage, at::Tensor table_bucket_offsets,
    int64_t bucket_capacity, at::Tensor keys, at::Tensor table_ids,
    std::optional<at::Tensor> score_input, ScorePolicyType policy_type,
    at::Tensor score_output, at::Tensor founds, at::Tensor indices,
    int64_t num_scores, int64_t const *global_caps_ptr,
    bool sorted_lookup) {

  auto key_type = get_data_type(keys);

  ScoreType *score_input_ptr = nullptr;
  at::Tensor score_input_tensor;
  if (score_input.has_value() && score_input.value().defined()) {
    at::Tensor in = score_input.value();
    if (in.scalar_type() == torch::kUInt64) {
      score_input_ptr = get_pointer<ScoreType>(score_input);
    } else {
      score_input_tensor = in.view(torch::kUInt64);
      score_input_ptr = score_input_tensor.data_ptr<ScoreType>();
    }
  }

  auto score_output_ptr = score_output.data_ptr<int64_t>();
  auto indices_ptr = indices.data_ptr<IndexType>();
  auto founds_ptr = founds.data_ptr<bool>();
  auto table_ids_ptr = table_ids.data_ptr<int64_t>();
  auto table_bucket_offsets_ptr = table_bucket_offsets.data_ptr<int64_t>();

  auto stream = at::cuda::getCurrentCUDAStream().stream();

  int64_t num_total = keys.size(0);

  constexpr int BLOCK_SIZE = 256;

  DISPATCH_KEY_TYPE(key_type, KeyType, [&] {
    auto keys_ptr = get_pointer<KeyType>(keys);

    int64_t total_size =
        sizeof(KeyType) + sizeof(DigestType) + num_scores * sizeof(ScoreType);
    int64_t bucket_bytes = bucket_capacity * total_size;
    int64_t num_buckets =
        table_storage.numel() * table_storage.element_size() / bucket_bytes;

    using Bucket = LinearBucket<KeyType>;
    using Table = LinearBucketTable<Bucket>;

    auto table = Table(reinterpret_cast<uint8_t *>(table_storage.data_ptr()),
                       num_buckets, bucket_capacity, num_scores,
                       global_caps_ptr);

    DISPATCH_SCORE_POLICY(policy_type, PolicyTypeV, [&] {
      Table no_overflow;
      if (bucket_sorted_lookup::launch_sorted_lookup<Table, PolicyTypeV, false>(
              table, table_bucket_offsets_ptr, keys_ptr, table_ids_ptr,
              num_total, founds_ptr, indices_ptr, score_input_ptr,
              score_output_ptr, no_overflow, nullptr, sorted_lookup, stream))
        return;
      table_lookup_kernel<Table, 1, PolicyTypeV, false>
          <<<(num_total + BLOCK_SIZE - 1) / BLOCK_SIZE, BLOCK_SIZE, 0,
             stream>>>(table, table_bucket_offsets_ptr, num_total, keys_ptr,
                       table_ids_ptr, founds_ptr, indices_ptr, score_input_ptr,
                       score_output_ptr, Table(), nullptr);
    });
  });
  DEMB_CUDA_KERNEL_LAUNCH_CHECK();
}

static void table_lookup_with_overflow_single_score(
    at::Tensor table_storage, at::Tensor table_bucket_offsets,
    int64_t bucket_capacity, at::Tensor keys, at::Tensor table_ids,
    std::optional<at::Tensor> score_input, ScorePolicyType policy_type,
    at::Tensor score_output, at::Tensor founds, at::Tensor indices,
    at::Tensor ovf_storage, int64_t ovf_bucket_capacity,
    at::Tensor ovf_output_offsets, int64_t num_scores,
    int64_t const *global_caps_ptr,
    bool sorted_lookup, const std::optional<at::Tensor> &pin_counter) {

  auto key_type = get_data_type(keys);

  ScoreType *score_input_ptr = nullptr;
  at::Tensor score_input_tensor;
  if (score_input.has_value() && score_input.value().defined()) {
    at::Tensor in = score_input.value();
    if (in.scalar_type() == torch::kUInt64) {
      score_input_ptr = get_pointer<ScoreType>(score_input);
    } else {
      score_input_tensor = in.view(torch::kUInt64);
      score_input_ptr = score_input_tensor.data_ptr<ScoreType>();
    }
  }

  auto score_output_ptr = score_output.data_ptr<int64_t>();
  auto indices_ptr = indices.data_ptr<IndexType>();
  auto founds_ptr = founds.data_ptr<bool>();
  auto table_ids_ptr = table_ids.data_ptr<int64_t>();
  auto table_bucket_offsets_ptr = table_bucket_offsets.data_ptr<int64_t>();
  auto ovf_output_offsets_ptr = ovf_output_offsets.data_ptr<int64_t>();

  auto stream = at::cuda::getCurrentCUDAStream().stream();

  int64_t num_total = keys.size(0);

  constexpr int BLOCK_SIZE = 256;

  DISPATCH_KEY_TYPE(key_type, KeyType, [&] {
    auto keys_ptr = get_pointer<KeyType>(keys);

    int64_t total_size =
        sizeof(KeyType) + sizeof(DigestType) + num_scores * sizeof(ScoreType);
    int64_t bucket_bytes = bucket_capacity * total_size;
    int64_t num_buckets =
        table_storage.numel() * table_storage.element_size() / bucket_bytes;

    using Bucket = LinearBucket<KeyType>;
    using Table = LinearBucketTable<Bucket>;

    auto table = Table(reinterpret_cast<uint8_t *>(table_storage.data_ptr()),
                       num_buckets, bucket_capacity, num_scores,
                       global_caps_ptr);

    int64_t ovf_bucket_bytes = ovf_bucket_capacity * total_size;
    int64_t ovf_num_buckets =
        ovf_storage.numel() * ovf_storage.element_size() / ovf_bucket_bytes;

    auto ovf_table = Table(reinterpret_cast<uint8_t *>(ovf_storage.data_ptr()),
                           ovf_num_buckets, ovf_bucket_capacity, num_scores);

    int32_t *pins = nullptr;
    if (pin_counter) {
      const auto &counter = *pin_counter;
      const int64_t slots = num_buckets * bucket_capacity +
                            ovf_num_buckets * ovf_bucket_capacity;
      TORCH_CHECK(counter.device() == keys.device() && counter.is_contiguous() &&
                      counter.dim() == 1 && counter.numel() == slots,
                  "Expected one pin counter per main and overflow slot on the lookup device");
      pins = counter.data_ptr<int32_t>();
    }
    DISPATCH_SCORE_POLICY(policy_type, PolicyTypeV, [&] {
      if (bucket_sorted_lookup::launch_sorted_lookup<Table, PolicyTypeV, true>(
              table, table_bucket_offsets_ptr, keys_ptr, table_ids_ptr,
              num_total, founds_ptr, indices_ptr, score_input_ptr,
              score_output_ptr, ovf_table, ovf_output_offsets_ptr, sorted_lookup,
              stream, pins))
        return;
      table_lookup_kernel<Table, 1, PolicyTypeV, true>
          <<<(num_total + BLOCK_SIZE - 1) / BLOCK_SIZE, BLOCK_SIZE, 0,
             stream>>>(table, table_bucket_offsets_ptr, num_total, keys_ptr,
                       table_ids_ptr, founds_ptr, indices_ptr, score_input_ptr,
                       score_output_ptr, ovf_table, ovf_output_offsets_ptr,
                       pins);
    });
  });
  DEMB_CUDA_KERNEL_LAUNCH_CHECK();
}

std::tuple<at::Tensor, at::Tensor, at::Tensor>
table_lookup(at::Tensor table_storage, at::Tensor table_bucket_offsets,
             int64_t bucket_capacity, at::Tensor keys, at::Tensor table_ids,
             std::optional<at::Tensor> score_input, ScorePolicyType policy_type,
             std::optional<at::Tensor> ovf_storage, int64_t ovf_bucket_capacity,
             std::optional<at::Tensor> ovf_output_offsets, int64_t num_scores,
             std::optional<at::Tensor> table_global_capacities,
             bool sorted_lookup, std::optional<at::Tensor> pin_counter) {

  int64_t num_total = keys.size(0);
  if (num_total == 0) {
    at::Tensor score_output =
        torch::empty({0}, keys.options().dtype(torch::kInt64));
    at::Tensor founds = torch::empty({0}, keys.options().dtype(torch::kBool));
    at::Tensor indices = torch::empty({0}, keys.options().dtype(torch::kInt64));
    return std::make_tuple(score_output, founds, indices);
  }

  at::Tensor score_output =
      torch::empty({num_total}, keys.options().dtype(torch::kInt64));
  at::Tensor founds =
      torch::empty({num_total}, keys.options().dtype(torch::kBool));
  at::Tensor indices =
      torch::empty({num_total}, keys.options().dtype(torch::kInt64));

  bool use_overflow = ovf_storage.has_value() && ovf_storage.value().defined();
  auto global_caps_ptr =
      global_capacities_ptr(table_global_capacities, table_bucket_offsets);

  TORCH_CHECK(!pin_counter || use_overflow, "Pinning requires a table with overflow");
  if (use_overflow) {
    table_lookup_with_overflow_single_score(
        table_storage, table_bucket_offsets, bucket_capacity, keys, table_ids,
        score_input, policy_type, score_output, founds, indices,
        ovf_storage.value(), ovf_bucket_capacity, ovf_output_offsets.value(),
        num_scores, global_caps_ptr, sorted_lookup, pin_counter);
  } else {
    table_lookup_single_score(table_storage, table_bucket_offsets,
                              bucket_capacity, keys, table_ids, score_input,
                              policy_type, score_output, founds, indices,
                              num_scores, global_caps_ptr, sorted_lookup);
  }

  return std::make_tuple(score_output, founds, indices);
}

} // namespace dyn_emb
