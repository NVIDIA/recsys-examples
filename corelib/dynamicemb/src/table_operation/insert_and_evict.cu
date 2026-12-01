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

#include "jit/jit_link.h"
#include "bucket_sorted_evict.cuh"
#include "kernels.cuh"
#include "ranked_victims.cuh"
#include "table.cuh"
#include <cstdlib>
#include <string>
#include <thrust/iterator/counting_iterator.h>
#include <type_traits>

namespace dyn_emb {

// Converts per-table slot_indices (and optional table_ids) to flat counter
// index inside the kernel and adds delta. Atomic: within one launch the slots
// come from unique keys, but launches on different streams can overlap on the
// same slot -- under TorchRec's prefetch pipeline the prefetch of batch i+1
// pins (prefetch stream) while the backward of batch i unpins (default
// stream), with nothing ordering the two, and a key in both batches would
// otherwise lose one of the updates.
__global__ void update_counter_with_layout_kernel(
    int32_t *__restrict__ counter, int64_t total_capacity,
    int64_t const *__restrict__ slot_indices, int64_t n, int32_t delta,
    int64_t const *__restrict__ table_ids,
    int64_t const *__restrict__ table_bucket_offsets, int64_t bucket_capacity,
    int64_t main_capacity, int64_t const *__restrict__ overflow_output_offsets,
    int64_t overflow_bucket_capacity, int64_t num_tables) {
  int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= n)
    return;
  int64_t slot = slot_indices[i];
  if (slot < 0)
    return;
  int64_t tid = (table_ids != nullptr) ? table_ids[i] : 0;
  int64_t flat = -1;
  if (overflow_output_offsets != nullptr) {
    int64_t per_table_cap = overflow_output_offsets[tid];
    if (slot < per_table_cap) {
      flat = table_bucket_offsets[tid] * bucket_capacity + slot;
    } else {
      flat = main_capacity + tid * overflow_bucket_capacity +
             (slot - per_table_cap);
    }
  } else {
    if (table_bucket_offsets != nullptr && num_tables > 1) {
      flat = table_bucket_offsets[tid] * bucket_capacity + slot;
    } else {
      flat = slot;
    }
  }
  if (flat >= 0 && flat < total_capacity) {
    atomicAdd(&counter[flat], delta);
  }
}

template <typename Table, ScorePolicyType PolicyTypeV, bool OutputScoreV,
          int CompactTileSize, bool EnableOverflowV = false,
          bool ReportRefusedV = false>
void launch_table_insert_and_evict_kernel(
    Table table, int64_t *table_bucket_offsets_ptr, int *bucket_sizes_ptr,
    int64_t num_total, typename Table::KeyType *keys_ptr,
    int64_t *table_ids_ptr, InsertResult *insert_results_ptr,
    IndexType *indices_ptr, ScoreType *score_input_ptr,
    int64_t *score_output_ptr, typename Table::KeyType **table_key_slots_ptr,
    CounterType *evict_counter_ptr, typename Table::KeyType *evicted_keys_ptr,
    int64_t *evicted_scores_ptr, IndexType *evicted_indices_ptr,
    int64_t *evicted_table_ids_ptr, int32_t *counter_ptr, cudaStream_t stream,
    Table ovf_table = Table(), int *ovf_bucket_sizes_ptr = nullptr,
    int32_t *ovf_counter_ptr = nullptr,
    int64_t *ovf_output_offsets_ptr = nullptr, int64_t score_fn_key = 0,
    int64_t *refused_ptr = nullptr) {
  constexpr int BLOCK_SIZE = 256;

  if constexpr (PolicyTypeV == ScorePolicyType::LruLfu) {
    // The cache ranks by timestamp, so it never takes this path.
    TORCH_CHECK(!ReportRefusedV,
                "table_insert_and_evict: the LruLfu insert does not report "
                "the keys it refuses");
    // LruLfu (num_scores == 2) routes eviction through the driver-launched cubin
    // (default Lex cubin when score_fn_key == 0, else the nvJitLink-linked custom
    // cubin). The scan/insert/overflow logic is the shared insert_and_evict_body;
    // only victim selection differs (see §11 in the design doc). The surrounding
    // unlock kernel stays AoT.
    EvictParams p{};
    p.table_storage = table.storage_;
    p.num_buckets = table.num_buckets_;
    p.bucket_capacity = table.bucket_capacity_;
    p.num_scores = table.num_scores_;
    p.table_bucket_offsets = table_bucket_offsets_ptr;
    p.table_global_capacities = table.global_capacities_;
    p.bucket_sizes = bucket_sizes_ptr;
    p.batch = num_total;
    p.input_keys = reinterpret_cast<const int64_t *>(keys_ptr);
    p.table_ids = table_ids_ptr;
    p.insert_results = reinterpret_cast<uint8_t *>(insert_results_ptr);
    p.indices = indices_ptr;
    p.score_input = score_input_ptr;
    p.score_output = OutputScoreV ? score_output_ptr : nullptr;
    p.table_key_slots = reinterpret_cast<int64_t **>(table_key_slots_ptr);
    p.evicted_counter = evict_counter_ptr;
    p.evicted_keys = reinterpret_cast<int64_t *>(evicted_keys_ptr);
    p.evicted_scores = evicted_scores_ptr;
    p.evicted_indices = evicted_indices_ptr;
    p.evicted_table_ids = evicted_table_ids_ptr;
    p.counter = counter_ptr;
    p.ovf_storage = ovf_table.storage_;
    p.ovf_num_buckets = ovf_table.num_buckets_;
    p.ovf_bucket_capacity = ovf_table.bucket_capacity_;
    p.ovf_bucket_sizes = ovf_bucket_sizes_ptr;
    p.ovf_counter = ovf_counter_ptr;
    p.ovf_output_offsets = ovf_output_offsets_ptr;
    CUfunction fn = demb_get_evict_fn(score_fn_key, EnableOverflowV);
    demb_launch_evict(fn, p, num_total, stream);
  } else {
    using KernelTraits =
        InsertKernelTraits<BLOCK_SIZE, 1, 1, CompactTileSize, 8, PolicyTypeV,
                           OutputScoreV, EnableOverflowV, ReportRefusedV>;
    const int grid = (num_total + BLOCK_SIZE - 1) / BLOCK_SIZE;
    // EXPERIMENT: DYNAMICEMB_CACHE_EVICT_IMPL = scan | ranked (default) |
    // sorted picks the implementation to compare, to be removed.
    const char *impl_env = std::getenv("DYNAMICEMB_CACHE_EVICT_IMPL");
    const std::string impl = impl_env ? impl_env : "ranked";
    const bool big_batch = ranked_victims::use_ranked_victims(
        num_total, table.num_buckets_, table.bucket_capacity_,
        table.num_scores_, counter_ptr != nullptr);
    int index_bits = 0, bucket_bits = 0;
    // The sorted implementation ranks only the buckets the batch has keys for,
    // so it has no use for the batch-against-cache conditions.
    const bool sorted_impl = impl == "sorted" || impl == "sorted_thread";
    if (sorted_impl && num_total > 0 &&
        ranked_victims::can_rank_victims(table.bucket_capacity_,
                                         table.num_scores_,
                                         counter_ptr != nullptr) &&
        bucket_sorted_evict::can_pack(num_total, table.num_buckets_,
                                      index_bits, bucket_bits)) {
      // Sort the batch by bucket, rank each bucket's victims for as many keys
      // as it has, and let the inserts take them. "sorted" gives a warp each
      // chunk of up to 32 keys of a bucket, "sorted_thread" a thread each key.
      const auto device = at::TensorOptions().device(at::kCUDA);
      const int64_t buckets = table.num_buckets_;
      const int64_t max_runs = std::min<int64_t>(num_total, buckets + 1);
      // A chunk starts a run or follows 32 keys of a run.
      const int64_t max_chunks =
          std::min<int64_t>(num_total, max_runs + num_total / 32);
      auto packed = at::empty({num_total}, device.dtype(at::kLong));
      auto sorted = at::empty({num_total}, device.dtype(at::kLong));
      auto run_starts = at::empty({max_runs}, device.dtype(at::kInt));
      auto num_runs = at::empty({1}, device.dtype(at::kInt));
      // One entry more for the keys that have no bucket.
      auto bucket_start = at::empty({buckets + 1}, device.dtype(at::kInt));
      auto bucket_keys = at::empty({buckets + 1}, device.dtype(at::kInt));
      auto tickets = at::zeros({buckets}, device.dtype(at::kLong));
      auto victim_slots = at::empty({num_total}, device.dtype(at::kInt));
      auto victim_scores = at::empty({num_total}, device.dtype(at::kLong));
      auto chunk_starts = at::empty({max_chunks}, device.dtype(at::kInt));
      auto num_chunks = at::empty({1}, device.dtype(at::kInt));
      auto *packed_ptr = reinterpret_cast<uint64_t *>(packed.data_ptr());
      auto *sorted_ptr = reinterpret_cast<uint64_t *>(sorted.data_ptr());
      auto *scores_ptr = reinterpret_cast<ScoreType *>(victim_scores.data_ptr());
      bucket_sorted_evict::pack_keys_by_bucket<Table>
          <<<grid, BLOCK_SIZE, 0, stream>>>(table, table_bucket_offsets_ptr,
                                            num_total, keys_ptr, table_ids_ptr,
                                            index_bits, packed_ptr);

      const bucket_sorted_evict::StartsRun starts_run{sorted_ptr, index_bits};
      const bucket_sorted_evict::StartsChunk starts_chunk{
          sorted_ptr, index_bits, bucket_start.data_ptr<int>()};
      const auto positions = thrust::make_counting_iterator<int64_t>(0);
      size_t sort_bytes = 0, runs_bytes = 0, chunks_bytes = 0;
      cub::DeviceRadixSort::SortKeys(nullptr, sort_bytes, packed_ptr,
                                     sorted_ptr, num_total, index_bits,
                                     index_bits + bucket_bits, stream);
      cub::DeviceSelect::If(nullptr, runs_bytes, positions,
                            run_starts.data_ptr<int>(),
                            num_runs.data_ptr<int>(), num_total, starts_run,
                            stream);
      cub::DeviceSelect::If(nullptr, chunks_bytes, positions,
                            chunk_starts.data_ptr<int>(),
                            num_chunks.data_ptr<int>(), num_total,
                            starts_chunk, stream);
      auto temp = at::empty(
          {static_cast<int64_t>(std::max({sort_bytes, runs_bytes, chunks_bytes}))},
          device.dtype(at::kByte));
      size_t bytes = sort_bytes;
      cub::DeviceRadixSort::SortKeys(temp.data_ptr(), bytes, packed_ptr,
                                     sorted_ptr, num_total, index_bits,
                                     index_bits + bucket_bits, stream);
      bytes = runs_bytes;
      cub::DeviceSelect::If(temp.data_ptr(), bytes, positions,
                            run_starts.data_ptr<int>(),
                            num_runs.data_ptr<int>(), num_total, starts_run,
                            stream);

      bucket_sorted_evict::describe_runs<<<(max_runs + BLOCK_SIZE - 1) /
                                               BLOCK_SIZE,
                                           BLOCK_SIZE, 0, stream>>>(
          sorted_ptr, index_bits, num_total, run_starts.data_ptr<int>(),
          num_runs.data_ptr<int>(), bucket_start.data_ptr<int>(),
          bucket_keys.data_ptr<int>());
      bucket_sorted_evict::rank_run_victims<Table>
          <<<max_runs, bucket_sorted_evict::kThreads, 0, stream>>>(
              table, counter_ptr, sorted_ptr, index_bits, num_total,
              run_starts.data_ptr<int>(), num_runs.data_ptr<int>(),
              victim_slots.data_ptr<int>(), scores_ptr);
      const ranked_victims::SortedRankedEvictor evictor{
          bucket_start.data_ptr<int>(), bucket_keys.data_ptr<int>(),
          reinterpret_cast<unsigned long long *>(tickets.data_ptr()),
          victim_slots.data_ptr<int>(), scores_ptr};
      if (impl == "sorted") {
        bytes = chunks_bytes;
        cub::DeviceSelect::If(temp.data_ptr(), bytes, positions,
                              chunk_starts.data_ptr<int>(),
                              num_chunks.data_ptr<int>(), num_total,
                              starts_chunk, stream);
        const int64_t warps_per_block = BLOCK_SIZE / 32;
        bucket_sorted_evict::warp_insert_and_evict<Table, KernelTraits>
            <<<(max_chunks + warps_per_block - 1) / warps_per_block,
               BLOCK_SIZE, 0, stream>>>(
                table, table_bucket_offsets_ptr, bucket_sizes_ptr, keys_ptr,
                table_ids_ptr, insert_results_ptr, indices_ptr,
                score_input_ptr, score_output_ptr, table_key_slots_ptr,
                evict_counter_ptr, evicted_keys_ptr, evicted_scores_ptr,
                evicted_indices_ptr, evicted_table_ids_ptr, counter_ptr,
                ovf_table, ovf_bucket_sizes_ptr, ovf_counter_ptr,
                ovf_output_offsets_ptr, refused_ptr, evictor, sorted_ptr,
                index_bits, chunk_starts.data_ptr<int>(),
                num_chunks.data_ptr<int>());
      } else {
        table_insert_and_evict_kernel<Table, KernelTraits,
                                      ranked_victims::SortedRankedEvictor>
            <<<grid, BLOCK_SIZE, 0, stream>>>(
                table, table_bucket_offsets_ptr, bucket_sizes_ptr, num_total,
                keys_ptr, table_ids_ptr, insert_results_ptr, indices_ptr,
                score_input_ptr, score_output_ptr, table_key_slots_ptr,
                evict_counter_ptr, evicted_keys_ptr, evicted_scores_ptr,
                evicted_indices_ptr, evicted_table_ids_ptr, counter_ptr,
                ovf_table, ovf_bucket_sizes_ptr, ovf_counter_ptr,
                ovf_output_offsets_ptr, refused_ptr, evictor, sorted_ptr,
                index_bits);
      }
    } else if (big_batch && impl != "scan") {
      // A batch that gives each bucket several inserts: rank every bucket's
      // victims once, and let the inserts take them in order.
      const auto device = at::TensorOptions().device(at::kCUDA);
      const int64_t buckets = table.num_buckets_;
      const int64_t listed = buckets * ranked_victims::kRankedPerBucket;
      auto tickets = at::empty({buckets}, device.dtype(at::kLong));
      auto slots = at::empty({listed}, device.dtype(at::kInt));
      auto scores = at::empty({listed}, device.dtype(at::kLong));
      const ranked_victims::Ranking ranking{
          reinterpret_cast<unsigned long long *>(tickets.data_ptr()),
          slots.data_ptr<int>(),
          reinterpret_cast<ScoreType *>(scores.data_ptr())};
      ranked_victims::rank_bucket_victims<Table>
          <<<buckets, ranked_victims::kThreads, 0, stream>>>(
              table, counter_ptr, ranking);
      table_insert_and_evict_kernel<Table, KernelTraits,
                                    ranked_victims::RankedBucketEvictor>
          <<<grid, BLOCK_SIZE, 0, stream>>>(
              table, table_bucket_offsets_ptr, bucket_sizes_ptr, num_total,
              keys_ptr, table_ids_ptr, insert_results_ptr, indices_ptr,
              score_input_ptr, score_output_ptr, table_key_slots_ptr,
              evict_counter_ptr, evicted_keys_ptr, evicted_scores_ptr,
              evicted_indices_ptr, evicted_table_ids_ptr, counter_ptr,
              ovf_table, ovf_bucket_sizes_ptr, ovf_counter_ptr,
              ovf_output_offsets_ptr, refused_ptr,
              ranked_victims::RankedBucketEvictor{ranking});
    } else {
      table_insert_and_evict_kernel<Table, KernelTraits>
          <<<grid, BLOCK_SIZE, 0, stream>>>(
              table, table_bucket_offsets_ptr, bucket_sizes_ptr, num_total,
              keys_ptr, table_ids_ptr, insert_results_ptr, indices_ptr,
              score_input_ptr, score_output_ptr, table_key_slots_ptr,
              evict_counter_ptr, evicted_keys_ptr, evicted_scores_ptr,
              evicted_indices_ptr, evicted_table_ids_ptr, counter_ptr,
              ovf_table, ovf_bucket_sizes_ptr, ovf_counter_ptr,
              ovf_output_offsets_ptr, refused_ptr);
    }
  }

  table_unlock_kernel<Table>
      <<<(num_total + BLOCK_SIZE - 1) / BLOCK_SIZE, BLOCK_SIZE, 0, stream>>>(
          table, num_total, keys_ptr, table_key_slots_ptr);
}

void table_insert_and_evict_single_score(
    at::Tensor table_storage, at::Tensor table_bucket_offsets,
    int64_t bucket_capacity, at::Tensor bucket_sizes, at::Tensor keys,
    at::Tensor table_ids, std::optional<at::Tensor> score_input,
    ScorePolicyType policy_type, at::Tensor indices,
    std::optional<at::Tensor> insert_results,
    std::optional<at::Tensor> score_output, at::Tensor num_evicted,
    at::Tensor evicted_keys, at::Tensor evicted_indices,
    at::Tensor evicted_scores, at::Tensor evicted_table_ids,
    std::optional<at::Tensor> counter, int64_t num_scores,
    int64_t score_fn_key, int64_t const *global_caps_ptr) {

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

  int64_t *score_output_ptr = nullptr;
  if (score_output.has_value() && score_output.value().defined()) {
    score_output_ptr = score_output.value().data_ptr<int64_t>();
  }

  auto indices_ptr = indices.data_ptr<IndexType>();
  auto insert_results_ptr = get_pointer<InsertResult>(insert_results);
  auto bucket_sizes_ = get_pointer<int>(bucket_sizes);

  auto evict_counter_ = get_pointer<CounterType>(num_evicted);
  auto evicted_scores_ptr = evicted_scores.data_ptr<int64_t>();
  auto evicted_indices_ = get_pointer<IndexType>(evicted_indices);
  auto evicted_table_ids_ptr = evicted_table_ids.data_ptr<int64_t>();
  auto table_ids_ptr = table_ids.data_ptr<int64_t>();
  auto table_bucket_offsets_ptr = table_bucket_offsets.data_ptr<int64_t>();
  auto counter_ptr = get_pointer<int32_t>(counter);
  auto stream = at::cuda::getCurrentCUDAStream().stream();

  int64_t num_total = keys.size(0);

  auto table_key_slots = at::zeros(
      num_total, at::TensorOptions().dtype(at::kLong).device(keys.device()));

  bool output_score = (score_output_ptr != nullptr);

  DISPATCH_KEY_TYPE(key_type, KeyType, [&] {
    auto keys_ = get_pointer<KeyType>(keys);
    auto evicted_keys_ = get_pointer<KeyType>(evicted_keys);
    auto table_key_slots_ = get_pointer<KeyType *>(table_key_slots);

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
      if (num_total % 32 == 0) {
        if (output_score) {
          launch_table_insert_and_evict_kernel<Table, PolicyTypeV, true, 32>(
              table, table_bucket_offsets_ptr, bucket_sizes_, num_total, keys_,
              table_ids_ptr, insert_results_ptr, indices_ptr, score_input_ptr,
              score_output_ptr, table_key_slots_, evict_counter_, evicted_keys_,
              evicted_scores_ptr, evicted_indices_, evicted_table_ids_ptr,
              counter_ptr, stream, Table(), nullptr, nullptr, nullptr,
              score_fn_key);
        } else {
          launch_table_insert_and_evict_kernel<Table, PolicyTypeV, false, 32>(
              table, table_bucket_offsets_ptr, bucket_sizes_, num_total, keys_,
              table_ids_ptr, insert_results_ptr, indices_ptr, score_input_ptr,
              nullptr, table_key_slots_, evict_counter_, evicted_keys_,
              evicted_scores_ptr, evicted_indices_, evicted_table_ids_ptr,
              counter_ptr, stream, Table(), nullptr, nullptr, nullptr,
              score_fn_key);
        }
      } else {
        if (output_score) {
          launch_table_insert_and_evict_kernel<Table, PolicyTypeV, true, 1>(
              table, table_bucket_offsets_ptr, bucket_sizes_, num_total, keys_,
              table_ids_ptr, insert_results_ptr, indices_ptr, score_input_ptr,
              score_output_ptr, table_key_slots_, evict_counter_, evicted_keys_,
              evicted_scores_ptr, evicted_indices_, evicted_table_ids_ptr,
              counter_ptr, stream, Table(), nullptr, nullptr, nullptr,
              score_fn_key);
        } else {
          launch_table_insert_and_evict_kernel<Table, PolicyTypeV, false, 1>(
              table, table_bucket_offsets_ptr, bucket_sizes_, num_total, keys_,
              table_ids_ptr, insert_results_ptr, indices_ptr, score_input_ptr,
              nullptr, table_key_slots_, evict_counter_, evicted_keys_,
              evicted_scores_ptr, evicted_indices_, evicted_table_ids_ptr,
              counter_ptr, stream, Table(), nullptr, nullptr, nullptr,
              score_fn_key);
        }
      }
    });
  });
  DEMB_CUDA_KERNEL_LAUNCH_CHECK();
}

// Internal: counter+overflow insert kernel launch
static void table_insert_and_evict_with_counter_and_overflow_single_score(
    at::Tensor table_storage, at::Tensor table_bucket_offsets,
    int64_t bucket_capacity, at::Tensor bucket_sizes, at::Tensor keys,
    at::Tensor table_ids, std::optional<at::Tensor> score_input,
    ScorePolicyType policy_type, at::Tensor indices,
    std::optional<at::Tensor> insert_results,
    std::optional<at::Tensor> score_output, at::Tensor num_evicted,
    at::Tensor evicted_keys, at::Tensor evicted_indices,
    at::Tensor evicted_scores, at::Tensor evicted_table_ids, at::Tensor counter,
    at::Tensor ovf_storage, int64_t ovf_bucket_capacity,
    at::Tensor ovf_bucket_sizes, at::Tensor ovf_counter,
    at::Tensor ovf_output_offsets, int64_t num_scores, int64_t score_fn_key,
    std::optional<at::Tensor> refused, int64_t const *global_caps_ptr) {

  auto key_type = get_data_type(keys);
  // The flag sits in pinned host memory, which unified addressing maps at its
  // host address: the kernel writes it there, and the host reads it once it
  // has waited for the insert.
  int64_t *refused_ptr = get_pointer<int64_t>(refused);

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

  int64_t *score_output_ptr = nullptr;
  if (score_output.has_value() && score_output.value().defined()) {
    score_output_ptr = score_output.value().data_ptr<int64_t>();
  }

  auto indices_ptr = indices.data_ptr<IndexType>();
  auto insert_results_ptr = get_pointer<InsertResult>(insert_results);
  auto bucket_sizes_ = get_pointer<int>(bucket_sizes);

  auto evict_counter_ = get_pointer<CounterType>(num_evicted);
  auto evicted_scores_ptr = evicted_scores.data_ptr<int64_t>();
  auto evicted_indices_ = get_pointer<IndexType>(evicted_indices);
  auto evicted_table_ids_ptr = evicted_table_ids.data_ptr<int64_t>();
  auto table_ids_ptr = table_ids.data_ptr<int64_t>();
  auto table_bucket_offsets_ptr = table_bucket_offsets.data_ptr<int64_t>();
  auto counter_ptr = counter.data_ptr<int32_t>();
  auto ovf_bucket_sizes_ = get_pointer<int>(ovf_bucket_sizes);
  auto ovf_counter_ptr = ovf_counter.data_ptr<int32_t>();
  auto ovf_output_offsets_ptr = ovf_output_offsets.data_ptr<int64_t>();
  auto stream = at::cuda::getCurrentCUDAStream().stream();

  int64_t num_total = keys.size(0);

  auto table_key_slots = at::zeros(
      num_total, at::TensorOptions().dtype(at::kLong).device(keys.device()));

  bool output_score = (score_output_ptr != nullptr);

  DISPATCH_KEY_TYPE(key_type, KeyType, [&] {
    auto keys_ = get_pointer<KeyType>(keys);
    auto evicted_keys_ = get_pointer<KeyType>(evicted_keys);
    auto table_key_slots_ = get_pointer<KeyType *>(table_key_slots);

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

    // Flagging a refused key is a variant of the kernel of its own, so that an
    // insert that is not asked to pays nothing.
    auto launch = [&](auto report_refused) {
      constexpr bool ReportRefusedV = decltype(report_refused)::value;
      DISPATCH_SCORE_POLICY(policy_type, PolicyTypeV, [&] {
        if (num_total % 32 == 0) {
          if (output_score) {
            launch_table_insert_and_evict_kernel<Table, PolicyTypeV, true, 32,
                                                 true, ReportRefusedV>(
                table, table_bucket_offsets_ptr, bucket_sizes_, num_total,
                keys_, table_ids_ptr, insert_results_ptr, indices_ptr,
                score_input_ptr, score_output_ptr, table_key_slots_,
                evict_counter_, evicted_keys_, evicted_scores_ptr,
                evicted_indices_, evicted_table_ids_ptr, counter_ptr, stream,
                ovf_table, ovf_bucket_sizes_, ovf_counter_ptr,
                ovf_output_offsets_ptr, score_fn_key, refused_ptr);
          } else {
            launch_table_insert_and_evict_kernel<Table, PolicyTypeV, false, 32,
                                                 true, ReportRefusedV>(
                table, table_bucket_offsets_ptr, bucket_sizes_, num_total,
                keys_, table_ids_ptr, insert_results_ptr, indices_ptr,
                score_input_ptr, nullptr, table_key_slots_, evict_counter_,
                evicted_keys_, evicted_scores_ptr, evicted_indices_,
                evicted_table_ids_ptr, counter_ptr, stream, ovf_table,
                ovf_bucket_sizes_, ovf_counter_ptr, ovf_output_offsets_ptr,
                score_fn_key, refused_ptr);
          }
        } else {
          if (output_score) {
            launch_table_insert_and_evict_kernel<Table, PolicyTypeV, true, 1,
                                                 true, ReportRefusedV>(
                table, table_bucket_offsets_ptr, bucket_sizes_, num_total,
                keys_, table_ids_ptr, insert_results_ptr, indices_ptr,
                score_input_ptr, score_output_ptr, table_key_slots_,
                evict_counter_, evicted_keys_, evicted_scores_ptr,
                evicted_indices_, evicted_table_ids_ptr, counter_ptr, stream,
                ovf_table, ovf_bucket_sizes_, ovf_counter_ptr,
                ovf_output_offsets_ptr, score_fn_key, refused_ptr);
          } else {
            launch_table_insert_and_evict_kernel<Table, PolicyTypeV, false, 1,
                                                 true, ReportRefusedV>(
                table, table_bucket_offsets_ptr, bucket_sizes_, num_total,
                keys_, table_ids_ptr, insert_results_ptr, indices_ptr,
                score_input_ptr, nullptr, table_key_slots_, evict_counter_,
                evicted_keys_, evicted_scores_ptr, evicted_indices_,
                evicted_table_ids_ptr, counter_ptr, stream, ovf_table,
                ovf_bucket_sizes_, ovf_counter_ptr, ovf_output_offsets_ptr,
                score_fn_key, refused_ptr);
          }
        }
      });
    };
    if (refused_ptr != nullptr) {
      launch(std::true_type{});
    } else {
      launch(std::false_type{});
    }
  });
  DEMB_CUDA_KERNEL_LAUNCH_CHECK();
}

std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor,
           at::Tensor>
table_insert_and_evict(at::Tensor table_storage,
                       at::Tensor table_bucket_offsets, int64_t bucket_capacity,
                       at::Tensor bucket_sizes, at::Tensor keys,
                       at::Tensor table_ids,
                       std::optional<at::Tensor> score_input,
                       ScorePolicyType policy_type,
                       std::optional<at::Tensor> counter,
                       std::optional<at::Tensor> insert_results,
                       std::optional<at::Tensor> score_output,
                       std::optional<at::Tensor> ovf_storage,
                       int64_t ovf_bucket_capacity,
                       std::optional<at::Tensor> ovf_bucket_sizes,
                       std::optional<at::Tensor> ovf_counter,
                       std::optional<at::Tensor> ovf_output_offsets,
                       int64_t num_scores, int64_t score_fn_key,
                       std::optional<at::Tensor> refused,
                       std::optional<at::Tensor> table_global_capacities) {

  bool use_overflow = ovf_storage.has_value() && ovf_storage.value().defined();
  TORCH_CHECK(!refused.has_value() || use_overflow,
              "table_insert_and_evict: refused is flagged by the insert with "
              "overflow only");
  TORCH_CHECK(!refused.has_value() ||
                  (!refused->is_cuda() && refused->is_pinned() &&
                   refused->scalar_type() == at::kLong &&
                   refused->numel() >= 1),
              "table_insert_and_evict: refused must be an int64 tensor in "
              "pinned host memory");

  int64_t num_total = keys.size(0);
  if (num_total == 0) {
    at::Tensor indices = torch::empty({0}, keys.options().dtype(torch::kInt64));
    at::Tensor num_evicted =
        torch::zeros({1}, keys.options().dtype(torch::kInt64));
    at::Tensor evicted_keys =
        torch::empty({0}, keys.options().dtype(keys.scalar_type()));
    at::Tensor evicted_indices =
        torch::empty({0}, keys.options().dtype(torch::kInt64));
    at::Tensor evicted_scores =
        torch::empty({0}, keys.options().dtype(torch::kInt64));
    at::Tensor evicted_table_ids =
        torch::empty({0}, keys.options().dtype(torch::kLong));
    return std::make_tuple(indices, num_evicted, evicted_keys, evicted_indices,
                           evicted_scores, evicted_table_ids);
  }

  at::Tensor indices =
      torch::empty({num_total}, keys.options().dtype(torch::kInt64));
  at::Tensor num_evicted =
      torch::zeros({1}, keys.options().dtype(torch::kInt64));
  at::Tensor evicted_keys =
      torch::empty({num_total}, keys.options().dtype(keys.scalar_type()));
  at::Tensor evicted_indices =
      torch::empty({num_total}, keys.options().dtype(torch::kInt64));
  at::Tensor evicted_scores =
      torch::empty({num_total}, keys.options().dtype(torch::kInt64));
  at::Tensor evicted_table_ids =
      torch::empty({num_total}, keys.options().dtype(torch::kLong));

  auto global_caps_ptr =
      global_capacities_ptr(table_global_capacities, table_bucket_offsets);

  if (use_overflow) {
    TORCH_CHECK(counter.has_value(),
                "table_insert_and_evict with overflow needs a ref counter");
    table_insert_and_evict_with_counter_and_overflow_single_score(
        table_storage, table_bucket_offsets, bucket_capacity, bucket_sizes,
        keys, table_ids, score_input, policy_type, indices, insert_results,
        score_output, num_evicted, evicted_keys, evicted_indices,
        evicted_scores, evicted_table_ids, counter.value(), ovf_storage.value(),
        ovf_bucket_capacity, ovf_bucket_sizes.value(), ovf_counter.value(),
        ovf_output_offsets.value(), num_scores, score_fn_key, refused,
        global_caps_ptr);
  } else {
    table_insert_and_evict_single_score(
        table_storage, table_bucket_offsets, bucket_capacity, bucket_sizes,
        keys, table_ids, score_input, policy_type, indices, insert_results,
        score_output, num_evicted, evicted_keys, evicted_indices,
        evicted_scores, evicted_table_ids, counter, num_scores, score_fn_key,
        global_caps_ptr);
  }

  return std::make_tuple(indices, num_evicted, evicted_keys, evicted_indices,
                         evicted_scores, evicted_table_ids);
}

void table_update_counter_with_layout(
    at::Tensor counter, at::Tensor slot_indices, int32_t delta,
    at::Tensor table_bucket_offsets, int64_t bucket_capacity,
    int64_t main_capacity, int64_t num_tables,
    c10::optional<at::Tensor> table_ids,
    c10::optional<at::Tensor> overflow_output_offsets,
    int64_t overflow_bucket_capacity) {

  int64_t n = slot_indices.size(0);
  if (n == 0)
    return;

  int64_t total_capacity = counter.numel();
  auto counter_ptr = counter.data_ptr<int32_t>();
  auto slot_indices_ptr = slot_indices.data_ptr<int64_t>();
  auto table_bucket_offsets_ptr = table_bucket_offsets.data_ptr<int64_t>();
  int64_t const *table_ids_ptr = (table_ids.has_value() && table_ids->defined())
                                     ? table_ids->data_ptr<int64_t>()
                                     : nullptr;
  int64_t const *overflow_output_offsets_ptr =
      (overflow_output_offsets.has_value() &&
       overflow_output_offsets->defined())
          ? overflow_output_offsets->data_ptr<int64_t>()
          : nullptr;
  auto stream = at::cuda::getCurrentCUDAStream().stream();

  constexpr int BLOCK_SIZE = 256;
  update_counter_with_layout_kernel<<<(n + BLOCK_SIZE - 1) / BLOCK_SIZE,
                                      BLOCK_SIZE, 0, stream>>>(
      counter_ptr, total_capacity, slot_indices_ptr, n, delta, table_ids_ptr,
      table_bucket_offsets_ptr, bucket_capacity, main_capacity,
      overflow_output_offsets_ptr, overflow_bucket_capacity, num_tables);

  DEMB_CUDA_KERNEL_LAUNCH_CHECK();
}

} // namespace dyn_emb
