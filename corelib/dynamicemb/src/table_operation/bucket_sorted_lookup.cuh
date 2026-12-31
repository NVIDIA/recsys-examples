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

// Lookup with the keys grouped by bucket, one warp for each chunk of up to 32
// keys of a bucket (see bucket_sorted_evict.cuh for the grouping and for why a
// warp).
//
// A probe of a full bucket for a key that is not in it goes through all the 64
// digest vectors of the bucket, and a key that is in it through about half of
// them: the slot of a key in a full bucket is the one of the victim it
// replaced, whatever its hash. A cache that has filled up spends most of a
// lookup there (about 4 ns a key, against 0.1 ns half full, in the
// micro-benchmark). The warp reads the digests of the bucket once for all the
// keys it has, and finds each key with a vector compare in registers.
//
// The sorted and scalar kernels use lookup_slot for score updates, overflow
// and pinning. Cache placement only needs the hit mask and slots.
//
// The sort has a cost of its own, which a cache that is not full does not repay
// (its lookup stops at the first free slot: 0.03 ms for 262k keys). The caller
// knows how full the cache is, and says whether to sort.
// Scope: 1024-slot buckets, one score word.

#pragma once

#include "bucket_lookup_pipeline.cuh"
#include "bucket_sorted_evict.cuh"
#include "kernels.cuh"

#include <cstdlib>
#include <string>

namespace dyn_emb {

namespace bucket_sorted_lookup {

using bucket_sorted_evict::kLanes;
using bucket_sorted_evict::kThreads;

// One warp for each chunk of at most kLanes keys of one bucket.
template <bool PrefetchCandidate, typename Table>
__device__ __forceinline__ int64_t warp_probe(
    const Table &table,
    typename Table::KeyType const *__restrict__ input_keys,
    const uint64_t *__restrict__ sorted, int index_bits,
    const int *__restrict__ chunk_starts, const int *__restrict__ num_chunks,
    const int *__restrict__ bucket_start, const int *__restrict__ bucket_keys,
    int &slot, int64_t &hash) {
  using Bucket = typename Table::BucketType;

  const int64_t warp =
      (static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x) / kLanes;
  const int lane = threadIdx.x & (kLanes - 1);
  if (warp >= *num_chunks)
    return -1; // the same for all the lanes of the warp

  const int64_t begin = chunk_starts[warp];
  const uint64_t bucket_id = sorted[begin] >> index_bits;
  const int64_t group_end = bucket_start[bucket_id] + bucket_keys[bucket_id];
  const int count =
      static_cast<int>(begin + kLanes < group_end ? kLanes : group_end - begin);
  const bool mine = lane < count;
  const int64_t i = mine ? static_cast<int64_t>(
                               sorted[begin + lane] &
                               ((uint64_t{1} << index_bits) - 1))
                         : 0;

  // The keys of a bucket (not the ones that have none) are valid, and the warp
  // reads the digests of the bucket if they can be read as vectors.
  bool probe_here = false;
  if (bucket_id < table.num_buckets_) {
    typename Bucket::Iterator first_slot = 0;
    probe_here = table.bucket_capacity() == 1024 &&
                 (reinterpret_cast<uintptr_t>(
                      table[bucket_id].digests(first_slot)) & 15) == 0;
  }
  const auto key = mine ? input_keys[i] : typename Table::KeyType{};
  hash = mine && Bucket::is_valid(key) ? Table::hash(key) : -1;
  slot = kNotProbed;
  if (probe_here) {
    Bucket bucket = table[bucket_id];
    const auto digests = bucket_sorted_evict::load_digests(bucket);
    if constexpr (PrefetchCandidate) {
      slot = pipeline::find_keys(bucket, digests, key, hash < 0 ? 0 : hash, count);
    } else {
      slot = bucket_sorted_evict::find_keys_in_bucket(bucket, digests, key,
                                                      hash < 0 ? 0 : hash, count);
    }
  }
  return mine ? i : -1;
}

template <typename Table, ScorePolicyType PolicyType, bool EnableOverflow, bool ExclusiveUnique = false>
__global__ void __launch_bounds__(kThreads) warp_lookup(
    Table table, int64_t const *__restrict__ table_bucket_offsets,
    typename Table::KeyType const *__restrict__ input_keys,
    int64_t const *__restrict__ table_ids, bool *__restrict__ founds,
    IndexType *__restrict__ indices, ScoreType *__restrict__ score_input,
    int64_t *__restrict__ score_output, Table ovf_table,
    int64_t const *__restrict__ ovf_output_offsets,
    const uint64_t *__restrict__ sorted, int index_bits,
    const int *__restrict__ chunk_starts, const int *__restrict__ num_chunks,
    const int *__restrict__ bucket_start, const int *__restrict__ bucket_keys,
    int32_t *pin_counter) {
  int probed_slot;
  int64_t hash;
  constexpr bool prefetch_candidate =
      EnableOverflow && PolicyType == ScorePolicyType::GlobalTimer;
  const auto i = warp_probe<prefetch_candidate>(
      table, input_keys, sorted, index_bits, chunk_starts, num_chunks,
      bucket_start, bucket_keys, probed_slot, hash);
  if (i >= 0) {
    auto score = ScorePolicy<PolicyType>::get(score_input, i);
    const auto slot = lookup_slot<Table, 1, PolicyType, EnableOverflow, ExclusiveUnique>(
        table, table_bucket_offsets, input_keys[i], hash >= 0 ? table_ids[i] : 0,
        hash, score, ovf_table, ovf_output_offsets, probed_slot, pin_counter);
    if (score_output)
      score_output[i] = static_cast<int64_t>(score);
    founds[i] = slot >= 0;
    indices[i] = slot;
  }
}

// Whether to look the batch up sorted by bucket. The caller knows how full the
// cache is (a cache that is not full does not repay the sort: its lookup stops
// at the first free slot) and says so with `prefer_sorted`; the layout has to be
// the one the warp reads. DYNAMICEMB_CACHE_LOOKUP_IMPL = scalar | sorted
// overrides the caller (for tests and measurements).
template <typename Table, typename PreferSorted>
bool use_sorted_lookup(const Table &table, int64_t num_keys,
                       PreferSorted prefer_sorted) {
  if (num_keys <= 0 || table.bucket_capacity_ != 1024 || table.num_scores_ != 1)
    return false;
  const char *env = std::getenv("DYNAMICEMB_CACHE_LOOKUP_IMPL");
  const std::string impl = env ? env : "";
  if (impl == "scalar")
    return false;
  if (impl == "sorted")
    return true;
  return prefer_sorted();
}

// Placement reuses the same sorted chunks for lookup and victim selection.
template <typename Table, ScorePolicyType PolicyType, bool EnableOverflow,
          bool ExclusiveUnique>
void launch_warp_lookup(
    const bucket_sorted_evict::SortedBatch &batch, const Table &table,
    const int64_t *table_bucket_offsets, const typename Table::KeyType *keys,
    const int64_t *table_ids, bool *founds, IndexType *indices,
    ScoreType *score_input, const Table &ovf_table,
    const int64_t *ovf_output_offsets, int32_t *pin_counter, cudaStream_t stream,
    int64_t *score_output = nullptr) {
  constexpr int kWarpsPerBlock = kThreads / kLanes;
  warp_lookup<Table, PolicyType, EnableOverflow, ExclusiveUnique>
      <<<(batch.max_chunks + kWarpsPerBlock - 1) / kWarpsPerBlock, kThreads, 0,
         stream>>>(table, table_bucket_offsets, keys, table_ids, founds,
                   indices, score_input, score_output, ovf_table,
                   ovf_output_offsets, batch.words(), batch.index_bits,
                   batch.chunk_starts.data_ptr<int>(),
                   batch.num_chunks.data_ptr<int>(),
                   batch.bucket_start.data_ptr<int>(),
                   batch.bucket_keys.data_ptr<int>(), pin_counter);
}

// The lookup of a batch sorted by bucket, if use_sorted_lookup says so (and the
// keys can be packed); false when nothing was launched.
template <typename Table, ScorePolicyType PolicyType, bool EnableOverflow, bool ExclusiveUnique = false>
bool launch_sorted_lookup(
    Table &table, const int64_t *table_bucket_offsets,
    const typename Table::KeyType *keys, const int64_t *table_ids,
    int64_t num_keys, bool *founds, IndexType *indices, ScoreType *score_input,
    int64_t *score_output, Table &ovf_table,
    const int64_t *ovf_output_offsets,
    bool prefer_sorted, cudaStream_t stream, int32_t *pin_counter = nullptr) {
  if (!use_sorted_lookup(table, num_keys, [=] { return prefer_sorted; }))
    return false;
  bucket_sorted_evict::SortedBatch batch;
  if (!bucket_sorted_evict::sort_batch_by_bucket(
          table, table_bucket_offsets, keys, table_ids, num_keys,
          /*chunks=*/true, stream, batch))
    return false;
  launch_warp_lookup<Table, PolicyType, EnableOverflow, ExclusiveUnique>(
      batch, table, table_bucket_offsets, keys, table_ids, founds, indices,
      score_input, ovf_table, ovf_output_offsets, pin_counter, stream, score_output);
  return true;
}

} // namespace bucket_sorted_lookup

} // namespace dyn_emb
