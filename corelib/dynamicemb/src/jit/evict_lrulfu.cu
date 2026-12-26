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

// LruLfu eviction cubin translation unit. Compiled twice by setup.py:
//   -DDEMB_EVICT_COMPARATOR=LexFreqTsComparator  -> complete fatbin (default,
//       no numba); exact (freq asc, ts asc) eviction.
//   -DDEMB_EVICT_COMPARATOR=UserFnComparator      -> LTO-IR fatbin with
//       user_score_fn undefined; nvJitLink links the numba-compiled user fn.
//
// It reuses the shared insert_and_evict_body / insert_body<Table, KernelTraits,
// Evictor> from kernels.cuh with RankedEvictor<Comparator>, so the insert/evict
// logic is not duplicated. Traits are fixed for LruLfu: KeyType=int64,
// CompactTileSize=1 (always correct), OutputScore=true (score_output
// null-checked at runtime), PolicyType=LruLfu. Entry points:
//   dyn_emb_evict_entry_ovf / _noovf -- insert_and_evict (EnableOverflow on/off)
//   dyn_emb_insert_entry             -- plain insert (no overflow tier; a full
//                                       bucket still evicts, but no evicted
//                                       output is collected)
//   dyn_emb_insert_collect_entry     -- plain insert retaining victim keys
//   dyn_emb_placement_victims        -- reserve victims for the placement queue

#include "evict_abi.cuh"
#include "evict_comparators.cuh"
#include "table_operation/kernels.cuh"
#include "table_operation/placement/storage/eviction.cuh"
#include "table_operation/placement/storage/deterministic_eviction.cuh"

namespace dyn_emb {

using KeyType = int64_t;
using Bucket = LinearBucket<KeyType>;
using EvictTable = LinearBucketTable<Bucket>;

#ifndef DEMB_EVICT_COMPARATOR
#define DEMB_EVICT_COMPARATOR LexFreqTsComparator
#endif
using EvictComparator = DEMB_EVICT_COMPARATOR;

__device__ __forceinline__ uint64_t read_globaltimer() {
  uint64_t t;
  asm volatile("mov.u64 %0,%%globaltimer;" : "=l"(t));
  return t;
}

template <bool EnableOverflow>
__device__ __forceinline__ void run_evict(const EvictParams &p,
                                          uint64_t cur_ts) {
  using KernelTraits =
      InsertKernelTraits<256, 1, 1, /*CompactTileSize=*/1,
                         /*NumScorePerThread=*/8, ScorePolicyType::LruLfu,
                         /*OutputScore=*/true, EnableOverflow>;

  EvictTable table(p.table_storage, p.num_buckets, p.bucket_capacity,
                   p.num_scores, p.table_global_capacities);
  EvictTable ovf_table =
      EnableOverflow ? EvictTable(p.ovf_storage, p.ovf_num_buckets,
                                  p.ovf_bucket_capacity, p.num_scores)
                     : EvictTable();

  insert_and_evict_body<EvictTable, KernelTraits, RankedEvictor<EvictComparator>>(
      table, p.table_bucket_offsets, p.bucket_sizes, p.batch, p.input_keys,
      p.table_ids, reinterpret_cast<InsertResult *>(p.insert_results),
      p.indices, p.score_input, p.score_output, p.table_key_slots,
      p.evicted_counter, p.evicted_keys, p.evicted_scores, p.evicted_indices,
      p.evicted_table_ids, p.counter, ovf_table, p.ovf_bucket_sizes,
      p.ovf_counter, p.ovf_output_offsets, cur_ts);
}

extern "C" __global__ void
DYN_EMB_EVICT_SYM(dyn_emb_evict_entry_ovf)(EvictParams p) {
  run_evict<true>(p, read_globaltimer());
}

extern "C" __global__ void
DYN_EMB_EVICT_SYM(dyn_emb_evict_entry_noovf)(EvictParams p) {
  run_evict<false>(p, read_globaltimer());
}

// Plain insert (no overflow tier, no evicted-output collection). A full bucket
// still evicts, but via RankedEvictor<Comparator> -- so a 2-word LruLfu table
// never falls back to the single-score reduce() in table_insert_kernel. Reuses
// EvictParams (evicted_* / ovf_* fields unused here).
__device__ __forceinline__ void run_insert(const EvictParams &p,
                                           uint64_t cur_ts) {
  using KernelTraits =
      InsertKernelTraits<256, 1, 1, /*CompactTileSize=*/1,
                         /*NumScorePerThread=*/8, ScorePolicyType::LruLfu,
                         /*OutputScore=*/true>;

  EvictTable table(p.table_storage, p.num_buckets, p.bucket_capacity,
                   p.num_scores, p.table_global_capacities);

  insert_body<EvictTable, KernelTraits, RankedEvictor<EvictComparator>>(
      table, p.table_bucket_offsets, p.bucket_sizes, p.batch, p.input_keys,
      p.table_ids, reinterpret_cast<InsertResult *>(p.insert_results),
      p.indices, p.score_input, p.score_output, p.table_key_slots, p.counter,
      cur_ts);
}

extern "C" __global__ void
DYN_EMB_EVICT_SYM(dyn_emb_insert_entry)(EvictParams p) {
  run_insert(p, read_globaltimer());
}

// Plain insert that ALSO retains each evicted victim's (key, table_id) into
// p.evicted_keys / p.evicted_table_ids (count in p.evicted_counter). Same as
// run_insert but CollectEvicted=true -- the last-tier retain path for LruLfu
// tables. Only InsertResult::Evict is collected (not Busy); ovf_* stay unused.
__device__ __forceinline__ void run_insert_collect(const EvictParams &p,
                                                   uint64_t cur_ts) {
  using KernelTraits =
      InsertKernelTraits<256, 1, 1, /*CompactTileSize=*/1,
                         /*NumScorePerThread=*/8, ScorePolicyType::LruLfu,
                         /*OutputScore=*/true>;

  EvictTable table(p.table_storage, p.num_buckets, p.bucket_capacity,
                   p.num_scores, p.table_global_capacities);

  insert_body<EvictTable, KernelTraits, RankedEvictor<EvictComparator>,
              /*CollectEvicted=*/true>(
      table, p.table_bucket_offsets, p.bucket_sizes, p.batch, p.input_keys,
      p.table_ids, reinterpret_cast<InsertResult *>(p.insert_results),
      p.indices, p.score_input, p.score_output, p.table_key_slots, p.counter,
      cur_ts, p.evicted_keys, p.evicted_table_ids, p.evicted_counter);
}

extern "C" __global__ void
DYN_EMB_EVICT_SYM(dyn_emb_insert_collect_entry)(EvictParams p) {
  run_insert_collect(p, read_globaltimer());
}

// Placement has its own full-bucket queue. Share the compiled comparator
// with ordinary inserts without probing or inserting the keys again.
extern "C" __global__ void
DYN_EMB_EVICT_SYM(dyn_emb_placement_victims)(PlacementVictims p) {
  if (p.bucket_capacity == 128)
    placement::reserve_storage_victims<EvictComparator, true>(p);
  else
    placement::reserve_storage_victims<EvictComparator, false>(p);
}

extern "C" __global__ void
DYN_EMB_EVICT_SYM(dyn_emb_ordered_victims)(OrderedPlacementVictims p) {
  if constexpr (std::is_same_v<EvictComparator, UserFnComparator>)
    placement::ordered::replace_custom_victims(p);
}

} // namespace dyn_emb
