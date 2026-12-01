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

// Insert-and-evict with the batch sorted by bucket, so that a bucket's victims
// are ranked for as many keys as the batch has for it.
//
// ranked_victims.cuh ranks the same number of victims (kRankedPerBucket) in
// every bucket of the cache, whether the batch has a key for it or not, and
// keeps a scan for the buckets that take more. Here the batch is first sorted
// by bucket, which tells how many keys each bucket takes:
//
//   1. pack_keys_by_bucket: key i of the batch gives the 64-bit word
//      (bucket << index_bits) | i. `bucket` is the key's home bucket in the
//      table of all tables (a table's buckets follow the previous table's, so it
//      stands for the table id and the bucket in the table at once); a key that
//      has no bucket (invalid, or its table has no capacity) gets the bucket
//      past the last one.
//   2. A radix sort of the words by their bucket bits (stable: the keys of a
//      bucket stay in batch order) puts the keys of a bucket next to each other.
//   3. The starts of the runs of equal bucket are selected: run r is
//      sorted[run_starts[r] .. run_starts[r + 1]), and describe_runs gives each
//      bucket its run.
//   4. rank_run_victims: one block per run ranks the oldest evictable slots of
//      the run's bucket, as many as the run has keys (at most the bucket's
//      slots), into the run's own part of the lists: a bucket the batch has no
//      key for is not read at all.
//   5. The plain insert-and-evict kernel runs over the sorted words, so that the
//      threads of a warp work on the same few buckets, with SortedRankedEvictor:
//      a key that finds its bucket full takes the next victim of the list.
//
// A key that needs a victim is one of the keys of its bucket, so the list has an
// entry for it, and there is no scan to fall back to (see SortedRankedEvictor
// for what a victim that changed, or none, means).
//
// Scope: that of ranked_victims.cuh (see use_ranked_victims), whose ranking it
// uses.

#pragma once

#include "kernels.cuh"
#include "ranked_victims.cuh"

#include <cub/cub.cuh>

namespace dyn_emb {

namespace bucket_sorted_evict {

constexpr int kThreads = ranked_victims::kThreads;

// Key i of the batch as a word to sort: its bucket above `index_bits` bits of
// i. A key with no bucket gets the bucket `table.num_buckets_`.
template <typename Table>
__global__ void pack_keys_by_bucket(
    Table table, int64_t const *__restrict__ table_bucket_offsets,
    int64_t batch, typename Table::KeyType const *__restrict__ keys,
    int64_t const *__restrict__ table_ids, int index_bits,
    uint64_t *__restrict__ packed) {
  using Bucket = typename Table::BucketType;
  const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= batch)
    return;
  uint64_t bucket = table.num_buckets_;
  const auto key = keys[i];
  if (Bucket::is_valid(key)) {
    int64_t bucket_id = 0, bkt_begin = 0, table_cap = 0;
    table.home_bucket(table_bucket_offsets, table_ids[i], Table::hash(key),
                      &bucket_id, &bkt_begin, &table_cap);
    if (table_cap > 0)
      bucket = bucket_id;
  }
  packed[i] = (bucket << index_bits) | static_cast<uint64_t>(i);
}

// Whether position e of the sorted words starts a run of equal bucket.
struct StartsRun {
  const uint64_t *sorted;
  int index_bits;
  __device__ bool operator()(int64_t e) const {
    return e == 0 ||
           (sorted[e] >> index_bits) != (sorted[e - 1] >> index_bits);
  }
};

// The run of every bucket that has one: where it starts and how many keys it
// has. A bucket without a run is never asked about.
__global__ void describe_runs(const uint64_t *__restrict__ sorted,
                              int index_bits, int64_t batch,
                              uint64_t num_buckets,
                              const int *__restrict__ run_starts,
                              const int *__restrict__ num_runs,
                              int *__restrict__ bucket_start,
                              int *__restrict__ bucket_keys) {
  const int run = blockIdx.x * blockDim.x + threadIdx.x;
  if (run >= *num_runs)
    return;
  const int64_t begin = run_starts[run];
  const int64_t end = run + 1 < *num_runs ? run_starts[run + 1] : batch;
  const uint64_t bucket = sorted[begin] >> index_bits;
  if (bucket < num_buckets) {
    bucket_start[bucket] = static_cast<int>(begin);
    bucket_keys[bucket] = static_cast<int>(end - begin);
  }
}

// One block per run: the victims of the run's bucket, one for each key of the
// run (at most one for each slot of the bucket), at the run's place in the
// lists.
template <typename Table>
__global__ void __launch_bounds__(kThreads) rank_run_victims(
    Table table, const int32_t *__restrict__ pins,
    const uint64_t *__restrict__ sorted, int index_bits, int64_t batch,
    const int *__restrict__ run_starts, const int *__restrict__ num_runs,
    int *__restrict__ victim_slots, ScoreType *__restrict__ victim_scores) {
  const int run = blockIdx.x;
  if (run >= *num_runs)
    return;
  const int64_t begin = run_starts[run];
  const int64_t end = run + 1 < *num_runs ? run_starts[run + 1] : batch;
  const uint64_t bucket = sorted[begin] >> index_bits;
  if (bucket >= table.num_buckets_)
    return; // the keys without a bucket
  const int64_t keys = end - begin;
  const int wanted = static_cast<int>(
      keys < ranked_victims::kBucketSlots ? keys : ranked_victims::kBucketSlots);
  ranked_victims::rank_bucket(
      table, bucket, pins,
      ranked_victims::VictimList{victim_slots + begin, victim_scores + begin},
      wanted);
}

// Whether the keys can be packed with their bucket into one word.
inline bool can_pack(int64_t num_keys, int64_t num_buckets, int &index_bits,
                     int &bucket_bits) {
  index_bits = 1;
  while ((int64_t{1} << index_bits) < num_keys)
    ++index_bits;
  bucket_bits = 1;
  while ((int64_t{1} << bucket_bits) <= num_buckets) // num_buckets is a value
    ++bucket_bits;
  return index_bits + bucket_bits <= 64;
}

} // namespace bucket_sorted_evict

} // namespace dyn_emb
