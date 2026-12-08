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
//   3. The starts of the groups of equal bucket are selected: group r is
//      sorted[group_starts[r] .. group_starts[r + 1]), and describe_groups gives each
//      bucket its group.
//   4. rank_group_victims: one block per group ranks the oldest evictable slots of
//      the group's bucket, as many as the group has keys (at most the bucket's
//      slots), into the group's own part of the lists: a bucket the batch has no
//      key for is not read at all.
//   5. The keys are cut into chunks of at most kLanes keys of one bucket (a
//      chunk starts at a group start, or kLanes keys after the previous chunk
//      start in the group), and warp_insert_and_evict gives a warp each. The warp
//      reads the bucket's digests once, into its registers, and checks the
//      digest of each of its keys against them with all its lanes at once. The
//      rest of the placement (the lock, a victim taken from the list, the
//      overflow, the outputs) is done by place_key, one lane for each key.
//
// A key that needs a victim is one of the keys of its bucket, so the list has an
// entry for it, unless the bucket had fewer evictable slots when it was ranked
// than it has keys: then, or when the victim of its entry changed, the key scans
// the bucket (see SortedRankedEvictor).
//
// Why a warp: a thread that probes for its key alone reads the bucket's 64
// digest vectors one after the other, and the threads of a warp, with keys of
// different buckets and different matches, run few at a time (4 of 32 on
// average, in the profile of the thread-per-key kernel). The warp reads the 64
// vectors with two loads per lane, once for all its keys. The shortcut needs a
// full bucket (no free slot to claim: a key not found goes to eviction); for a
// bucket with free slots each lane probes with insert_probe as before.
//
// Scope: that of ranked_victims.cuh (see use_ranked_victims), whose ranking it
// uses.

#pragma once

#include "kernels.cuh"
#include "ranked_victims.cuh"

#include <ATen/ATen.h>
#include <cub/cub.cuh>
#include <thrust/iterator/counting_iterator.h>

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

// Whether position e of the sorted words starts a group of equal bucket.
struct StartsGroup {
  const uint64_t *sorted;
  int index_bits;
  __device__ bool operator()(int64_t e) const {
    return e == 0 ||
           (sorted[e] >> index_bits) != (sorted[e - 1] >> index_bits);
  }
};

// The group of every bucket that has one (and of the bucket past the last, the
// keys that have none): where it starts and how many keys it has. A bucket
// without a group is never asked about.
static __global__ void describe_groups(const uint64_t *__restrict__ sorted,
                              int index_bits, int64_t batch,
                              const int *__restrict__ group_starts,
                              const int *__restrict__ num_groups,
                              int *__restrict__ bucket_start,
                              int *__restrict__ bucket_keys) {
  const int group = blockIdx.x * blockDim.x + threadIdx.x;
  if (group >= *num_groups)
    return;
  const int64_t begin = group_starts[group];
  const int64_t end = group + 1 < *num_groups ? group_starts[group + 1] : batch;
  const uint64_t bucket = sorted[begin] >> index_bits;
  bucket_start[bucket] = static_cast<int>(begin);
  bucket_keys[bucket] = static_cast<int>(end - begin);
}

// One block per group: the victims of the group's bucket, one for each key of the
// group (at most one for each slot of the bucket), at the group's place in the
// lists.
template <typename Table>
__global__ void __launch_bounds__(kThreads) rank_group_victims(
    Table table, const int32_t *__restrict__ pins,
    const uint64_t *__restrict__ sorted, int index_bits, int64_t batch,
    const int *__restrict__ group_starts, const int *__restrict__ num_groups,
    int *__restrict__ victim_slots, ScoreType *__restrict__ victim_scores) {
  const int group = blockIdx.x;
  if (group >= *num_groups)
    return;
  const int64_t begin = group_starts[group];
  const int64_t end = group + 1 < *num_groups ? group_starts[group + 1] : batch;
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

constexpr int kLanes = 32;

// Whether position e of the sorted words starts a chunk: the first key of its
// group, or kLanes keys after the start of the previous chunk of the group.
struct StartsChunk {
  const uint64_t *sorted;
  int index_bits;
  const int *bucket_start; // of the group of each bucket
  __device__ bool operator()(int64_t e) const {
    const uint64_t bucket = sorted[e] >> index_bits;
    return (e - bucket_start[bucket]) % kLanes == 0;
  }
};

// The digests of a bucket of 1024 slots in the registers of a warp: lane l holds
// those of the slots l * 16 .. +15 and 512 + l * 16 .. +15, four to a word as the
// bucket stores them. Called by all the lanes of a warp.
struct BucketDigests {
  uint32_t words[8];
};

template <typename DigestVector>
__device__ BucketDigests load_digest_vectors(const DigestVector *vectors) {
  const int lane = threadIdx.x & (kLanes - 1);
  const auto low = vectors[lane];
  const auto high = vectors[lane + kLanes];
  return {{low.x, low.y, low.z, low.w, high.x, high.y, high.z, high.w}};
}

template <typename Bucket>
__device__ const typename Bucket::DigestBuffer *digest_vectors(
    const Bucket &bucket) {
  typename Bucket::Iterator first_slot = 0;
  return reinterpret_cast<const typename Bucket::DigestBuffer *>(
      bucket.digests(first_slot));
}

template <typename Bucket>
__device__ BucketDigests load_digests(const Bucket &bucket) {
  return load_digest_vectors(digest_vectors(bucket));
}

// For the keys of a bucket, one in each lane (`count` lanes have one, the first
// ones), the slot each is in, or -1 when it is not in the bucket; the result is
// in the lane of the key. Called by all the lanes of a warp.
//
// A key is in the bucket iff a slot has its digest and its key. The warp
// compares the digest of each key with its own 32 and reads the keys of the
// slots that agree (a digest is a byte: about 4 slots agree by chance in a
// bucket of 1024).
template <typename Bucket>
__device__ int find_keys_in_bucket(const Bucket &bucket,
                                   const BucketDigests &digests,
                                   typename Bucket::KeyType key, int64_t hash,
                                   int count) {
  using AtomicKey = typename Bucket::AtomicKey;
  const unsigned all_lanes = 0xffffffffu;
  const int lane = threadIdx.x & (kLanes - 1);

  int mine = -1;
  for (int j = 0; j < count; ++j) {
    const auto key_j = __shfl_sync(all_lanes, key, j);
    const auto hash_j = __shfl_sync(all_lanes, hash, j);
    const uint32_t target =
        Bucket::digest_to_vector(Bucket::hashcode_to_digest(hash_j));
    int found = -1;
#pragma unroll
    for (int w = 0; w < 8; ++w) {
      int agree = Bucket::VectorComparator::compare(digests.words[w], target);
      int byte;
      while (found < 0 &&
             (byte = Bucket::VectorComparator::equal_index(agree)) >= 0) {
        const int slot = (w / 4) * 512 + lane * 16 + (w % 4) * 4 + byte;
        const auto in_slot = reinterpret_cast<AtomicKey *>(bucket.keys(slot))
                                 ->load(cuda::std::memory_order_relaxed);
        if (in_slot == key_j)
          found = slot;
      }
    }
    const unsigned hits = __ballot_sync(all_lanes, found >= 0);
    const int slot = __shfl_sync(all_lanes, found, hits ? __ffs(hits) - 1 : 0);
    if (lane == j)
      mine = hits ? slot : -1;
  }
  return mine;
}

// One warp for each chunk of at most kLanes keys of one bucket. Only a full
// bucket is probed by the warp; a bucket with free slots is left to
// insert_probe in each lane.
template <typename Table, typename KernelTraits>
__global__ void __launch_bounds__(kThreads) warp_insert_and_evict(
    Table table, int64_t const *__restrict__ table_bucket_offsets,
    int *__restrict__ bucket_sizes,
    typename Table::KeyType const *__restrict__ input_keys,
    int64_t const *__restrict__ table_ids,
    InsertResult *__restrict__ insert_results, IndexType *__restrict__ indices,
    ScoreType *__restrict__ score_input, int64_t *__restrict__ score_output,
    typename Table::KeyType **__restrict__ table_key_slots,
    CounterType *evicted_counter,
    typename Table::KeyType *__restrict__ evicted_keys,
    int64_t *__restrict__ evicted_scores,
    IndexType *__restrict__ evicted_indices,
    int64_t *__restrict__ evicted_table_ids, int32_t *__restrict__ counter,
    Table ovf_table, int *__restrict__ ovf_bucket_sizes,
    int32_t *__restrict__ ovf_counter,
    int64_t const *__restrict__ ovf_output_offsets, int64_t *refused,
    ranked_victims::SortedRankedEvictor evictor,
    const uint64_t *__restrict__ sorted, int index_bits,
    const int *__restrict__ chunk_starts, const int *__restrict__ num_chunks) {
  static_assert(KernelTraits::ThreadBlockDim == kThreads);
  using Bucket = typename Table::BucketType;
  using KeyType = typename Table::KeyType;
  using Evictor = ranked_victims::SortedRankedEvictor;
  static constexpr int BufferDim = KernelTraits::NumScorePerThread;
  const unsigned all_lanes = 0xffffffffu;

  const int64_t warp =
      (static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x) / kLanes;
  const int lane = threadIdx.x & (kLanes - 1);
  if (warp >= *num_chunks)
    return; // the same for all the lanes of the warp

  const int64_t begin = chunk_starts[warp];
  const uint64_t bucket_id = sorted[begin] >> index_bits;
  const int64_t group_end =
      evictor.bucket_start[bucket_id] + evictor.bucket_keys[bucket_id];
  const int count = static_cast<int>(
      begin + kLanes < group_end ? kLanes : group_end - begin);
  const bool mine = lane < count;
  const int64_t i =
      mine ? static_cast<int64_t>(sorted[begin + lane] &
                                  ((uint64_t{1} << index_bits) - 1))
           : 0;

  __shared__ ScoreType sm_scores[kThreads * BufferDim];

  // The shortcut: the bucket is full, and its digests can be read as vectors.
  // The lanes have to agree on it, and the size changes under other streams.
  bool full = false;
  if (bucket_id < table.num_buckets_) {
    const int size = __shfl_sync(
        all_lanes, lane == 0 ? bucket_sizes[bucket_id] : 0, 0);
    typename Bucket::Iterator first_slot = 0;
    full = size == table.bucket_capacity() && table.bucket_capacity() == 1024 &&
           (reinterpret_cast<uintptr_t>(
                table[bucket_id].digests(first_slot)) & 15) == 0;
  }

  ProbeOutcome<Bucket> probed;
  KeyType key = KeyType();
  int64_t hash = 0;
  if (mine) {
    key = input_keys[i];
    hash = Table::hash(key);
  }
  if (full) {
    Bucket bucket = table[bucket_id];
    const BucketDigests digests = load_digests(bucket);
    const int slot = find_keys_in_bucket(bucket, digests, key, hash, count);
    // As insert_probe: a key in the bucket is locked in its slot (Assign); a
    // key that is not goes to eviction (Init).
    probed.result = InsertResult::Init;
    probed.iter = hash % bucket.capacity();
    if (mine && slot >= 0) {
      typename Bucket::Iterator in_slot = slot;
      KeyType expected = key;
      if (bucket.try_lock(in_slot, expected)) {
        probed.result = InsertResult::Assign;
        probed.iter = in_slot;
      }
    }
  }

  PlacedKey<Table> placed;
  placed.evicted = false;
  if (mine) {
    placed = place_key<Table, KernelTraits, Evictor>(
        i, table, table_bucket_offsets, bucket_sizes, input_keys, table_ids,
        score_input, counter, ovf_table, ovf_bucket_sizes, ovf_counter,
        ovf_output_offsets, /*cur_ts=*/0, sm_scores, evictor,
        full ? &probed : nullptr);
    store_placed<Table, KernelTraits>(i, placed, insert_results, indices,
                                      score_output, table_key_slots, refused);
  }

  // The evictions of the warp get consecutive places in the output.
  const unsigned evicted = __ballot_sync(all_lanes, placed.evicted);
  CounterType first_out = 0;
  if (lane == 0 && evicted)
    first_out = atomicAdd(evicted_counter,
                          static_cast<CounterType>(__popc(evicted)));
  first_out = __shfl_sync(all_lanes, first_out, 0);
  if (placed.evicted)
    store_evicted<Table>(first_out + __popc(evicted & ((1u << lane) - 1)),
                         placed, table_ids[i], evicted_keys, evicted_scores,
                         evicted_indices, evicted_table_ids);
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

// A batch sorted by bucket: what the steps 1 to 3 (and, with `chunks`, the
// cutting into chunks) of the description above give.
struct SortedBatch {
  int index_bits = 0;
  int64_t max_groups = 0;   // an upper bound of the number of groups
  int64_t max_chunks = 0; // and of chunks
  at::Tensor sorted;      // [n] the words, by bucket
  at::Tensor group_starts;  // [max_groups] where each group starts (num_groups of them)
  at::Tensor num_groups;    // [1]
  // For each bucket, and one more for the keys that have none: where its group
  // starts in `sorted`, and how many keys it has (garbage for a bucket without
  // a group).
  at::Tensor bucket_start, bucket_keys;
  at::Tensor chunk_starts; // [max_chunks]
  at::Tensor num_chunks;   // [1]

  const uint64_t *words() const {
    return reinterpret_cast<const uint64_t *>(sorted.data_ptr());
  }
};

// Sorts the n keys of a batch by their bucket in `table`. False if the keys
// cannot be packed with their bucket into a word (nothing was launched).
template <typename Table>
bool sort_batch_by_bucket(const Table &table,
                          const int64_t *table_bucket_offsets,
                          const typename Table::KeyType *keys,
                          const int64_t *table_ids, int64_t n, bool chunks,
                          cudaStream_t stream, SortedBatch &batch) {
  constexpr int kBlock = 256;
  int bucket_bits = 0;
  if (n <= 0 || !can_pack(n, table.num_buckets_, batch.index_bits, bucket_bits))
    return false;
  const auto device = at::TensorOptions().device(at::kCUDA);
  const int64_t buckets = table.num_buckets_;
  batch.max_groups = std::min<int64_t>(n, buckets + 1);
  // A chunk starts a group or follows kLanes keys of a group.
  batch.max_chunks = std::min<int64_t>(n, batch.max_groups + n / kLanes);
  auto packed = at::empty({n}, device.dtype(at::kLong));
  batch.sorted = at::empty({n}, device.dtype(at::kLong));
  batch.group_starts = at::empty({batch.max_groups}, device.dtype(at::kInt));
  batch.num_groups = at::empty({1}, device.dtype(at::kInt));
  batch.bucket_start = at::empty({buckets + 1}, device.dtype(at::kInt));
  batch.bucket_keys = at::empty({buckets + 1}, device.dtype(at::kInt));
  if (chunks) {
    batch.chunk_starts = at::empty({batch.max_chunks}, device.dtype(at::kInt));
    batch.num_chunks = at::empty({1}, device.dtype(at::kInt));
  }
  auto *packed_ptr = reinterpret_cast<uint64_t *>(packed.data_ptr());
  auto *sorted_ptr = reinterpret_cast<uint64_t *>(batch.sorted.data_ptr());
  const int index_bits = batch.index_bits;

  pack_keys_by_bucket<Table><<<(n + kBlock - 1) / kBlock, kBlock, 0, stream>>>(
      table, table_bucket_offsets, n, keys, table_ids, index_bits, packed_ptr);

  const StartsGroup starts_group{sorted_ptr, index_bits};
  const StartsChunk starts_chunk{sorted_ptr, index_bits,
                                 batch.bucket_start.data_ptr<int>()};
  const auto positions = thrust::make_counting_iterator<int64_t>(0);
  size_t sort_bytes = 0, groups_bytes = 0, chunks_bytes = 0;
  cub::DeviceRadixSort::SortKeys(nullptr, sort_bytes, packed_ptr, sorted_ptr, n,
                                 index_bits, index_bits + bucket_bits, stream);
  cub::DeviceSelect::If(nullptr, groups_bytes, positions,
                        batch.group_starts.data_ptr<int>(),
                        batch.num_groups.data_ptr<int>(), n, starts_group, stream);
  if (chunks)
    cub::DeviceSelect::If(nullptr, chunks_bytes, positions,
                          batch.chunk_starts.data_ptr<int>(),
                          batch.num_chunks.data_ptr<int>(), n, starts_chunk,
                          stream);
  auto temp = at::empty(
      {static_cast<int64_t>(std::max({sort_bytes, groups_bytes, chunks_bytes}))},
      device.dtype(at::kByte));
  size_t bytes = sort_bytes;
  cub::DeviceRadixSort::SortKeys(temp.data_ptr(), bytes, packed_ptr, sorted_ptr,
                                 n, index_bits, index_bits + bucket_bits,
                                 stream);
  bytes = groups_bytes;
  cub::DeviceSelect::If(temp.data_ptr(), bytes, positions,
                        batch.group_starts.data_ptr<int>(),
                        batch.num_groups.data_ptr<int>(), n, starts_group, stream);
  describe_groups<<<(batch.max_groups + kBlock - 1) / kBlock, kBlock, 0, stream>>>(
      sorted_ptr, index_bits, n, batch.group_starts.data_ptr<int>(),
      batch.num_groups.data_ptr<int>(), batch.bucket_start.data_ptr<int>(),
      batch.bucket_keys.data_ptr<int>());
  if (chunks) {
    bytes = chunks_bytes;
    cub::DeviceSelect::If(temp.data_ptr(), bytes, positions,
                          batch.chunk_starts.data_ptr<int>(),
                          batch.num_chunks.data_ptr<int>(), n, starts_chunk,
                          stream);
  }
  return true;
}

} // namespace bucket_sorted_evict

} // namespace dyn_emb
