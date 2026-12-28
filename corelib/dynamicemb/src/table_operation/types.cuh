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

#pragma once

#include <array>
#include <cassert>
#include <cstdint>

#include "../murmur_hash.cuh"
#include <stddef.h>
#include <type_traits>
#include <utility>

#include <cuda/atomic>
#include <cuda/pipeline>
#include <cuda/std/semaphore>
#include <cuda_pipeline.h>
#include <cuda_runtime.h>

#include "score.cuh"

extern "C" __device__ size_t __cvta_generic_to_shared(const void *);

namespace dyn_emb {

using CounterType = int64_t;
using DigestType = uint8_t;
using IndexType = int64_t;

__forceinline__ __device__ int atomicAdd(int *address, int val) {
  return ::atomicAdd(address, val);
}

__device__ __forceinline__ CounterType atomicAdd(CounterType *address,
                                                 CounterType val) {
  return (CounterType)::atomicAdd((unsigned long long *)address,
                                  (unsigned long long)val);
}

// Cache backward may release pins on another stream during victim selection.
// Storage tables without a pin counter have no pinned slots.
__device__ __forceinline__ int32_t load_pin_count(const int32_t *pins,
                                                   int64_t slot) {
  if (!pins)
    return 0;
  // The counter is mutable, but eviction receives a read-only view.
  cuda::atomic_ref<int32_t, cuda::thread_scope_device> count(
      const_cast<int32_t &>(pins[slot]));
  return count.load(cuda::memory_order_relaxed);
}

enum class InsertResult : uint8_t {
  Insert,     // Insert into an empty slot.
  Reclaim,    // Insert into a reclaimed slot.
  Assign,     // Hit and assign.
  Evict,      // Evict a key and insert into the evicted slot.
  Duplicated, // Meet duplicated keys on the fly.
  Busy,       // Insert failed as all slots busy.
  Illegal, // The key is illagal key which means conflicts with reserved keys.
  Init,
};

__device__ __forceinline__ bool isInsertSuccess(InsertResult result) {
  if (static_cast<uint8_t>(result) <=
      static_cast<uint8_t>(InsertResult::Evict)) {
    return true;
  }
  return false;
}

// Select from double buffer.
// If i % 2 == 0, select buffer 0, else buffer 1.
__forceinline__ __device__ int same_buf(int i) { return (i & 0x01) ^ 0; }
// If i % 2 == 0, select buffer 1, else buffer 0.
__forceinline__ __device__ int diff_buf(int i) { return (i & 0x01) ^ 1; }

template <typename T, int N, int Stride,
          typename = std::enable_if_t<sizeof(T) * Stride <= 16>>
__forceinline__ __device__ void async_copy_bulk(T *dst, T const *src) {
  static_assert(N % Stride == 0);
  // dst = (ScoreType*)__cvta_generic_to_shared((void*)dst);
#pragma unroll
  for (int i = 0; i < N; i += Stride) {
    __pipeline_memcpy_async(dst + i, src + i, sizeof(T) * Stride);
  }
}

template <typename KeyType_,
          typename = std::enable_if_t<std::is_integral_v<KeyType_> &&
                                      sizeof(KeyType_) == 8>>
struct LinearBucket {

  __forceinline__ __device__ LinearBucket(uint8_t *storage, int64_t capacity,
                                          int64_t num_scores = 1)
      : storage_(storage), capacity_(capacity), num_scores_(num_scores) {}

  __forceinline__ __device__ LinearBucket() : LinearBucket(nullptr, 0, 1) {}

  /*
  Iterator:
  */
  using Iterator = int64_t;

  template <int64_t AlignSize>
  static __forceinline__ __device__ Iterator align(Iterator &iter) {
    // iter - (iter % AlignSize)
    constexpr int64_t MASK = ~(AlignSize - 1);
    return iter & MASK;
  }

  /*
  Keys:
  */
  using KeyType = KeyType_;
  using AtomicKey = cuda::atomic<KeyType, cuda::thread_scope_device>;

  static constexpr uint64_t EmptyKey = UINT64_C(0xFFFFFFFFFFFFFFFF);
  static constexpr uint64_t LockedKey = UINT64_C(0xFFFFFFFFFFFFFFFD);
  static constexpr uint64_t ReclaimKey = UINT64_C(0xFFFFFFFFFFFFFFFE);

  static constexpr uint64_t ReserveKeyMask = UINT64_C(0xFFFFFFFFFFFFFFFC);

  static __device__ __forceinline__ int64_t hash(uint64_t key) {
    // Shared avalanche, local tail: the mask keeps the result a non-negative
    // int64 so it can index a bucket without overflowing.
    return static_cast<int64_t>(murmur3_fmix64(key) & INT64_MAX);
  }

  static __device__ __forceinline__ KeyType empty_key() { return EmptyKey; }

  static __device__ __forceinline__ KeyType reclaimed_key() {
    return ReclaimKey;
  }

  static __device__ __forceinline__ DigestType empty_digest() {
    auto hashcode = hash(EmptyKey);
    return hashcode_to_digest(hashcode);
  }

  // What a slot an erase left reclaimed carries: the digest of the key it holds,
  // ReclaimKey, as every slot carries the digest of its own key (an empty slot
  // that of EmptyKey). Not the empty digest: a probe looking for a free slot takes
  // the slots with that digest as candidates and reads each one's key, so a
  // reclaimed slot posing as empty is a wasted read in every probe, and more of
  // them the more keys have been erased.
  static __device__ __forceinline__ DigestType reclaimed_digest() {
    auto hashcode = hash(ReclaimKey);
    return hashcode_to_digest(hashcode);
  }

  static __device__ __forceinline__ bool is_valid(uint64_t const &key) {
    return (key & ReserveKeyMask) != ReserveKeyMask;
  }

  __device__ __forceinline__ bool is_empty(Iterator &iter) const {
    auto key_slot = reinterpret_cast<AtomicKey *>(keys(iter));
    auto slot_key = key_slot->load(cuda::std::memory_order_relaxed);
    return slot_key == EmptyKey;
  }

  __device__ __forceinline__ bool is_locked(Iterator &iter) const {
    auto key_slot = reinterpret_cast<AtomicKey *>(keys(iter));
    auto slot_key = key_slot->load(cuda::std::memory_order_relaxed);
    return slot_key == LockedKey;
  }

  __device__ __forceinline__ bool try_lock(Iterator &iter, KeyType &key) {
    auto key_slot = reinterpret_cast<AtomicKey *>(keys(iter));
    return key_slot->compare_exchange_strong(
        key, static_cast<KeyType>(LockedKey), cuda::std::memory_order_acquire,
        cuda::std::memory_order_relaxed);
  }

  __device__ __forceinline__ void unlock(Iterator &iter, KeyType key) {
    auto key_slot = reinterpret_cast<AtomicKey *>(keys(iter));
    key_slot->store(key, cuda::std::memory_order_release);
  }

  /*
  Digest:
  */
  using DigestVector = uint32_t; // used for comparison
  using DigestBuffer = uint4;    // used for loading
  using ComparedResult = int;

  static constexpr int VectorDim = sizeof(DigestVector) / sizeof(DigestType);
  static constexpr int BufferDim = sizeof(DigestBuffer) / sizeof(DigestType);
  static constexpr int NumVectorPerBuffer =
      sizeof(DigestBuffer) / sizeof(DigestVector);

  struct VectorComparator {
    static __device__ __forceinline__ ComparedResult compare(DigestVector lhs,
                                                             DigestVector rhs) {
      // Perform a vectorized comparison by byte,
      // and if they are equal, set the corresponding byte in the result to
      // 0xff.
      ComparedResult cmp_result = __vcmpeq4(lhs, rhs);
      cmp_result &= 0x01010101;
      return cmp_result;
    }

    static __device__ __forceinline__ int
    equal_index(ComparedResult &cmp_result) {
      if (cmp_result == 0)
        return -1;
      // CUDA uses little endian,
      // and the lowest byte in register stores in the lowest address.
      uint32_t index = (__ffs(cmp_result) - 1) >> 3;
      cmp_result &= (cmp_result - 1);
      return index;
    }
  };

  static __device__ __forceinline__ DigestType
  hashcode_to_digest(int64_t hashcode) {
    return static_cast<DigestType>(hashcode >> 32);
  }

  static __device__ __forceinline__ DigestType key_to_digest(KeyType key) {
    auto hashcode = hash(key);
    return hashcode_to_digest(hashcode);
  }

  static __device__ __forceinline__ DigestVector
  digest_to_vector(DigestType digest) {
    return static_cast<DigestVector>(__byte_perm(digest, digest, 0x0000));
  }

  static __device__ __forceinline__ void
  digest_buffer_to_vector(DigestBuffer const &digest_buffer,
                          DigestVector digest_vec[NumVectorPerBuffer]) {
    digest_vec[0] = digest_buffer.x;
    digest_vec[1] = digest_buffer.y;
    digest_vec[2] = digest_buffer.z;
    digest_vec[3] = digest_buffer.w;
  }

  /*
  Scores:
  */
  static constexpr uint64_t EmptyScore = UINT64_C(0);
  static constexpr uint64_t MaxScore = UINT64_C(0xFFFFFFFFFFFFFFFF);
  using ScoreVector = uint4;
  static constexpr int NumScorePerVector =
      sizeof(ScoreVector) / sizeof(ScoreType);

  /*
   */
  static constexpr int KeyOffset = 0;
  static constexpr int DigestOffset = KeyOffset + sizeof(KeyType);
  static constexpr int ScoreOffset = DigestOffset + sizeof(DigestType);
  // Per-slot bytes for a single score column (num_scores == 1). Multi-column
  // tables size the score region as num_scores * sizeof(ScoreType); see the
  // num_scores overload of memory_usage().
  static constexpr int BucketBytes = ScoreOffset + sizeof(ScoreType);

  // Bytes occupied by one bucket of `size` slots. With num_scores > 1 the score
  // region holds num_scores words per key laid out AoS -- each key's words are
  // contiguous: [key0: w0..w_{n-1}][key1: w0..w_{n-1}]... -- matching the
  // scores(iter, k) accessor below (iter * num_scores_ + k). num_scores == 1
  // reproduces BucketBytes * size exactly.
  static __device__ __forceinline__ uint64_t
  memory_usage(int64_t size, int64_t num_scores = 1) {
    return (ScoreOffset + num_scores * sizeof(ScoreType)) * size;
  }

  __forceinline__ __device__ int64_t capacity() const { return capacity_; }

  __forceinline__ __device__ KeyType *keys(const Iterator &iter) const {
    return reinterpret_cast<KeyType *>(storage_ + KeyOffset * capacity_) + iter;
  }

  __forceinline__ __device__ DigestType *digests(const Iterator &iter) const {
    return reinterpret_cast<DigestType *>(storage_ + DigestOffset * capacity_) +
           iter;
  }

  // AoS layout: a key's num_scores_ score words are contiguous, so key `iter`'s
  // words start at iter * num_scores_. scores(iter) returns that base (word 0).
  __forceinline__ __device__ ScoreType *scores(const Iterator &iter) const {
    return reinterpret_cast<ScoreType *>(storage_ + ScoreOffset * capacity_) +
           iter * num_scores_;
  }

  // Score word k of key `iter`. Word 0 aliases scores(iter). For the LruLfu
  // 2-word layout: k==0 is the timestamp, k==1 is the frequency.
  __forceinline__ __device__ ScoreType *scores(const Iterator &iter,
                                               int64_t k) const {
    return reinterpret_cast<ScoreType *>(storage_ + ScoreOffset * capacity_) +
           iter * num_scores_ + k;
  }

  __forceinline__ __device__ int64_t num_scores() const { return num_scores_; }

  // The word eviction ranks by: the last score word (word 0 for single-score;
  // word 1 == frequency for the LruLfu 2-word layout). Kept in sync with the
  // reduction column reduce() scans.
  __forceinline__ __device__ ScoreType *
  reduction_score(const Iterator &iter) const {
    return scores(iter, num_scores_ - 1);
  }

  enum class ProbeResult : uint8_t {
    Init = 0,
    Existed = 1,
    Empty = 2,
    Exhausted = 3,
    Failed = 4,
    Absent = 5,
  };
  // Search a loaded 16-slot segment, in slot order. A digest match is only a
  // candidate: empty and live keys can share the same digest.
  __device__ __forceinline__ Iterator find_in_segment(
      DigestBuffer buffer, Iterator base, DigestVector digest, KeyType key) const {
    DigestVector words[NumVectorPerBuffer];
    digest_buffer_to_vector(buffer, words);
#pragma unroll
    for (int w = 0; w < NumVectorPerBuffer; ++w) {
      auto matches = VectorComparator::compare(words[w], digest);
      for (int i = VectorComparator::equal_index(matches); i >= 0;
           i = VectorComparator::equal_index(matches)) {
        Iterator slot = base + w * VectorDim + i;
        auto candidate = reinterpret_cast<const AtomicKey *>(keys(slot));
        if (candidate->load(cuda::std::memory_order_relaxed) == key) return slot;
      }
    }
    return -1;
  }

  /*
  Let iter and step have a state, and if they have been probed, they will not be
  probed again
  */
  template <int GroupSize = 1>
  __forceinline__ __device__ ProbeResult probe(KeyType key, Iterator &iter,
                                               int64_t &step) const {
    static_assert(GroupSize == 1);
    if (storage_ == nullptr or capacity_ == 0) {
      step = capacity_;
      return ProbeResult::Failed;
    }

    if (step == capacity_) {
      return ProbeResult::Exhausted;
    }

    auto hashcode = hash(key);
    auto digest = hashcode_to_digest(hashcode);
    auto digest_vec = digest_to_vector(digest);

    if (iter < 0 or iter > capacity_) {
      iter = hashcode % capacity_;
    }

    constexpr int Stride = BufferDim;
    iter = align<Stride>(iter);

    auto empty_digest = key_to_digest(EmptyKey);
    auto empty_vec = digest_to_vector(empty_digest);

    for (; step < capacity_; step += Stride) {
      const auto buffer = *reinterpret_cast<const DigestBuffer *>(digests(iter));
      auto slot = find_in_segment(buffer, iter, digest_vec, key);
      if (slot >= 0) {
        iter = slot;
        return ProbeResult::Existed;
      }
      slot = find_in_segment(buffer, iter, empty_vec, EmptyKey);
      if (slot >= 0) {
        iter = slot;
        return ProbeResult::Empty;
      }
      iter = (iter + Stride) % capacity_;
    }
    return ProbeResult::Exhausted;
  }

  template <int GroupSize, int BufferDim>
  __forceinline__ __device__ bool
  reduce(Iterator &dst_iter, KeyType &dst_key, ScoreType &dst_score,
         ScoreType *sm_buffers, int32_t const *__restrict__ counter,
         int64_t counter_offset) const {

    static_assert(GroupSize == 1);
    bool succeed = false;
    if (storage_ == nullptr or capacity_ == 0) {
      return false;
    }

    static constexpr int BulkDim = BufferDim / 2;
    static_assert(BulkDim == 4);
    // Defensive: reduce() is the single-score evictor; a num_scores_ == 2 (LruLfu)
    // table must evict through reduce_ranked() in the cubin. Fail loud on a
    // misrouted call instead of silently misreading the 2-word AoS layout.
    assert(num_scores_ == 1);

    static constexpr int Stride = NumScorePerVector;

    int rank = threadIdx.x;

    // reduce() is single-score only: one word per key, contiguous, so BulkDim
    // consecutive words == BulkDim consecutive keys. The LruLfu 2-word layout
    // (num_scores_ == 2) evicts through reduce_ranked() in the driver-launched
    // cubin, so it never reaches here (decision Q in the design doc); no
    // num_scores_ branch is needed.
    Iterator iter = 0;
    async_copy_bulk<ScoreType, BulkDim, Stride>(&sm_buffers[rank * BufferDim],
                                                scores(iter));
    __pipeline_commit();

    for (; iter < capacity_; iter += BulkDim) {
      if (iter < capacity_ - BulkDim) {
        async_copy_bulk<ScoreType, BulkDim, Stride>(
            &sm_buffers[rank * BufferDim] + diff_buf(iter / BulkDim) * BulkDim,
            scores(iter) + BulkDim);
      }
      __pipeline_commit();
      __pipeline_wait_prior(1);
      ScoreType temp_scores[Stride];
      ScoreType *src =
          sm_buffers + rank * BufferDim + same_buf(iter / BulkDim) * BulkDim;
#pragma unroll
      for (int k = 0; k < BulkDim; k += Stride) {
        *reinterpret_cast<ScoreVector *>(temp_scores) =
            *reinterpret_cast<ScoreVector *>(src + k);
#pragma unroll
        for (int j = 0; j < Stride; j += 1) {
          ScoreType temp_score = temp_scores[j];
          if (temp_score < dst_score) {
            auto temp_key_slot =
                reinterpret_cast<AtomicKey *>(keys(iter + k + j));

            auto temp_key =
                temp_key_slot->load(cuda::std::memory_order_relaxed);

            if (temp_key != LockedKey && temp_key != EmptyKey) {
              int64_t flat_idx = counter_offset + iter + k + j;
              if (load_pin_count(counter, flat_idx) > 0)
                continue;

              dst_iter = iter + k + j;
              dst_key = temp_key;
              dst_score = temp_score;
              succeed = true;
            }
          }
        }
      }
    }
    return succeed;
  }

  // Comparator-ranked eviction scan for the LruLfu 2-score layout. Same
  // async-prefetch pipeline as the num_scores==2 path of reduce(), but the
  // ranking is delegated to Comparator, which is handed a pointer to the key's
  // prefetched [ts, freq] pair IN SHARED MEMORY (so the bulk prefetch is
  // preserved). Tracks the Comparator::less() minimum. dst_score is set to the
  // winner's frequency (reduction word) for the caller's post-lock race check.
  // Used only by the LruLfu evict cubin (evict_lrulfu.cu); num_scores_ must be 2.
  template <typename Comparator, int GroupSize, int BufferDim>
  __forceinline__ __device__ bool
  reduce_ranked(Iterator &dst_iter, KeyType &dst_key, ScoreType &dst_score,
                ScoreType *sm_buffers, int32_t const *__restrict__ counter,
                int64_t counter_offset, uint64_t cur_ts) const {
    static_assert(GroupSize == 1);
    bool succeed = false;
    if (storage_ == nullptr or capacity_ == 0) {
      return false;
    }
    static constexpr int BulkDim = BufferDim / 2;
    static_assert(BulkDim == 4);
    assert(num_scores_ == 2); // ranked evictor is LruLfu-only (2-word AoS layout)
    static constexpr int Stride = NumScorePerVector; // 2 words == 1 key
    int rank = threadIdx.x;

    using Rank = typename Comparator::Rank;
    Comparator cmp;
    Rank dst_rank = Comparator::worst();

    const int64_t total_words = capacity_ * num_scores_;
    ScoreType *wbase = scores(Iterator(0));
    async_copy_bulk<ScoreType, BulkDim, Stride>(&sm_buffers[rank * BufferDim],
                                                wbase);
    __pipeline_commit();

    for (int64_t w = 0; w < total_words; w += BulkDim) {
      if (w < total_words - BulkDim) {
        async_copy_bulk<ScoreType, BulkDim, Stride>(
            &sm_buffers[rank * BufferDim] + diff_buf(w / BulkDim) * BulkDim,
            wbase + w + BulkDim);
      }
      __pipeline_commit();
      __pipeline_wait_prior(1);
      ScoreType *src =
          sm_buffers + rank * BufferDim + same_buf(w / BulkDim) * BulkDim;
#pragma unroll
      for (int k = 0; k < BulkDim; k += Stride) {
        // Shared-memory pointer to this key's [ts, freq] pair.
        const ScoreType *pair = src + k;
        Rank r = cmp.rank(pair, cur_ts);
        Iterator key_it = (w + k) / num_scores_;
        if (Comparator::less(r, dst_rank)) {
          auto temp_key = reinterpret_cast<AtomicKey *>(keys(key_it))
                              ->load(cuda::std::memory_order_relaxed);
          if (temp_key != LockedKey && temp_key != EmptyKey) {
            int64_t flat_idx = counter_offset + key_it;
            if (load_pin_count(counter, flat_idx) > 0)
              continue;
            dst_iter = key_it;
            dst_key = temp_key;
            dst_rank = r;
            dst_score = pair[1]; // frequency == reduction word
            succeed = true;
          }
        }
      }
    }
    return succeed;
  }

  uint8_t *__restrict__ storage_;
  int64_t capacity_;
  // Number of score columns per slot (>= 1). col0 drives eviction; columns
  // 1..num_scores_-1 are auxiliary and never participate in reduce().
  int64_t num_scores_ = 1;
};

// The bucket that `hashcode` belongs to in a logical table of `nb` buckets
// starting at `bkt_begin` of the fused storage: the one place this arithmetic
// is written on the device (`LinearBucketTable::home_bucket` and the
// bucketizer's `BucketizeFunctor` both call it), so the table kernels and the
// bucketizer cannot drift apart. Its routing twin is `hashed_shard`
// (sparse_block_bucketize_features.cu) and its host twin is
// `dynamicemb.key_ownership.owning_shard`; the three agree key for key.
//
// The key's global bucket is `(hashcode % global_cap) / bucket_capacity`, where
// `global_cap` is the capacity of the *whole* logical table across every shard
// (`global_capacities[t_id]`), so the set of keys that share a bucket does not
// depend on how many shards the table is split over. This rank's slice of that
// bucket range is `[r*nb, (r+1)*nb)`, hence the `% nb`, which also keeps a
// mis-routed key in range. With no global capacity (`global_capacities ==
// nullptr` or a non-positive entry) `global_cap` is the table's own capacity,
// `g < nb`, and the result is bit-identical to
// `bkt_begin + (hashcode % (nb * bucket_capacity)) / bucket_capacity`.
//
// Requires `nb > 0` and `hashcode >= 0` (the table's hash clears the sign bit).
__host__ __device__ __forceinline__ int64_t home_bucket_of(
    int64_t hashcode, int64_t bkt_begin, int64_t nb, int64_t bucket_capacity,
    int64_t const *__restrict__ global_capacities, int64_t t_id) {
  int64_t global_cap =
      global_capacities != nullptr ? global_capacities[t_id] : 0;
  if (global_cap <= 0)
    global_cap = nb * bucket_capacity;
  int64_t g = static_cast<int64_t>(static_cast<uint64_t>(hashcode) %
                                   static_cast<uint64_t>(global_cap)) /
              bucket_capacity;
  return bkt_begin + g % nb;
}

template <typename BucketType_> struct LinearBucketTable {
  using BucketType = BucketType_;
  using KeyType = typename BucketType::KeyType;

  // __host__ __device__ so the AoT path can build the table on the host (and
  // pass it by value) while the LruLfu evict cubin reconstructs it on the device
  // from the raw pointers in EvictParams. Just member init -- safe on both.
  __host__ __device__ LinearBucketTable()
      : storage_(nullptr), num_buckets_(0), bucket_capacity_(0),
        num_scores_(1), global_capacities_(nullptr) {}

  __host__ __device__ LinearBucketTable(
      uint8_t *storage, uint64_t num_buckets, int64_t bucket_capacity,
      int64_t num_scores = 1, int64_t const *global_capacities = nullptr)
      : storage_(storage), num_buckets_(num_buckets),
        bucket_capacity_(bucket_capacity), num_scores_(num_scores),
        global_capacities_(global_capacities) {}

  static __device__ __forceinline__ int64_t hash(uint64_t key) {
    return BucketType::hash(key);
  }

  __device__ __forceinline__ BucketType operator[](uint64_t idx) const {
    // assert(idx < num_buckets_);
    auto bucket_raw_data =
        storage_ + BucketType::memory_usage(bucket_capacity_, num_scores_) * idx;
    return BucketType(bucket_raw_data, bucket_capacity_, num_scores_);
  }

  __device__ __forceinline__ uint64_t capacity() const {
    return num_buckets_ * bucket_capacity_;
  }

  __device__ __forceinline__ int64_t bucket_capacity() const {
    return bucket_capacity_;
  }

  __device__ __forceinline__ int64_t num_scores() const { return num_scores_; }

  // Home bucket of `hashcode` inside logical table `t_id`; the arithmetic is
  // `home_bucket_of` above.
  //
  // Writes `*bkt_begin` (the table's first bucket) and `*table_cap` (its row
  // capacity, `nb * bucket_capacity`) always. Writes `*bucket_id` **only when
  // the table has buckets** (`*table_cap > 0`): for an empty table it is left
  // as the caller initialised it. A caller therefore has to initialise
  // `*bucket_id` (the callers in kernels.cuh set it to 0) and must not act on
  // the bucket it names unless `*table_cap > 0`.
  __device__ __forceinline__ void
  home_bucket(int64_t const *__restrict__ table_bucket_offsets, int64_t t_id,
              int64_t hashcode, int64_t *bucket_id, int64_t *bkt_begin,
              int64_t *table_cap) const {
    int64_t begin = table_bucket_offsets[t_id];
    int64_t nb = table_bucket_offsets[t_id + 1] - begin;
    *bkt_begin = begin;
    *table_cap = nb * bucket_capacity_;
    if (nb <= 0)
      return;
    *bucket_id = home_bucket_of(hashcode, begin, nb, bucket_capacity_,
                                global_capacities_, t_id);
  }

  __device__ __forceinline__ BucketType get_bucket(KeyType key) const {
    auto hashcode = hash(key);
    auto idx = hashcode / bucket_capacity_;
    auto bucket_raw_data =
        storage_ + BucketType::memory_usage(bucket_capacity_, num_scores_) * idx;
    return BucketType(bucket_raw_data, bucket_capacity_, num_scores_);
  }

  uint8_t *__restrict__ storage_;
  uint64_t num_buckets_;
  int64_t bucket_capacity_;
  int64_t num_scores_;
  // Per logical table: capacity (rows) of the whole table across all shards,
  // or nullptr / <= 0 for "this table's own capacity". See home_bucket().
  int64_t const *__restrict__ global_capacities_;
};

namespace table {
using Key = uint64_t;
using Bucket = LinearBucket<Key>;
using Table = LinearBucketTable<Bucket>;
} // namespace table

} // namespace dyn_emb
