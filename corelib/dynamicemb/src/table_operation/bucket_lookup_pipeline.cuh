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

#pragma once

#include "bucket_sorted_evict.cuh"

namespace dyn_emb {
namespace bucket_sorted_lookup {
namespace pipeline {

using bucket_sorted_evict::BucketDigests;
using bucket_sorted_evict::kLanes;

template <typename Key> struct Candidate {
  unsigned slots;
  Key first_key;
};

// Each lane owns 16 slots in each half of the 1024-slot bucket.
__device__ __forceinline__ int first_slot(unsigned slots) {
  const int bit = __ffs(slots) - 1;
  return (bit / 16) * 512 + (threadIdx.x % kLanes) * 16 + bit % 16;
}

template <typename Bucket>
__device__ __forceinline__ auto read_key(const Bucket &bucket, int slot) {
  using AtomicKey = typename Bucket::AtomicKey;
  return reinterpret_cast<AtomicKey *>(bucket.keys(slot))
      ->load(cuda::std::memory_order_relaxed);
}

template <typename Bucket>
__device__ __forceinline__ auto load_candidate(const Bucket &bucket,
                                               const BucketDigests &digests,
                                               uint32_t target) {
  Candidate<typename Bucket::KeyType> candidate{};
#pragma unroll
  for (int word = 0; word < 8; ++word) {
    const unsigned equal =
        Bucket::VectorComparator::compare(digests.words[word], target);
    // Each low bit in 0x01010101 flags a matching byte. Pack the four flags
    // into a nibble so all 32 digest matches can be enumerated together.
    candidate.slots |= ((equal * 0x01020408u) >> 24) << (4 * word);
  }
  if (candidate.slots)
    candidate.first_key = read_key(bucket, first_slot(candidate.slots));
  return candidate;
}

template <typename Bucket>
__device__ __forceinline__ int find_keys(const Bucket &bucket,
                                        const BucketDigests &digests,
                                        typename Bucket::KeyType key,
                                        int64_t hash, int count) {
  // warp_probe calls this for a nonempty chunk, with all lanes participating.
  constexpr unsigned all = 0xffffffffu;
  const auto digest = Bucket::digest_to_vector(Bucket::hashcode_to_digest(hash));
  auto pending = load_candidate(bucket, digests, __shfl_sync(all, digest, 0));
  int mine = -1;
  for (int j = 0; j < count; ++j) {
    auto candidate = pending;
    if (j + 1 < count)
      pending = load_candidate(bucket, digests, __shfl_sync(all, digest, j + 1));

    const auto query = __shfl_sync(all, key, j);
    int found = -1;
    auto value = candidate.first_key;
    while (candidate.slots) {
      const int slot = first_slot(candidate.slots);
      if (value == query) {
        found = slot;
        break;
      }
      candidate.slots &= candidate.slots - 1;
      if (candidate.slots)
        value = read_key(bucket, first_slot(candidate.slots));
    }
    const unsigned hits = __ballot_sync(all, found >= 0);
    const int slot = __shfl_sync(all, found, hits ? __ffs(hits) - 1 : 0);
    if (threadIdx.x % kLanes == j)
      mine = hits ? slot : -1;
  }
  return mine;
}

} // namespace pipeline
} // namespace bucket_sorted_lookup
} // namespace dyn_emb
