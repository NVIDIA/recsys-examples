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

#include <cstdlib>
#include <cstring>
#include <type_traits>

namespace dyn_emb {

namespace {

constexpr int kStorageBucketSize = 128;
constexpr int kStorageProbeLanes = 4;

// Each lane probes a 16-slot segment; the first decisive segment wins.
template <typename Bucket>
__device__ __forceinline__ int storage_probe_four(
    const cg::thread_block_tile<kStorageProbeLanes> &group, const Bucket &bucket,
    typename Bucket::KeyType key, int64_t hash) {
  constexpr int width = kStorageBucketSize;
  constexpr int stride = Bucket::BufferDim;
  static_assert(stride == 16);
  const auto digest = Bucket::digest_to_vector(Bucket::hashcode_to_digest(hash));
  const auto empty = Bucket::digest_to_vector(Bucket::key_to_digest(Bucket::EmptyKey));
  const int initial = (hash & (width - 1)) & ~(stride - 1);
  for (int round = 0; round < width; round += kStorageProbeLanes * stride) {
    const int base = (initial + round + group.thread_rank() * stride) & (width - 1);
    auto buffer = *reinterpret_cast<const typename Bucket::DigestBuffer *>(bucket.digests(base));
    int result = bucket.find_in_segment(buffer, base, digest, key);
    if (result < 0) {
      result = bucket.find_in_segment(buffer, base, empty, Bucket::EmptyKey) >= 0
                   ? kAbsent : kNotProbed;
    }
    const unsigned events = group.ballot(result != kNotProbed);
    if (events) return group.shfl(result, __ffs(events) - 1);
  }
  return kAbsent;
}

constexpr int kStorageWindow = 32;
constexpr int kStorageBlockSize = 256;

// Pack the low bit of each byte into four bits in probe order.
__device__ __forceinline__ unsigned pack_digest_matches(unsigned matches) {
  return (matches * 0x01020408u) >> 24;
}

template <bool SkipZero, typename Bucket>
__device__ __forceinline__ int storage_probe_shared32(
    const cg::thread_block_tile<kStorageProbeLanes> &group, const Bucket &bucket,
    typename Bucket::KeyType key, int64_t hash, typename Bucket::KeyType *staged) {
  constexpr int mask = kStorageBucketSize - 1;
  constexpr int per_lane = kStorageWindow / kStorageProbeLanes;
  static_assert(Bucket::VectorDim == 4 && per_lane == sizeof(uint2));
  const int lane = group.thread_rank();
  const int initial = (hash & mask) & ~(Bucket::BufferDim - 1);
  const auto digest = Bucket::digest_to_vector(Bucket::hashcode_to_digest(hash));
  const auto empty = Bucket::digest_to_vector(Bucket::key_to_digest(Bucket::EmptyKey));
  for (int round = 0; round < kStorageBucketSize; round += kStorageWindow) {
    const int start = initial + round;
    const int base = (start + lane * per_lane) & mask;
    const auto words = *reinterpret_cast<const uint2 *>(bucket.digests(base));
    const unsigned targets = pack_digest_matches(Bucket::VectorComparator::compare(words.x, digest))
        | (pack_digest_matches(Bucket::VectorComparator::compare(words.y, digest)) << 4);
    const unsigned empties = pack_digest_matches(Bucket::VectorComparator::compare(words.x, empty))
        | (pack_digest_matches(Bucket::VectorComparator::compare(words.y, empty)) << 4);
    unsigned candidates = (targets | empties) << (lane * per_lane);
    candidates |= group.shfl_xor(candidates, 1);
    candidates |= group.shfl_xor(candidates, 2);
    if constexpr (SkipZero) {
      // Uniform within the tile. No matching target or empty digest to verify.
      if (candidates == 0) continue;
    }

    // Each lane loads every fourth candidate slot in the window. Verification
    // below consumes contiguous slots, including keys staged by other lanes.
    unsigned loads = candidates & (0x11111111u << lane);
    while (loads) {
      const int offset = __ffs(loads) - 1;
      const auto *slot = reinterpret_cast<const typename Bucket::AtomicKey *>(
          bucket.keys((start + offset) & mask));
      staged[offset] = slot->load(cuda::std::memory_order_relaxed);
      loads &= loads - 1;
    }
    group.sync();

    int hit = kAbsent;
    bool saw_empty = false;
    for (unsigned pending = targets | empties; pending; pending &= pending - 1) {
      const int i = __ffs(pending) - 1;
      const auto candidate = staged[lane * per_lane + i];
      if ((targets & (1u << i)) && candidate == key) {
        hit = i;
        break;
      }
      if ((empties & (1u << i)) && candidate == Bucket::EmptyKey)
        saw_empty = true;
    }
    // A pair of lanes covers one segment. A hit in either lane beats an
    // empty in its partner; a decisive first segment stops the window.
    static_assert(2 * per_lane == Bucket::BufferDim);
    // Non-negative slots win over both sentinels. When both lanes see a
    // matching key, prefer the lower slot within this aligned segment.
    int event = hit >= 0 ? kStorageBucketSize - (base + hit)
                         : (saw_empty ? 0 : -1);
    event = max(event, group.shfl_xor(event, 1));
    const unsigned events = group.ballot(event >= 0);
    if (events) {
      const int first = group.shfl(event, (events & 3u) ? 0 : 2);
      return first ? kStorageBucketSize - first : kAbsent;
    }
    group.sync();  // All readers must finish before the next window reuses staged.
  }
  return kAbsent;
}

template <typename Table, ScorePolicyType Policy, bool StageCandidates,
          bool SkipZero = false, bool ExclusiveUnique = false>
__global__ void storage_lookup_four_lane_kernel(
    Table table, const int64_t *offsets,
    const typename Table::KeyType *keys, const int64_t *table_ids, int64_t count,
    ScoreType *score_input, int64_t *scores, bool *founds, IndexType *indices) {
  using Bucket = typename Table::BucketType;
  using Key = typename Table::KeyType;
  const int64_t thread = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  constexpr int keys_per_warp = 32 / kStorageProbeLanes;
  const auto group = cg::tiled_partition<kStorageProbeLanes>(cg::this_thread_block());
  const auto warp = cg::tiled_partition<32>(cg::this_thread_block());
  const int lane = warp.thread_rank();
  const int64_t base = (thread / 32) * keys_per_warp;
  if (base >= count) return;
  const int64_t i = base + lane;
  const bool owner = lane < keys_per_warp && i < count;
  const Key key = owner ? keys[i] : Key{};
  const int64_t hash = owner && Bucket::is_valid(key) ? Table::hash(key) : -1;
  int64_t bucket_id = -1, begin = 0, capacity = 0;
  if (hash >= 0)
    table.home_bucket(offsets, table_ids[i], hash, &bucket_id, &begin, &capacity);
  // Eight adjacent lanes own the inputs and outputs. Each group of four
  // receives one owner's query and sends the matching slot back to it.
  const int source = lane / kStorageProbeLanes;
  const auto probe_bucket = warp.shfl(bucket_id, source);
  const auto probe_key = warp.shfl(key, source);
  const auto probe_hash = warp.shfl(hash, source);
  int group_hit = kAbsent;
  if (probe_bucket >= 0) {
    if constexpr (StageCandidates) {
      __shared__ Key staged[kStorageBlockSize / kStorageProbeLanes][kStorageWindow];
      group_hit = storage_probe_shared32<SkipZero>(group, table[probe_bucket], probe_key, probe_hash,
                                         staged[threadIdx.x / kStorageProbeLanes]);
    } else {
      group_hit = storage_probe_four(group, table[probe_bucket], probe_key, probe_hash);
    }
  }
  const int hit = warp.shfl(group_hit, (lane % keys_per_warp) * kStorageProbeLanes);
  if (!owner) return;
  auto score = ScorePolicy<Policy>::get(score_input, i);
  IndexType slot = -1;
  if (hit >= 0) {
    auto bucket = table[bucket_id];
    const bool found = read_or_update_lookup_score<Policy, ExclusiveUnique>(bucket, key, hit, score);
    if (found) slot = (bucket_id - begin) * bucket.capacity() + hit;
  }
  scores[i] = static_cast<int64_t>(score);
  founds[i] = slot >= 0;
  indices[i] = slot;
}

// Each tile alternates between two candidate buffers for successive queries.
constexpr int kCandidateCapacity = 16;

template <typename Key>
struct StorageCandidates {
  Key keys[kCandidateCapacity];
  int slots[kCandidateCapacity];
};

template <typename Bucket>
__device__ __forceinline__ unsigned storage_digest_mask(
    typename Bucket::DigestBuffer buffer, uint32_t digest) {
  typename Bucket::DigestVector words[Bucket::NumVectorPerBuffer];
  Bucket::digest_buffer_to_vector(buffer, words);
  unsigned matches = 0;
#pragma unroll
  for (int w = 0; w < Bucket::NumVectorPerBuffer; ++w) {
    matches |= pack_digest_matches(Bucket::VectorComparator::compare(words[w], digest))
               << (w * Bucket::VectorDim);
  }
  return matches;
}

template <typename Bucket>
__device__ __forceinline__ unsigned storage_digest_mask(uint2 words, uint32_t digest) {
  return pack_digest_matches(Bucket::VectorComparator::compare(words.x, digest)) |
         (pack_digest_matches(Bucket::VectorComparator::compare(words.y, digest)) << 4);
}

template <typename Bucket>
__device__ __forceinline__ typename Bucket::KeyType storage_candidate_key(
    const Bucket &bucket, int slot) {
  const auto *p = reinterpret_cast<const typename Bucket::AtomicKey *>(bucket.keys(slot));
  return p->load(cuda::std::memory_order_relaxed);
}

// A group with more than 16 matches keeps the original per-lane digest masks.
// Every digest match remains reachable, even for a bucket with 128 collisions.
template <typename Bucket>
__device__ __noinline__ int verify_storage_overflow(
    const Bucket &bucket, typename Bucket::KeyType key, int base, unsigned matches) {
  for (; matches; matches &= matches - 1) {
    const int slot = base + __ffs(matches) - 1;
    if (storage_candidate_key(bucket, slot) == key) return slot;
  }
  return kAbsent;
}

template <typename Bucket>
__device__ __forceinline__ bool reachable_storage_hit(
    const Bucket &bucket, int64_t hash, int hit) {
  constexpr int stride = Bucket::BufferDim;
  constexpr int mask = kStorageBucketSize - 1;
  const int target_segment = hit & ~(stride - 1);
  const auto empty = Bucket::digest_to_vector(Bucket::empty_digest());
  for (int base = (hash & mask) & ~(stride - 1); base != target_segment;
       base = (base + stride) & mask) {
    const auto buffer = *reinterpret_cast<const typename Bucket::DigestBuffer *>(bucket.digests(base));
    if (bucket.find_in_segment(buffer, base, empty, Bucket::EmptyKey) >= 0)
      return false;
  }
  return true;
}

// A failed CAS rejects only that slot. Recheck the other digest matches
// against the live key with CAS, without retrying the contested slot.
template <typename Bucket>
__device__ __noinline__ typename Bucket::Iterator lock_other_storage_candidate(
    Bucket &bucket, typename Bucket::KeyType key, uint32_t digest, int64_t hash, int rejected) {
  for (int base = 0; base < kStorageBucketSize; base += Bucket::BufferDim) {
    const auto buffer = *reinterpret_cast<const typename Bucket::DigestBuffer *>(bucket.digests(base));
    unsigned matches = storage_digest_mask<Bucket>(buffer, digest);
    while (matches) {
      typename Bucket::Iterator slot = base + __ffs(matches) - 1;
      if (slot != rejected) {
        auto expected = key;
        if (reachable_storage_hit(bucket, hash, slot) && bucket.try_lock(slot, expected)) return slot;
      }
      matches &= matches - 1;
    }
  }
  return kAbsent;
}

template <typename Table, ScorePolicyType Policy, int Lanes, bool AsyncKeys = false>
__global__ void storage_lookup_pipeline_kernel(
    Table table, const int64_t *offsets, const typename Table::KeyType *keys,
    const int64_t *table_ids, int64_t count, ScoreType *score_input,
    int64_t *scores, bool *founds, IndexType *indices) {
  using Bucket = typename Table::BucketType;
  using Key = typename Table::KeyType;
  using DigestBuffer = std::conditional_t<Lanes == 16, uint2, typename Bucket::DigestBuffer>;
  static_assert(!AsyncKeys || Policy == ScorePolicyType::Const);
  static_assert(Lanes == 4 || Lanes == 8 || Lanes == 16);
  constexpr int digests_per_lane = kStorageBucketSize / Lanes;
  constexpr int digests_per_copy = sizeof(DigestBuffer) / sizeof(DigestType);
  constexpr int copies_per_lane = digests_per_lane / digests_per_copy;
  static_assert(copies_per_lane * digests_per_copy == digests_per_lane);
  constexpr int groups_per_block = kStorageBlockSize / Lanes;
  const auto group = cg::tiled_partition<Lanes>(cg::this_thread_block());
  const int lane = group.thread_rank();
  const int base = lane * digests_per_lane;
  const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i - lane >= count) return;
  const Key key = i < count ? keys[i] : Key{};
  const int64_t hash = i < count && Bucket::is_valid(key) ? Table::hash(key) : -1;
  int64_t bucket_id = -1, begin = 0, capacity = 0;
  if (hash >= 0)
    table.home_bucket(offsets, table_ids[i], hash, &bucket_id, &begin, &capacity);
  const auto digest = Bucket::digest_to_vector(Bucket::hashcode_to_digest(hash));
  auto score = i < count ? ScorePolicy<Policy>::get(score_input, i) : ScoreType{};
  bool acquired = false;
  typename Bucket::Iterator hit = kAbsent;
  __shared__ DigestBuffer digests[2][copies_per_lane][kStorageBlockSize];
  __shared__ StorageCandidates<Key> candidates[2][groups_per_block];
  int64_t copied_bucket = -1;
  unsigned previous_mask = 0;
  int previous_count = 0;

#pragma unroll 1
  for (int tick = 0; tick < Lanes + 3; ++tick) {
    const int copy_owner = tick % Lanes;
    const auto next_bucket = group.shfl(bucket_id, copy_owner);
    const bool copying = tick < Lanes && next_bucket >= 0;
    if (copying) {
      // Four lanes each issue two 16-byte copies before committing the bucket.
#pragma unroll
      for (int part = 0; part < copies_per_lane; ++part) {
        __pipeline_memcpy_async(&digests[tick & 1][part][threadIdx.x],
                                table[next_bucket].digests(base + part * digests_per_copy),
                                sizeof(DigestBuffer));
      }
    }
    __pipeline_commit();

    if (lane == tick - 3 && hit >= 0) {
      auto bucket = table[bucket_id];
      if constexpr (Policy == ScorePolicyType::Const) {
        score = *bucket.reduction_score(hit);
      } else {
        if (!acquired) hit = lock_other_storage_candidate(bucket, key, digest, hash, hit);
        if (hit >= 0) {
          score = ScorePolicy<Policy>::update(bucket.scores(hit), score);
          bucket.unlock(hit, key);
        } else {
          score = ScoreType{};
        }
      }
    }

    auto &next = candidates[tick & 1][threadIdx.x / Lanes];
    unsigned mask = 0;
    int total = 0;
    int deferred_index = -1;
    Key deferred_key{};
    if (copied_bucket >= 0) {
      // Two commits per tick: the previous digest can be consumed while its
      // successor and the previous candidate-copy group are outstanding.
      __pipeline_wait_prior(2);
      const auto query_digest = group.shfl(digest, tick - 1);
#pragma unroll
      for (int part = 0; part < copies_per_lane; ++part) {
        mask |= storage_digest_mask<Bucket>(digests[(tick ^ 1) & 1][part][threadIdx.x],
                                            query_digest) << (part * digests_per_copy);
      }
      const int n = __popc(mask);
      int prefix = n;
#pragma unroll
      for (int delta = 1; delta < Lanes; delta *= 2) {
        int other = group.shfl_up(prefix, delta);
        if (lane >= delta) prefix += other;
      }
      total = group.shfl(prefix, Lanes - 1);
      if (total <= kCandidateCapacity) {
        auto bucket = table[copied_bucket];
        int dest = prefix - n;
        for (unsigned p = mask; p; p &= p - 1, ++dest) {
          const int slot = base + __ffs(p) - 1;
          next.slots[dest] = slot;
          if constexpr (AsyncKeys) {
            __pipeline_memcpy_async(next.keys + dest, bucket.keys(slot), sizeof(Key));
          } else if (deferred_index < 0) {
            deferred_key = storage_candidate_key(bucket, slot);
            deferred_index = dest;
          } else {
            next.keys[dest] = storage_candidate_key(bucket, slot);
          }
        }
      }
    }
    __pipeline_commit();

    if (previous_count > 0) {
      const int owner = tick - 2;
      const auto target = group.shfl(key, owner);
      int match = kAbsent;
      if (previous_count <= kCandidateCapacity) {
        if constexpr (AsyncKeys) {
          __pipeline_wait_prior(2);
          group.sync();  // Consumers can read keys copied by another lane.
        }
        const auto &prev = candidates[(tick ^ 1) & 1][threadIdx.x / Lanes];
#pragma unroll
        for (int j = lane; j < kCandidateCapacity; j += Lanes) {
          if (j < previous_count && prev.keys[j] == target) match = prev.slots[j];
        }
      } else {
        const auto id = group.shfl(bucket_id, owner);
        match = verify_storage_overflow(table[id], target, base, previous_mask);
      }
      const unsigned votes = group.ballot(match >= 0);
      if (votes) {
        const int slot = group.shfl(match, __ffs(votes) - 1);
        if (lane == owner && reachable_storage_hit(table[bucket_id], hash, slot)) {
          hit = slot;
          if constexpr (Policy != ScorePolicyType::Const) {
            auto bucket = table[bucket_id];
            auto expected = key;
            acquired = bucket.try_lock(hit, expected);
          }
        }
      }
    }
    if constexpr (!AsyncKeys) {
      if (deferred_index >= 0) next.keys[deferred_index] = deferred_key;
    }
    group.sync();  // Publish candidate stores and finish reads before buffer reuse.
    copied_bucket = copying ? next_bucket : -1;
    previous_count = total;
    previous_mask = mask;
  }
  if (i < count) {
    const bool found = hit >= 0;
    founds[i] = found;
    indices[i] = found ? (bucket_id - begin) * kStorageBucketSize + hit : -1;
    scores[i] = static_cast<int64_t>(score);
  }
}

} // namespace

void table_lookup_single_score(
    at::Tensor table_storage, at::Tensor table_bucket_offsets,
    int64_t bucket_capacity, at::Tensor keys, at::Tensor table_ids,
    std::optional<at::Tensor> score_input, ScorePolicyType policy_type,
    at::Tensor score_output, at::Tensor founds, at::Tensor indices,
    int64_t num_scores, int64_t const *global_caps_ptr,
    bool sorted_lookup, bool four_lane_lookup, bool exclusive_unique) {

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

  constexpr int BLOCK_SIZE = kStorageBlockSize;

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
      if (four_lane_lookup) {
        constexpr int keys_per_block = BLOCK_SIZE / kStorageProbeLanes;
        const char *impl = std::getenv("DYNAMICEMB_STORAGE_LOOKUP_IMPL");
        // The caller selecting readonly_keys orders all writers to the key
        // array outside Const launches. A Const policy alone cannot ensure that.
        const bool async_keys4 = exclusive_unique && impl &&
                                 std::strcmp(impl, "pipeline4_readonly_keys") == 0;
        const bool use_pipeline4 =
            async_keys4 || (impl && std::strcmp(impl, "pipeline4") == 0);
        const bool async_keys8 = exclusive_unique && impl &&
                                 std::strcmp(impl, "pipeline8_readonly_keys") == 0;
        const bool async_keys16 = exclusive_unique && impl &&
                                  std::strcmp(impl, "pipeline16_readonly_keys") == 0;
        const bool use_pipeline16 =
            async_keys16 || (impl && std::strcmp(impl, "pipeline16") == 0);
        if (use_pipeline4 || use_pipeline16 || async_keys8 ||
            (impl && std::strcmp(impl, "pipeline8") == 0)) {
          auto kernel = use_pipeline16
                            ? storage_lookup_pipeline_kernel<Table, PolicyTypeV, 16>
                            : storage_lookup_pipeline_kernel<Table, PolicyTypeV, 8>;
          if (use_pipeline4)
            kernel = storage_lookup_pipeline_kernel<Table, PolicyTypeV, 4>;
          if constexpr (PolicyTypeV == ScorePolicyType::Const) {
            if (async_keys4)
              kernel = storage_lookup_pipeline_kernel<Table, PolicyTypeV, 4, true>;
            if (async_keys16)
              kernel = storage_lookup_pipeline_kernel<Table, PolicyTypeV, 16, true>;
            if (async_keys8)
              kernel = storage_lookup_pipeline_kernel<Table, PolicyTypeV, 8, true>;
          }
          kernel
              <<<(num_total + BLOCK_SIZE - 1) / BLOCK_SIZE, BLOCK_SIZE, 0, stream>>>(
                  table, table_bucket_offsets_ptr, keys_ptr, table_ids_ptr,
                  num_total, score_input_ptr, score_output_ptr, founds_ptr, indices_ptr);
          return;
        }
        // Keep the direct probe selectable for performance comparisons.
        auto kernel = impl && std::strcmp(impl, "direct") == 0
            ? storage_lookup_four_lane_kernel<Table, PolicyTypeV, false>
            : storage_lookup_four_lane_kernel<Table, PolicyTypeV, true>;
        const bool skip_zero_unlocked =
            impl && std::strcmp(impl, "shared32_skip_zero_unlocked") == 0;
        const bool skip_zero = skip_zero_unlocked ||
                               (impl && std::strcmp(impl, "shared32_skip_zero") == 0);
        if (skip_zero) kernel = storage_lookup_four_lane_kernel<Table, PolicyTypeV, true, true>;
        if constexpr (PolicyTypeV != ScorePolicyType::Const) {
          if (exclusive_unique &&
              (skip_zero_unlocked ||
               (impl && std::strcmp(impl, "shared32_unlocked") == 0))) {
            kernel = skip_zero
                ? storage_lookup_four_lane_kernel<Table, PolicyTypeV, true, true, true>
                : storage_lookup_four_lane_kernel<Table, PolicyTypeV, true, false, true>;
          }
        }
        kernel
            <<<(num_total + keys_per_block - 1) / keys_per_block, BLOCK_SIZE, 0, stream>>>(
                table, table_bucket_offsets_ptr, keys_ptr, table_ids_ptr,
                num_total, score_input_ptr, score_output_ptr, founds_ptr, indices_ptr);
        return;
      }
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
    bool sorted_lookup, const std::optional<at::Tensor> &pin_counter,
    bool exclusive_unique) {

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
      const auto launch = [&](auto exclusive) {
        constexpr bool Exclusive = decltype(exclusive)::value;
        if (bucket_sorted_lookup::launch_sorted_lookup<Table, PolicyTypeV, true, Exclusive>(
                table, table_bucket_offsets_ptr, keys_ptr, table_ids_ptr,
                num_total, founds_ptr, indices_ptr, score_input_ptr,
                score_output_ptr, ovf_table, ovf_output_offsets_ptr, sorted_lookup,
                stream, pins))
          return;
        table_lookup_kernel<Table, 1, PolicyTypeV, true, Exclusive>
            <<<(num_total + BLOCK_SIZE - 1) / BLOCK_SIZE, BLOCK_SIZE, 0,
               stream>>>(table, table_bucket_offsets_ptr, num_total, keys_ptr,
                         table_ids_ptr, founds_ptr, indices_ptr, score_input_ptr,
                         score_output_ptr, ovf_table, ovf_output_offsets_ptr,
                         pins);
      };
      if constexpr (PolicyTypeV == ScorePolicyType::GlobalTimer) {
        if (exclusive_unique) {
          launch(std::true_type{});
          return;
        }
      }
      launch(std::false_type{});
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
             bool sorted_lookup, std::optional<at::Tensor> pin_counter,
             bool four_lane_lookup, bool exclusive_unique) {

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
  TORCH_CHECK(!four_lane_lookup || (!use_overflow && bucket_capacity == kStorageBucketSize),
              "Four-lane lookup requires a 128-slot table without overflow");
  if (use_overflow) {
    table_lookup_with_overflow_single_score(
        table_storage, table_bucket_offsets, bucket_capacity, keys, table_ids,
        score_input, policy_type, score_output, founds, indices,
        ovf_storage.value(), ovf_bucket_capacity, ovf_output_offsets.value(),
        num_scores, global_caps_ptr, sorted_lookup, pin_counter, exclusive_unique);
  } else {
    table_lookup_single_score(table_storage, table_bucket_offsets,
                              bucket_capacity, keys, table_ids, score_input,
                              policy_type, score_output, founds, indices,
                              num_scores, global_caps_ptr, sorted_lookup, four_lane_lookup,
                              exclusive_unique);
  }

  return std::make_tuple(score_output, founds, indices);
}

} // namespace dyn_emb
