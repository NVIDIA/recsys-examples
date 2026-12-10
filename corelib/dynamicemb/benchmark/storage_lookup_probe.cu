// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "table_operation/kernels.cuh"

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <torch/extension.h>

#include <algorithm>
#include <type_traits>

namespace {

using Key = uint64_t;
using Bucket = dyn_emb::LinearBucket<Key>;
using Table = dyn_emb::LinearBucketTable<Bucket>;
constexpr auto kPolicy = dyn_emb::ScorePolicyType::GlobalTimer;
using Timer = dyn_emb::ScorePolicy<kPolicy>;
constexpr int kBucketSize = 128;
constexpr int kThreads = 256;

__device__ __forceinline__ int match_word(const Bucket &bucket, uint32_t word,
                                          uint32_t digest, Key key, int base) {
  int matches = Bucket::VectorComparator::compare(word, digest);
  for (int offset = Bucket::VectorComparator::equal_index(matches); offset >= 0;
       offset = Bucket::VectorComparator::equal_index(matches)) {
    const int slot = base + offset;
    const auto *candidate = reinterpret_cast<const Bucket::AtomicKey *>(
        bucket.keys(static_cast<Bucket::Iterator>(slot)));
    if (candidate->load(cuda::std::memory_order_relaxed) == key)
      return slot;
  }
  return dyn_emb::kAbsent;
}

template <int Lanes, typename Group>
__device__ __forceinline__ int
probe_group(const Group &group, const Bucket &bucket, Key key, int64_t hash) {
  // A 128-slot bucket has only eight 16-byte vectors. Use narrower loads for
  // bigger groups so every lane has a distinct part of the bucket to search.
  constexpr int kBytes = std::min(16, kBucketSize / Lanes);
  using DigestLoad = std::conditional_t<kBytes == 16, uint4,
      std::conditional_t<kBytes == 8, uint2, uint32_t>>;
  constexpr int kWords = kBytes / sizeof(uint32_t);
  const int initial = (hash & (kBucketSize - 1)) & ~(Bucket::BufferDim - 1);
  const auto digest = Bucket::digest_to_vector(Bucket::hashcode_to_digest(hash));
  const auto empty = Bucket::digest_to_vector(Bucket::key_to_digest(Bucket::EmptyKey));

  for (int round = 0; round < kBucketSize; round += Lanes * kBytes) {
    const int base = (initial + round + group.thread_rank() * kBytes) & (kBucketSize - 1);
    const auto packed = *reinterpret_cast<const DigestLoad *>(bucket.digests(base));
    uint32_t words[kWords];
    if constexpr (kWords == 4) {
      Bucket::digest_buffer_to_vector(packed, words);
    } else if constexpr (kWords == 2) {
      words[0] = packed.x;
      words[1] = packed.y;
    } else {
      words[0] = packed;
    }

    int hit = dyn_emb::kAbsent;
#pragma unroll
    for (int w = 0; w < kWords && hit < 0; ++w) {
      hit = match_word(bucket, words[w], digest, key, base + w * Bucket::VectorDim);
    }
    bool saw_empty = false;
    if (hit < 0) {
#pragma unroll
      for (int w = 0; w < kWords && !saw_empty; ++w) {
        saw_empty = match_word(bucket, words[w], empty, Bucket::EmptyKey,
                               base + w * Bucket::VectorDim) >= 0;
      }
    }
    const unsigned hits = group.ballot(hit >= 0);
    const unsigned events = hits | group.ballot(saw_empty);
    if (events) {
      constexpr int lanes_per_segment = Bucket::BufferDim / kBytes;
      const int first = (__ffs(events) - 1) & ~(lanes_per_segment - 1);
      const unsigned segment = ((1u << lanes_per_segment) - 1) << first;
      const unsigned winners = hits & segment;
      if (!winners) return dyn_emb::kAbsent;
      return group.shfl(hit, __ffs(winners) - 1);
    }
  }
  return dyn_emb::kAbsent;
}

template <int Lanes>
__global__ void storage_lookup_probe(Table table, const int64_t *offsets,
                                     const int64_t *rows, const Key *keys,
                                     const int64_t *table_ids, int64_t n,
                                     bool *found, int64_t *out) {
  const int64_t thread = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t i = thread / Lanes;
  if constexpr (Lanes == 1) {
    if (i >= n)
      return;
    const auto key = keys[i];
    const auto tid = table_ids[i];
    const auto hash = Bucket::is_valid(key) ? Table::hash(key) : -1;
    auto score = Timer::get(nullptr, i);
    Table no_overflow;
    const auto slot = dyn_emb::lookup_slot<Table, 1, kPolicy, false>(
        table, offsets, key, tid, hash, score, no_overflow, nullptr);
    found[i] = slot >= 0;
    out[i] = slot >= 0 ? rows[offsets[tid] * kBucketSize + slot] : -1;
  } else {
    auto group = cg::tiled_partition<Lanes>(cg::this_thread_block());
    if (i >= n)
      return;
    const bool leader = group.thread_rank() == 0;
    const auto key = group.shfl(leader ? keys[i] : Key{0}, 0);
    const int64_t hash = group.shfl(leader && Bucket::is_valid(key) ? Table::hash(key) : -1, 0);
    int64_t bucket_id = -1;
    dyn_emb::ScoreType score = 0;
    if (leader && hash >= 0) {
      int64_t begin = 0, capacity = 0;
      table.home_bucket(offsets, table_ids[i], hash, &bucket_id, &begin, &capacity);
      score = Timer::get(nullptr, i);
    }
    bucket_id = group.shfl(bucket_id, 0);
    int64_t row = -1;
    bool hit = false;
    if (bucket_id >= 0) {
      auto bucket = table[bucket_id];
      auto slot = static_cast<Bucket::Iterator>(
          probe_group<Lanes>(group, bucket, key, hash));
      Key expected = key;
      if (leader && slot >= 0 && bucket.try_lock(slot, expected)) {
        Timer::update(bucket.scores(slot), score);
        bucket.unlock(slot, key);
        row = rows[bucket_id * kBucketSize + slot];
        hit = true;
      }
    }
    if (leader) {
      found[i] = hit;
      out[i] = row;
    }
  }
}

void lookup(int lanes, const at::Tensor &storage, const at::Tensor &offsets,
            const at::Tensor &rows, const at::Tensor &keys,
            const at::Tensor &table_ids, const at::Tensor &found,
            const at::Tensor &result) {
  const int64_t n = keys.numel();
  if (n == 0)
    return;
  constexpr int kBucketBytes = kBucketSize * Bucket::BucketBytes;
  Table table(storage.data_ptr<uint8_t>(), storage.numel() / kBucketBytes,
              kBucketSize);
  const auto stream = at::cuda::getCurrentCUDAStream(keys.get_device()).stream();
  auto launch = [&](auto width) {
    constexpr int group = decltype(width)::value;
    constexpr int keys_per_block = kThreads / group;
    storage_lookup_probe<group>
        <<<(n + keys_per_block - 1) / keys_per_block, kThreads, 0, stream>>>(
            table, offsets.data_ptr<int64_t>(), rows.data_ptr<int64_t>(),
            reinterpret_cast<const Key *>(keys.data_ptr<int64_t>()),
            table_ids.data_ptr<int64_t>(), n, found.data_ptr<bool>(),
            result.data_ptr<int64_t>());
  };
  switch (lanes) {
  case 1: launch(std::integral_constant<int, 1>{}); break;
  case 2: launch(std::integral_constant<int, 2>{}); break;
  case 4: launch(std::integral_constant<int, 4>{}); break;
  case 8: launch(std::integral_constant<int, 8>{}); break;
  case 16: launch(std::integral_constant<int, 16>{}); break;
  case 32: launch(std::integral_constant<int, 32>{}); break;
  default: TORCH_CHECK(false, "invalid threads per key: ", lanes);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

} // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) { m.def("lookup", &lookup); }
