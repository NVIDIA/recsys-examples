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
#include "table.cuh"
#include <c10/cuda/CUDAGuard.h>
#include <cstdlib>
#include <cstring>

#ifdef DEMB_USE_PYBIND11

namespace dyn_emb {
namespace {

using Tensor = at::Tensor;
using OptionalTensor = std::optional<Tensor>;
using Key = uint64_t;
using Bucket = LinearBucket<Key>;
using Table = LinearBucketTable<Bucket>;
using TableLayout =
    std::tuple<Tensor, Tensor, int64_t, int64_t, OptionalTensor>;
using CacheLayout =
    std::tuple<TableLayout, Tensor, int64_t, Tensor, Tensor>;
using FrequencyAdmission = std::tuple<TableLayout, Tensor, int64_t>;
using ProbabilityAdmission = std::tuple<double, double, OptionalTensor>;

enum class AdmissionMode { Runtime, None, Probability, Frequency };
enum class StorageSchedule { Linear, Striped, ShortFirst };

StorageSchedule prefetch_storage_schedule() {
  const char *name = std::getenv("DEMB_PREFETCH_STORAGE_SCHEDULE");
  if (!name || std::strcmp(name, "linear") == 0)
    return StorageSchedule::Linear;
  if (std::strcmp(name, "striped") == 0)
    return StorageSchedule::Striped;
  TORCH_CHECK(std::strcmp(name, "short_first") == 0,
              "Expected DEMB_PREFETCH_STORAGE_SCHEDULE=linear, striped or short_first");
  return StorageSchedule::ShortFirst;
}

struct TableView {
  Table table;
  const int64_t *offsets = nullptr;
};

struct StorageView {
  TableView map;
  const int64_t *rows;

  __device__ int64_t row(int64_t tid, int64_t slot) const {
    if (slot < 0 || !rows)
      return slot;
    return rows[map.offsets[tid] * map.table.bucket_capacity() + slot];
  }
};

struct CacheView {
  TableView map;
  Table overflow;
  const int64_t *overflow_offsets;
  int32_t *pins;

  __device__ void pin(int64_t tid, int64_t slot) const {
    const auto main_capacity = overflow_offsets[tid];
    const int64_t flat =
        slot < main_capacity
            ? map.offsets[tid] * map.table.bucket_capacity() + slot
            : map.table.capacity() + tid * overflow.bucket_capacity() +
                  (slot - main_capacity);
    atomicAdd(pins + flat, 1);
  }
};

struct AdmissionView {
  TableView counter;
  int *bucket_sizes = nullptr;
  const int64_t *frequencies = nullptr;
  int64_t threshold = 0;
  float probability = 0;
  float log_miss = 0;
  const float *draws = nullptr;
  Key **locked_slots = nullptr;
  Key *admitted_keys = nullptr;
  bool *admitted = nullptr;
  int64_t *scores = nullptr;

  static constexpr int kScoresPerThread = 8;

  __device__ int64_t frequency(int64_t i) const {
    return frequencies ? frequencies[i] : 1;
  }

  __device__ ScoreType count(Key key, int64_t tid, int64_t hash, ScoreType score,
                             Key *&locked, ScoreType *scratch) const {
    if (hash < 0)
      return score;
    int64_t bucket_id = 0, first_bucket = 0, capacity = 0;
    counter.table.home_bucket(counter.offsets, tid, hash, &bucket_id,
                              &first_bucket, &capacity);
    if (capacity == 0)
      return score;

    auto bucket = counter.table[bucket_id];
    auto iter = Bucket::Iterator(hash % bucket.capacity());
    InsertResult result;
    insert_probe<1>(bucket, key, bucket_sizes, bucket_id, iter, &iter, &result);
    using Policy = ScorePolicy<ScorePolicyType::Accumulate>;
    insert<1, kScoresPerThread, Policy, DefaultEvictor>(
        bucket, key, score, bucket_sizes, bucket_id, iter, scratch, result,
        &iter, &result, static_cast<Key *>(nullptr), nullptr, nullptr, 0, 0);
    if (isInsertSuccess(result)) {
      score = Policy::update(bucket.scores(iter), score);
      locked = bucket.keys(iter);
    }
    return score;
  }

  __device__ void decide_frequency(int64_t i, Key key, int64_t tid, int64_t hash,
                                   bool storage_hit, ScoreType *scratch) const {
    auto total = frequency(i);
    Key *locked = nullptr;
    bool accepted = false;
    if (!storage_hit) {
      total = static_cast<int64_t>(
          count(key, tid, hash, static_cast<ScoreType>(total), locked, scratch));
      accepted = total >= threshold;
    }
    locked_slots[i] = locked;
    admitted_keys[i] = accepted ? key : Bucket::empty_key();
    if (scores)
      scores[i] = total;
    admitted[i] = accepted;
  }

  __device__ void decide_probability(int64_t i, bool storage_hit) const {
    bool accepted = false;
    if (!storage_hit) {
      if (draws) {
        const float limit = frequencies
                                ? -expm1f(fmaxf(1.0f, float(frequency(i))) * log_miss)
                                : probability;
        accepted = draws[i] < limit;
      } else {
        accepted = probability >= 1.0f;
      }
    }
    admitted[i] = accepted;
  }

  template <AdmissionMode Mode>
  __device__ void decide(int64_t i, Key key, int64_t tid, int64_t hash,
                         bool storage_hit, ScoreType *scratch) const {
    if constexpr (Mode == AdmissionMode::Frequency) {
      decide_frequency(i, key, tid, hash, storage_hit, scratch);
    } else if constexpr (Mode == AdmissionMode::Probability) {
      decide_probability(i, storage_hit);
    } else if constexpr (Mode == AdmissionMode::Runtime) {
      if (bucket_sizes)
        decide_frequency(i, key, tid, hash, storage_hit, scratch);
      else if (admitted)
        decide_probability(i, storage_hit);
    }
  }
};

struct SortedKeys {
  const uint64_t *words = nullptr;
  int index_bits = 0;
  const int *chunk_starts = nullptr;
  const int *num_chunks = nullptr;
  const int *bucket_start = nullptr;
  const int *bucket_keys = nullptr;
};

struct LookupOutput {
  bool *storage_found;
  int64_t *storage_rows;
  bool *cache_found;
  int64_t *cache_slots;
};

template <ScorePolicyType Policy, AdmissionMode Mode = AdmissionMode::Runtime>
__device__ __forceinline__ void lookup_backing(
    StorageView &backing, const AdmissionView &admission, int64_t i, Key key,
    int64_t tid, int64_t hash, ScoreType *score_input, const LookupOutput &out,
    ScoreType *counter_scratch) {
  auto score = ScorePolicy<Policy>::get(score_input, i);
  Table no_overflow;
  const auto slot = lookup_slot<Table, 1, Policy, false>(
      backing.map.table, backing.map.offsets, key, tid, hash, score,
      no_overflow, nullptr);
  out.storage_found[i] = slot >= 0;
  out.storage_rows[i] = backing.row(tid, slot);

  // Counter slots stay locked until the whole batch finishes counting.
  admission.decide<Mode>(i, key, tid, hash, slot >= 0, counter_scratch);
}

__device__ __forceinline__ void lookup_cache(
    CacheView &cache, int64_t i, Key key, int64_t tid, int64_t hash,
    int probed_slot, const LookupOutput &out) {
  constexpr auto policy = ScorePolicyType::GlobalTimer;
  auto score = ScorePolicy<policy>::get(nullptr, i);
  const auto slot = lookup_slot<Table, 1, policy, true>(
      cache.map.table, cache.map.offsets, key, tid, hash, score,
      cache.overflow, cache.overflow_offsets, probed_slot);
  if (slot >= 0)
    cache.pin(tid, slot);
  out.cache_found[i] = slot >= 0;
  out.cache_slots[i] = slot;
}

template <ScorePolicyType BackingPolicy, bool Sorted>
__global__ void inclusive_lookup_kernel(
    StorageView backing, CacheView cache, AdmissionView admission,
    const Key *keys, const int64_t *table_ids, ScoreType *score_input,
    int64_t count, LookupOutput out, SortedKeys sorted) {
  extern __shared__ ScoreType counter_scratch[];
  int probed_cache_slot = kNotProbed;
  int64_t hash = -1;
  int64_t i;
  if constexpr (Sorted) {
    i = bucket_sorted_lookup::warp_probe(
        cache.map.table, keys, sorted.words, sorted.index_bits,
        sorted.chunk_starts, sorted.num_chunks, sorted.bucket_start,
        sorted.bucket_keys, probed_cache_slot, hash);
    if (i < 0)
      return;
  } else {
    i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= count)
      return;
    if (Bucket::is_valid(keys[i]))
      hash = Table::hash(keys[i]);
  }

  const Key key = keys[i];
  const int64_t tid = table_ids[i];
  lookup_backing<BackingPolicy>(backing, admission, i, key, tid, hash,
                               score_input, out, counter_scratch);
  lookup_cache(cache, i, key, tid, hash, probed_cache_slot, out);
}

// Number of 32-key storage tasks assigned before this cache chunk boundary.
__device__ __forceinline__ int storage_prefix(unsigned boundary, unsigned tasks,
                                              unsigned chunks) {
  const uint64_t product = uint64_t(boundary) * tasks;
  if (product <= UINT32_MAX)
    return static_cast<unsigned>(product) / chunks;
  return product / chunks;
}

template <StorageSchedule Schedule>
__device__ __forceinline__ int assigned_storage_warp(
    int warp, int lane, int chunks, int64_t count, const int *chunk_starts) {
  constexpr int lanes = bucket_sorted_lookup::kLanes;
  constexpr int warps = bucket_sorted_lookup::kThreads / lanes;
  const int tasks = (count + lanes - 1) / lanes;
  // Each lane group reads consecutive original keys. Since one cache chunk
  // has at most 32 keys, tasks <= chunks and every warp takes at most one task.
  const int local = warp % warps;
  const int first = Schedule == StorageSchedule::Striped ? warp : warp - local;
  const int width = Schedule == StorageSchedule::Striped ? 1 : min(warps, chunks - first);
  const unsigned boundary = lane == 0 ? first : first + width;
  const int prefix = lane < 2 ? storage_prefix(boundary, tasks, chunks) : 0;
  const int start = __shfl_sync(0xffffffffu, prefix, 0);
  const int end = __shfl_sync(0xffffffffu, prefix, 1);
  int rank = 0;
  if constexpr (Schedule == StorageSchedule::ShortFirst) {
    // Lanes [0, width] read the block's chunk boundaries. Rank our chunk
    // by (length, local warp ID) without shared memory or a block barrier.
    static_assert(warps < lanes);
    const int begin = lane <= width && lane < chunks - first
                          ? chunk_starts[first + lane]
                          : static_cast<int>(count);
    const int length = __shfl_down_sync(0xffffffffu, begin, 1) - begin;
    const int mine = __shfl_sync(0xffffffffu, length, local);
    const bool before = lane < width && (length < mine || (length == mine && lane < local));
    rank = __popc(__ballot_sync(0xffffffffu, before));
  }
  return start + rank < end ? start + rank : -1;
}

template <ScorePolicyType BackingPolicy, AdmissionMode Mode, StorageSchedule Schedule>
__global__ void __launch_bounds__(bucket_sorted_lookup::kThreads, 3)
inclusive_prefetch_kernel(
    StorageView backing, CacheView cache, AdmissionView admission,
    const Key *keys, const int64_t *table_ids, ScoreType *score_input,
    int64_t count, LookupOutput out, SortedKeys sorted) {
  using DigestVector = Bucket::DigestBuffer;
  constexpr int lanes = bucket_sorted_lookup::kLanes;
  constexpr int warps_per_block = bucket_sorted_lookup::kThreads / lanes;
  static_assert(2 * lanes * sizeof(DigestVector) == 1024);
  __shared__ DigestVector staged[warps_per_block][2 * lanes];
  extern __shared__ ScoreType counter_scratch[];

  const int64_t linear = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t warp = linear / lanes;
  const int lane = threadIdx.x % lanes;
  const int chunks = *sorted.num_chunks;
  if constexpr (Schedule != StorageSchedule::Linear) {
    if (warp >= chunks)
      return;
  }
  int64_t begin = 0;
  uint64_t bucket_id = cache.map.table.num_buckets_;
  if (warp < chunks) {
    begin = sorted.chunk_starts[warp];
    bucket_id = sorted.words[begin] >> sorted.index_bits;
  }
  Bucket bucket;
  const DigestVector *digests = nullptr;
  if (bucket_id < cache.map.table.num_buckets_) {
    bucket = cache.map.table[bucket_id];
    const auto *vectors = bucket_sorted_evict::digest_vectors(bucket);
    if ((reinterpret_cast<uintptr_t>(vectors) & (alignof(DigestVector) - 1)) == 0)
      digests = vectors;
  }
  auto *tile = staged[threadIdx.x / lanes];
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  if (digests) {
    __pipeline_memcpy_async(tile + lane, digests + lane, sizeof(DigestVector));
    __pipeline_memcpy_async(tile + lanes + lane, digests + lanes + lane,
                            sizeof(DigestVector));
    __pipeline_commit();
  }
#endif

  // Storage and admission use the unpermuted batch for coalesced input and
  // result accesses. Only the cache probe needs the sorted bucket groups.
  int64_t index = linear;
  if constexpr (Schedule != StorageSchedule::Linear) {
    const int task = assigned_storage_warp<Schedule>(warp, lane, chunks, count,
                                                     sorted.chunk_starts);
    index = int64_t(task) * lanes + lane;
  }
  if (index >= 0 && index < count) {
    const Key key = keys[index];
    const int64_t hash = Bucket::is_valid(key) ? Table::hash(key) : -1;
    lookup_backing<BackingPolicy, Mode>(backing, admission, index, key,
                                       table_ids[index], hash, score_input, out,
                                       counter_scratch);
  }

  if (warp >= chunks)
    return;
  const int64_t end = warp + 1 < chunks ? sorted.chunk_starts[warp + 1] : count;
  const int warp_keys = end - begin;
  const bool mine = lane < warp_keys;
  const int64_t i = mine ? sorted.words[begin + lane] &
                               ((uint64_t{1} << sorted.index_bits) - 1)
                         : 0;
  const Key key = mine ? keys[i] : Key{};
  const int64_t hash = mine && Bucket::is_valid(key) ? Table::hash(key) : -1;

  int slot = kNotProbed;
  if (digests) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    __pipeline_wait_prior(0);
    __syncwarp();
    digests = tile;
#endif
    slot = bucket_sorted_evict::find_keys_in_bucket(
        bucket, bucket_sorted_evict::load_digest_vectors(digests), key,
        hash < 0 ? 0 : hash, warp_keys);
  }
  if (mine)
    lookup_cache(cache, i, key, table_ids[i], hash, slot, out);
}

const Tensor &vector_on(const Tensor &t, const c10::Device &device,
                        at::ScalarType dtype, int64_t length, const char *name) {
  TORCH_CHECK(t.device() == device && t.scalar_type() == dtype && t.dim() == 1 &&
                  t.is_contiguous() && (length < 0 || t.numel() == length),
              "invalid inclusive lookup ", name);
  return t;
}

Table make_table(const Tensor &bytes, int64_t width, int64_t scores,
                 const c10::Device &device, const int64_t *global = nullptr) {
  vector_on(bytes, device, at::kByte, -1, "table");
  TORCH_CHECK(width > 0 && (scores == 1 || scores == 2), "invalid table layout");
  const int64_t bucket_bytes =
      (Bucket::ScoreOffset + scores * sizeof(ScoreType)) * width;
  TORCH_CHECK(bytes.numel() % bucket_bytes == 0, "incomplete lookup bucket");
  return {bytes.data_ptr<uint8_t>(), uint64_t(bytes.numel() / bucket_bytes),
          width, scores, global};
}

int64_t table_capacity(const Table &table) {
  return table.num_buckets_ * table.bucket_capacity_;
}

TableView make_view(const TableLayout &layout, const c10::Device &device,
                    int64_t tables) {
  const auto &[bytes, offsets, width, scores, global] = layout;
  vector_on(offsets, device, at::kLong, tables + 1, "bucket offsets");
  if (global)
    vector_on(*global, device, at::kLong, tables, "global capacities");
  return {make_table(bytes, width, scores, device,
                     global_capacities_ptr(global, offsets)),
          offsets.data_ptr<int64_t>()};
}

std::tuple<Tensor, Tensor, Tensor, Tensor, OptionalTensor, OptionalTensor>
inclusive_lookup(const Tensor &keys, const Tensor &table_ids,
                 const TableLayout &backing_layout, const OptionalTensor &rows,
                 const OptionalTensor &score_input, ScorePolicyType backing_policy,
                 const CacheLayout &cache_layout, bool prefer_sorted,
                 const OptionalTensor &frequencies,
                 const std::optional<FrequencyAdmission> &frequency_admission,
                 const std::optional<ProbabilityAdmission> &probability_admission,
                 bool return_frequency_scores, bool prefetch_cache) {
  TORCH_CHECK(keys.is_cuda() && keys.dim() == 1 && keys.is_contiguous() &&
                  (keys.scalar_type() == at::kLong || keys.scalar_type() == at::kUInt64),
              "inclusive lookup needs a CUDA int64 or uint64 key vector");
  const auto device = keys.device();
  const c10::cuda::CUDAGuard guard(device);
  const int64_t n = keys.numel();
  vector_on(table_ids, device, at::kLong, n, "table IDs");
  const int64_t tables = std::get<1>(backing_layout).numel() - 1;
  TORCH_CHECK(tables > 0, "inclusive lookup needs at least one table");
  const auto backing = make_view(backing_layout, device, tables);
  if (rows)
    vector_on(*rows, device, at::kLong, table_capacity(backing.table), "storage rows");

  const auto &[cache_main, overflow, overflow_width, overflow_offsets, pins] = cache_layout;
  auto cache = make_view(cache_main, device, tables);
  TORCH_CHECK(cache.table.num_scores_ == 1, "inclusive cache needs one timestamp");
  const auto overflow_table = make_table(overflow, overflow_width, 1, device);
  vector_on(overflow_offsets, device, at::kLong, tables, "overflow offsets");
  vector_on(pins, device, at::kInt,
            table_capacity(cache.table) + table_capacity(overflow_table), "cache pins");

  ScoreType *scores_in = nullptr;
  if (score_input) {
    const auto dtype = score_input->scalar_type();
    TORCH_CHECK(dtype == at::kLong || dtype == at::kUInt64, "invalid lookup scores");
    scores_in = reinterpret_cast<ScoreType *>(
        vector_on(*score_input, device, dtype, n, "scores").data_ptr());
  }
  TORCH_CHECK(scores_in || backing_policy == ScorePolicyType::Const ||
                  backing_policy == ScorePolicyType::GlobalTimer ||
                  backing_policy == ScorePolicyType::Flag,
              "the backing score policy needs a score input");

  TORCH_CHECK(!(frequency_admission && probability_admission) &&
                  (!return_frequency_scores || frequency_admission),
              "invalid admission layout");
  AdmissionView admission;
  OptionalTensor admitted, admitted_scores;
  Tensor locked_slots, accepted_keys;
  if (frequencies)
    admission.frequencies =
        vector_on(*frequencies, device, at::kLong, n, "frequencies").data_ptr<int64_t>();
  const auto bool_options = keys.options().dtype(at::kBool);
  const auto index_options = keys.options().dtype(at::kLong);
  if (frequency_admission || probability_admission) {
    admitted = at::empty({n}, bool_options);
    admission.admitted = admitted->data_ptr<bool>();
  }
  if (frequency_admission) {
    const auto &[layout, bucket_sizes, threshold] = *frequency_admission;
    admission.counter = make_view(layout, device, tables);
    TORCH_CHECK(admission.counter.table.num_scores_ == 1, "invalid counter layout");
    admission.bucket_sizes = vector_on(
        bucket_sizes, device, at::kInt, admission.counter.table.num_buckets_,
        "admission bucket sizes").data_ptr<int>();
    admission.threshold = threshold;
    locked_slots = at::empty({n}, index_options);
    accepted_keys = at::empty_like(keys);
    admission.locked_slots = reinterpret_cast<Key **>(locked_slots.data_ptr());
    admission.admitted_keys = reinterpret_cast<Key *>(accepted_keys.data_ptr());
    if (return_frequency_scores) {
      admitted_scores = at::empty({n}, index_options);
      admission.scores = admitted_scores->data_ptr<int64_t>();
    }
  } else if (probability_admission) {
    const auto &[probability, log_miss, draws] = *probability_admission;
    admission.probability = probability;
    admission.log_miss = log_miss;
    if (draws)
      admission.draws =
          vector_on(*draws, device, at::kFloat, n, "admission draws").data_ptr<float>();
  }

  auto backing_hits = at::empty({n}, bool_options);
  auto backing_rows = at::empty({n}, index_options);
  auto cache_hits = at::empty({n}, bool_options);
  auto cache_slots = at::empty({n}, index_options);

  if (n > 0) {
    const auto *key_bits = reinterpret_cast<const Key *>(keys.data_ptr());
    const auto *tids = table_ids.data_ptr<int64_t>();
    const auto stream = at::cuda::getCurrentCUDAStream(device.index()).stream();
    const StorageView backing_view{backing, rows ? rows->data_ptr<int64_t>() : nullptr};
    const CacheView cache_view{cache, overflow_table, overflow_offsets.data_ptr<int64_t>(),
                               pins.data_ptr<int32_t>()};
    const LookupOutput out{backing_hits.data_ptr<bool>(), backing_rows.data_ptr<int64_t>(),
                           cache_hits.data_ptr<bool>(), cache_slots.data_ptr<int64_t>()};

    constexpr int block = bucket_sorted_lookup::kThreads;
    constexpr int warps = block / bucket_sorted_lookup::kLanes;
    const int64_t blocks = (n + block - 1) / block;
    const auto scratch_bytes = frequency_admission
        ? block * AdmissionView::kScoresPerThread * sizeof(ScoreType)
        : 0;
    bucket_sorted_evict::SortedBatch sorted;
    const bool use_sorted =
        bucket_sorted_lookup::use_sorted_lookup(cache.table, prefer_sorted, n) &&
        bucket_sorted_evict::sort_batch_by_bucket(
            cache.table, cache.offsets, key_bits, tids, n, true, stream, sorted);

    DISPATCH_SCORE_POLICY(backing_policy, Policy, [&] {
      if (use_sorted) {
        const SortedKeys order{sorted.words(), sorted.index_bits,
                               sorted.chunk_starts.data_ptr<int>(),
                               sorted.num_chunks.data_ptr<int>(),
                               sorted.bucket_start.data_ptr<int>(),
                               sorted.bucket_keys.data_ptr<int>()};
        const int64_t sorted_blocks = (sorted.max_chunks + warps - 1) / warps;
        if (prefetch_cache) {
          const auto schedule = prefetch_storage_schedule();
          auto launch_prefetch = [&](auto mode) {
            auto launch = [&](auto assignment) {
              inclusive_prefetch_kernel<Policy, decltype(mode)::value, decltype(assignment)::value>
                  <<<std::max(blocks, sorted_blocks), block, scratch_bytes, stream>>>(
                      backing_view, cache_view, admission, key_bits, tids, scores_in, n, out, order);
            };
            switch (schedule) {
            case StorageSchedule::Linear:
              return launch(std::integral_constant<StorageSchedule, StorageSchedule::Linear>{});
            case StorageSchedule::Striped:
              return launch(std::integral_constant<StorageSchedule, StorageSchedule::Striped>{});
            case StorageSchedule::ShortFirst:
              return launch(std::integral_constant<StorageSchedule, StorageSchedule::ShortFirst>{});
            }
          };
          if (frequency_admission) {
            launch_prefetch(std::integral_constant<AdmissionMode, AdmissionMode::Frequency>{});
          } else if (probability_admission) {
            launch_prefetch(std::integral_constant<AdmissionMode, AdmissionMode::Probability>{});
          } else {
            launch_prefetch(std::integral_constant<AdmissionMode, AdmissionMode::None>{});
          }
        } else {
          inclusive_lookup_kernel<Policy, true>
              <<<sorted_blocks, block, scratch_bytes, stream>>>(
                  backing_view, cache_view, admission, key_bits, tids, scores_in, n, out, order);
        }
      } else {
        inclusive_lookup_kernel<Policy, false><<<blocks, block, scratch_bytes, stream>>>(
            backing_view, cache_view, admission, key_bits, tids, scores_in, n, out, {});
      }
    });
    if (frequency_admission) {
      // Keep insertion, publishing keys and reclaiming admitted slots ordered
      // across the whole grid, including when a counter bucket fills.
      table_unlock_kernel<Table><<<blocks, block, 0, stream>>>(
          admission.counter.table, n, key_bits, admission.locked_slots);
      table_erase_kernel<Table, 1><<<blocks, block, 0, stream>>>(
          admission.counter.table, admission.counter.offsets, admission.bucket_sizes,
          n, admission.admitted_keys, tids, nullptr);
    }
    DEMB_CUDA_KERNEL_LAUNCH_CHECK();
  }
  return {backing_hits, backing_rows, cache_hits, cache_slots, admitted, admitted_scores};
}

} // namespace
} // namespace dyn_emb

void bind_inclusive_lookup(pybind11::module &m) {
  m.def("inclusive_lookup", &dyn_emb::inclusive_lookup,
        "Probe backing and cache, pin cache hits and run built-in admission.");
}

#endif
