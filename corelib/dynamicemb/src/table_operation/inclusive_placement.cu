// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0
#include "../index_calculation.h"
#include "bucket_sorted_lookup.cuh"
#include "inclusive_table_view.cuh"
#include <c10/cuda/CUDAGuard.h>
#include <thrust/iterator/transform_iterator.h>

#ifdef DEMB_USE_PYBIND11
namespace dyn_emb::inclusive {
namespace {
constexpr int kBlock = 128;
constexpr int64_t kFull = -2, kRetry = -3;
using Timer = ScorePolicy<ScorePolicyType::GlobalTimer>;

enum class WorkList { Miss, Initialize, Backfill, Rejected, Victim, Count };
constexpr int kLists = static_cast<int>(WorkList::Count);
enum CountIndex {
  kRefusedCount = kLists,
  kFullCount,
  kRetryCount,
  kCounterCount,
  kCountWords
};

struct Home {
  int64_t id, first, capacity;
};
__device__ Home home(TableView map, int64_t tid, int64_t hash) {
  Home h{};
  map.table.home_bucket(map.offsets, tid, hash, &h.id, &h.first, &h.capacity);
  return h;
}

// A nonnegative reservation encodes a physical slot and its original sentinel.
// The original sentinel is needed to roll a successful insertion back.
__device__ int64_t claim(Bucket bucket, int64_t base, int64_t slot, Key old) {
  if (!bucket.try_lock(slot, old))
    return kRetry;
  return 2 * (base + slot) + (old == Bucket::ReclaimKey);
}

struct Probe {
  int64_t hit = -1, vacant = -1;
  Key original = Bucket::EmptyKey;
};

// PTX models a vector load as accesses to its scalar elements. Match the
// one-byte store below so concurrent publication cannot race a wider element.
// Resident keys keep their digest. A changing sentinel is only a candidate:
// find_in_segment checks the physical key, and claim rechecks it with CAS.
__device__ uint32_t load_digest_bytes(const DigestType *ptr) {
  static_assert(sizeof(DigestType) == 1 && Bucket::BufferDim == 16);
  uint32_t word;
  asm volatile("{ .reg .b8 d<4>; "
               "ld.relaxed.gpu.global.v4.u8 {d0,d1,d2,d3}, [%1]; "
               "mov.b32 %0, {d0,d1,d2,d3}; }"
               : "=r"(word)
               : "l"(ptr)
               : "memory");
  return word;
}

template <bool Publishing>
__device__ Bucket::DigestBuffer load_probe_digests(Bucket b, int64_t base) {
  auto ptr = b.digests(base);
  if constexpr (Publishing) {
    return make_uint4(load_digest_bytes(ptr), load_digest_bytes(ptr + 4),
                      load_digest_bytes(ptr + 8), load_digest_bytes(ptr + 12));
  } else {
    return *reinterpret_cast<const Bucket::DigestBuffer *>(ptr);
  }
}

template <bool Publishing = false>
__device__ Probe probe(Bucket b, Key key, int64_t hash) {
  Probe p;
  constexpr int stride = Bucket::BufferDim;
  const auto target =
      Bucket::digest_to_vector(Bucket::hashcode_to_digest(hash));
  const auto reclaimed = Bucket::digest_to_vector(Bucket::reclaimed_digest());
  const auto empty = Bucket::digest_to_vector(Bucket::empty_digest());
  int64_t base = hash % b.capacity() / stride * stride;
  for (int64_t step = 0; step < b.capacity(); step += stride) {
    const auto v = load_probe_digests<Publishing>(b, base);
    p.hit = b.find_in_segment(v, base, target, key);
    if (p.hit >= 0)
      return p;
    auto stop = b.find_in_segment(v, base, empty, Bucket::EmptyKey);
    if (p.vacant < 0) {
      auto tomb = b.find_in_segment(v, base, reclaimed, Bucket::ReclaimKey);
      if (tomb >= 0 && (stop < 0 || tomb < stop)) {
        p.vacant = tomb;
        p.original = Bucket::ReclaimKey;
      } else if (stop >= 0) {
        p.vacant = stop;
      }
    }
    if (stop >= 0)
      break;
    base = (base + stride) % b.capacity();
  }
  return p;
}

// Four lanes examine four successive 16-digest segments in probe order.
// A hit wins within its segment. Earlier empty segments terminate the search.
template <int Lanes, bool Publishing>
__device__ Probe placement_probe(
    const cg::thread_block_tile<Lanes, cg::thread_block> &tile, Bucket b,
    Key key, int64_t hash, int *sizes, int64_t bucket_id) {
  if constexpr (Lanes == 1) {
    return probe<Publishing>(b, key, hash);
  } else {
    constexpr int stride = Bucket::BufferDim;
    const int width = b.capacity();
    bool full;
    if constexpr (Publishing) {
      // All four lanes must agree before they enter the collective below.
      int size = 0;
      if (tile.thread_rank() == 0)
        size =
            cuda::atomic_ref<int, cuda::thread_scope_device>(sizes[bucket_id])
                .load(cuda::memory_order_relaxed);
      full = tile.shfl(size, 0) == width;
    } else {
      full = sizes[bucket_id] == width;
    }
    const int first = hash % width / stride * stride;
    const auto target =
        Bucket::digest_to_vector(Bucket::hashcode_to_digest(hash));
    const auto empty = Bucket::digest_to_vector(Bucket::empty_digest());
    const auto tomb = Bucket::digest_to_vector(Bucket::reclaimed_digest());
    Probe p;
    for (int step = 0; step < width; step += Lanes * stride) {
      const int offset = step + tile.thread_rank() * stride;
      int hit = -1, stop = -1, vacant = -1;
      bool reclaimed = false;
      if (offset < width) {
        int base = first + offset;
        if (base >= width)
          base -= width;
        const auto v = load_probe_digests<Publishing>(b, base);
        hit = b.find_in_segment(v, base, target, key);
        if (!full && hit < 0) {
          stop = b.find_in_segment(v, base, empty, Bucket::EmptyKey);
          if (p.vacant < 0) {
            const int t = b.find_in_segment(v, base, tomb, Bucket::ReclaimKey);
            reclaimed = t >= 0 && (stop < 0 || t < stop);
            vacant = reclaimed ? t : stop;
          }
        }
      }
      unsigned events = tile.ballot(hit >= 0 || stop >= 0);
      if (!full && p.vacant < 0) {
        unsigned vacancies = tile.ballot(vacant >= 0);
        if (vacancies) {
          int owner = __ffs(vacancies) - 1;
          p.vacant = tile.shfl(vacant, owner);
          p.original = tile.shfl(int(reclaimed), owner) ? Bucket::ReclaimKey
                                                        : Bucket::EmptyKey;
        }
      }
      if (events) {
        p.hit = tile.shfl(hit, __ffs(events) - 1);
        break;
      }
    }
    return p;
  }
}

__device__ int64_t claim_if_vacant(Bucket b, int64_t offset, int64_t slot) {
  const auto *key = reinterpret_cast<const Bucket::AtomicKey *>(b.keys(slot));
  Key k = key->load(cuda::memory_order_relaxed);
  if (k == Bucket::EmptyKey || k == Bucket::ReclaimKey)
    return claim(b, offset, slot, k);
  return kRetry;
}

__device__ int64_t claim_remaining(Bucket b, int64_t offset, int64_t hash) {
  const auto first =
      hash % b.capacity() / Bucket::BufferDim * Bucket::BufferDim;
  for (int64_t j = 0; j < b.capacity(); ++j) {
    const auto r = claim_if_vacant(b, offset, (first + j) % b.capacity());
    if (r >= 0)
      return r;
  }
  return kFull;
}

// During storage lookup vacancies can only disappear. The original probe
// selected the first reachable vacancy, so a lost CAS can skip that prefix.
__device__ int64_t claim_after_collision(Bucket b, int64_t offset,
                                         int64_t hash, int64_t failed_slot) {
  const auto width = b.capacity();
  const auto first = hash % width / Bucket::BufferDim * Bucket::BufferDim;
  int64_t s = failed_slot;
  for (;;) {
    s = s + 1 == width ? 0 : s + 1;
    if (s == first)
      return kFull;
    const auto r = claim_if_vacant(b, offset, s);
    if (r >= 0)
      return r;
  }
}

struct Queue {
  int64_t *positions, *size;
  __device__ void push(int64_t i) const {
    positions[atomicAdd(size, int64_t{1})] = i;
  }
};

struct CounterWork {
  TableView map;
  int *sizes;
  int64_t threshold;
  int64_t *slots; // hit: physical slot; miss: encoded reservation
  bool *hit;
  Queue pending;
};

// The gate and unique inputs give each installed slot a single writer.
struct InsertBatch {
  int *sizes;
  int64_t *rows, *row_counts;
  const int64_t *row_limits;
  ScorePolicyType policy;
  ScoreType *input_scores, *initial_scores;
  bool use_totals;
  int64_t *write_rows;
  Queue full;

  __device__ ScoreType score(int64_t i, int64_t total) const {
    if (use_totals)
      return total;
    if (policy == ScorePolicyType::GlobalTimer)
      return Timer::get(nullptr, i);
    if (policy == ScorePolicyType::Flag)
      return 1;
    if (policy == ScorePolicyType::Const)
      return 0;
    return input_scores[i];
  }
};

__device__ void finish_storage_insert(Bucket b, int64_t bucket, int64_t tid,
                                      int64_t i, int64_t r, Key key,
                                      DigestType digest, ScoreType score,
                                      InsertBatch insert, int64_t *journal) {
  const auto flat = r / 2;
  auto slot = flat - bucket * b.capacity();
  int64_t row = insert.rows[flat];
  const bool allocated = row < 0;
  if (allocated) {
    row = atomicAdd(insert.row_counts + tid, int64_t{1});
    CUDA_KERNEL_ASSERT(row < insert.row_limits[tid]);
    insert.rows[flat] = row;
  }
  *b.scores(slot) = score;
  asm volatile("st.relaxed.gpu.global.u8 [%0], %1;" ::"l"(b.digests(slot)),
               "r"(uint32_t(digest))
               : "memory");
  b.unlock(slot, key);
  atomicAdd(insert.sizes + bucket, 1);
  insert.write_rows[i] = row;
  journal[i] = 2 * r + allocated;
}

enum class Admission { Always, Probability, Frequency };

template <ScorePolicyType Policy, int Lanes, Admission Mode>
__global__ void storage_lookup_admit_kernel(
    StorageView st, CounterWork counter, int64_t n, const Key *keys,
    const int64_t *tids, ScoreType *scores, const int64_t *freq,
    const bool *probability_mask, bool *found, int64_t *rows, bool *admit,
    int64_t *totals, int64_t *reservations, InsertBatch insert,
    Queue diagnostics) {
  const auto tile = cg::tiled_partition<Lanes>(cg::this_thread_block());
  const int64_t i = (int64_t(blockIdx.x) * blockDim.x + threadIdx.x) / Lanes;
  if (i >= n)
    return;
  const bool leader = tile.thread_rank() == 0;
  const Key key = keys[i];
  int64_t total = 0;
  if constexpr (Mode == Admission::Frequency)
    total = freq ? freq[i] : 1;
  if (leader) {
    found[i] = admit[i] = false;
    rows[i] = reservations[i] = insert.write_rows[i] = -1;
    if constexpr (Mode == Admission::Frequency)
      totals[i] = total;
  }
  if (!Bucket::is_valid(key))
    return;
  const auto hash = Table::hash(key);
  const auto tid = tids[i];
  const auto h = home(st.map, tid, hash);
  Probe p;
  if (h.capacity) {
    auto b = st.map.table[h.id];
    p = placement_probe<Lanes, true>(tile, b, key, hash, insert.sizes, h.id);
    if (p.hit >= 0) {
      if (leader) {
        auto score = ScorePolicy<Policy>::get(scores, i);
        read_or_update_lookup_score<Policy, true>(b, key, p.hit, score);
        found[i] = true;
        rows[i] = st.row(tid, (h.id - h.first) * b.capacity() + p.hit);
      }
      return;
    }
  }

  bool accepted = true;
  if constexpr (Mode == Admission::Frequency) {
    const auto ch = home(counter.map, tid, hash);
    if (ch.capacity) {
      auto b = counter.map.table[ch.id];
      auto cp = placement_probe<Lanes, false>(tile, b, key, hash, counter.sizes,
                                              ch.id);
      if (!leader)
        return;
      const int64_t offset = ch.id * b.capacity();
      if (cp.hit >= 0) {
        Key expected = key;
        bool locked = b.try_lock(cp.hit, expected);
        CUDA_KERNEL_ASSERT(locked);
        total += *b.scores(cp.hit);
        counter.hit[i] = true;
        counter.slots[i] = offset + cp.hit;
      } else if (total < counter.threshold) {
        counter.slots[i] =
            cp.vacant < 0 ? kFull : claim(b, offset, cp.vacant, cp.original);
        counter.pending.push(i);
      }
    }
    if (leader)
      totals[i] = total;
    accepted = total >= counter.threshold;
  } else if constexpr (Mode == Admission::Probability) {
    accepted = probability_mask[i];
  }
  if (!leader)
    return;
  admit[i] = accepted;
  if (!accepted || !h.capacity)
    return;
  auto b = st.map.table[h.id];
  const auto offset = h.id * b.capacity();
  auto r = kFull;
  if (p.vacant >= 0) {
    r = claim(b, offset, p.vacant, p.original);
    if (r == kRetry) {
      if (diagnostics.positions)
        diagnostics.push(i);
      r = claim_after_collision(b, offset, hash, p.vacant);
    }
  }
  auto score = insert.score(i, total);
  if (r >= 0) {
    finish_storage_insert(b, h.id, tid, i, r, key,
                          Bucket::hashcode_to_digest(hash), score, insert,
                          reservations);
  } else {
    reservations[i] = kFull;
    insert.initial_scores[i] = score;
    insert.full.push(i);
  }
}

template <ScorePolicyType Policy, int Lanes>
auto placement_kernel(bool frequency, bool probability) {
  if (frequency)
    return storage_lookup_admit_kernel<Policy, Lanes, Admission::Frequency>;
  if (probability)
    return storage_lookup_admit_kernel<Policy, Lanes, Admission::Probability>;
  return storage_lookup_admit_kernel<Policy, Lanes, Admission::Always>;
}

__global__ void update_counter_hits(CounterWork c, const bool *admit,
                                    const int64_t *totals, int64_t n) {
  int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= n || !c.hit[i])
    return;
  const int64_t width = c.map.table.bucket_capacity(), flat = c.slots[i];
  auto b = c.map.table[flat / width];
  int64_t s = flat % width;
  if (admit[i]) {
    *b.scores(s) = 0;
    *b.digests(s) = Bucket::reclaimed_digest();
    atomicSub(c.sizes + flat / width, 1);
    b.unlock(s, Bucket::ReclaimKey);
  } else {
    *b.scores(s) = totals[i];
  }
}

__global__ void place_counter_misses(CounterWork c, const Key *keys,
                                     const int64_t *tids,
                                     const int64_t *totals) {
  __shared__ ScoreType scratch[kBlock * 8];
  auto j = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (j >= *c.pending.size)
    return;
  auto i = c.pending.positions[j], hash = Table::hash(keys[i]);
  auto h = home(c.map, tids[i], hash);
  auto b = c.map.table[h.id];
  const auto offset = h.id * b.capacity();
  auto r = c.slots[i];
  if (r < 0)
    r = claim_remaining(b, offset, hash);
  int64_t s;
  if (r >= 0) {
    s = r / 2 - offset;
    atomicAdd(c.sizes + h.id, 1);
    *b.digests(s) = Bucket::key_to_digest(keys[i]);
  } else {
    InsertResult result;
    insert<1, 8, ScorePolicy<ScorePolicyType::Accumulate>>(
        b, keys[i], totals[i], c.sizes, h.id, 0, scratch, InsertResult::Init,
        &s, &result, static_cast<Key *>(nullptr), nullptr, nullptr, 0, 0);
    if (!isInsertSuccess(result)) {
      c.slots[i] = -1;
      return;
    }
  }
  *b.scores(s) = totals[i];
  c.slots[i] = offset + s;
}

__global__ void publish_counters(CounterWork c, const bool *admit,
                                 const Key *keys, int64_t n) {
  int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= n || admit[i] || c.slots[i] < 0)
    return;
  auto flat = c.slots[i], w = c.map.table.bucket_capacity();
  int64_t s = flat % w;
  c.map.table[flat / w].unlock(s, keys[i]);
}

// Roll back direct inserts on a refused cache plan or a failed prefetch.
__global__ void undo_new_keys(Table map, int *sizes, int64_t *rows,
                              int64_t *row_counts, const int64_t *tids,
                              const int64_t *journal, int64_t n) {
  const auto i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= n || journal[i] < 0)
    return;
  const auto entry = journal[i], flat = entry / 4,
             width = map.bucket_capacity();
  auto b = map[flat / width];
  int64_t s = flat % width;
  const Key old = entry & 2 ? Bucket::ReclaimKey : Bucket::EmptyKey;
  *b.digests(s) = Bucket::key_to_digest(old);
  *b.scores(s) = 0;
  if (entry & 1) {
    rows[flat] = -1;
    atomicAdd(row_counts + tids[i], int64_t{-1});
  }
  atomicSub(sizes + flat / width, 1);
  b.unlock(s, old);
}

const Key *key_vector(const Tensor &keys) {
  TORCH_CHECK(keys.is_cuda() && keys.dim() == 1 && keys.is_contiguous() &&
                  (keys.scalar_type() == at::kLong ||
                   keys.scalar_type() == at::kUInt64),
              "invalid placement keys");
  return reinterpret_cast<const Key *>(keys.data_ptr());
}
ScoreType *score_vector(const OptionalTensor &s, const Tensor &keys,
                        ScorePolicyType p) {
  if (!s) {
    TORCH_CHECK(p != ScorePolicyType::Assign &&
                    p != ScorePolicyType::Accumulate &&
                    p != ScorePolicyType::LruLfu,
                "missing placement scores");
    return nullptr;
  }
  TORCH_CHECK(s->scalar_type() == at::kLong || s->scalar_type() == at::kUInt64,
              "invalid scores");
  return reinterpret_cast<ScoreType *>(
      vector_on(*s, keys.device(), s->scalar_type(), keys.numel(), "scores")
          .data_ptr());
}

auto storage_lookup_admit_insert(
    const Tensor &keys, const Tensor &tids, const TableLayout &layout,
    const Tensor &rows, const OptionalTensor &scores, ScorePolicyType policy,
    const std::optional<FrequencyAdmission> &frequency,
    const OptionalTensor &increments, const OptionalTensor &probability_mask,
    bool four_lanes, const Tensor &bucket_sizes, const Tensor &row_counts,
    const Tensor &row_limits, ScorePolicyType insert_policy,
    const OptionalTensor &insert_scores, bool use_totals,
    const Tensor &work_counts, const OptionalTensor &retry_offsets) {
  const auto *k = key_vector(keys);
  c10::cuda::CUDAGuard guard(keys.device());
  const auto n = keys.numel(), num_tables = std::get<1>(layout).numel() - 1;
  const auto dev = keys.device();
  auto map = make_view(layout, dev, num_tables);
  TORCH_CHECK(map.table.num_scores_ == 1 && policy != ScorePolicyType::LruLfu,
              "expected single-score storage");
  TORCH_CHECK(!four_lanes || map.table.bucket_capacity_ == 128,
              "four-lane storage placement requires 128-slot buckets");
  auto sizes = vector_on(bucket_sizes, dev, at::kInt, map.table.num_buckets_,
                         "bucket sizes")
                   .data_ptr<int>();
  TORCH_CHECK(!use_totals || frequency,
              "admission totals require a frequency counter");
  TORCH_CHECK(insert_policy != ScorePolicyType::LruLfu,
              "expected a single-word insert policy");
  StorageView storage{
      map, vector_on(rows, dev, at::kLong, table_capacity(map.table), "rows")
               .data_ptr<int64_t>()};
  auto t = vector_on(tids, dev, at::kLong, n, "table IDs").data_ptr<int64_t>();
  auto sc = score_vector(scores, keys, policy);
  auto f = increments ? vector_on(*increments, dev, at::kLong, n, "frequency")
                            .data_ptr<int64_t>()
                      : nullptr;
  auto pm = probability_mask
                ? vector_on(*probability_mask, dev, at::kBool, n, "decisions")
                      .data_ptr<bool>()
                : nullptr;
  TORCH_CHECK(!frequency || !pm, "ambiguous admission");
  auto hits = at::empty_like(keys, at::kBool), admitted = at::empty_like(hits);
  auto row = at::empty_like(tids), plan = at::empty_like(tids);
  auto counts =
      vector_on(work_counts, dev, at::kLong, kCountWords, "placement counts")
          .data_ptr<int64_t>();
  auto writes = at::empty_like(tids), full_inputs = at::empty_like(tids);
  auto initial_scores = at::empty_like(tids, at::kUInt64);
  InsertBatch insert{
      sizes,
      rows.data_ptr<int64_t>(),
      vector_on(row_counts, dev, at::kLong, num_tables, "row counters")
          .data_ptr<int64_t>(),
      vector_on(row_limits, dev, at::kLong, num_tables, "row limits")
          .data_ptr<int64_t>(),
      insert_policy,
      score_vector(insert_scores, keys, insert_policy),
      initial_scores.data_ptr<ScoreType>(),
      use_totals,
      writes.data_ptr<int64_t>(),
      {full_inputs.data_ptr<int64_t>(), counts + kFullCount}};
  Queue diagnostics{retry_offsets ? vector_on(*retry_offsets, dev, at::kLong, n,
                                              "retry offsets")
                                        .data_ptr<int64_t>()
                                  : nullptr,
                    counts + kRetryCount};
  CounterWork c{};
  Tensor slots, counter_hits, pending;
  OptionalTensor total;
  if (frequency) {
    const auto &[cl, sizes, threshold] = *frequency;
    c.map = make_view(cl, dev, num_tables);
    TORCH_CHECK(c.map.table.num_scores_ == 1, "invalid counter score layout");
    c.sizes = vector_on(sizes, dev, at::kInt, c.map.table.num_buckets_,
                        "counter sizes")
                  .data_ptr<int>();
    c.threshold = threshold;
    pending = at::empty_like(tids);
    slots = at::full_like(tids, -1);
    counter_hits = at::zeros_like(hits);
    c.slots = slots.data_ptr<int64_t>();
    c.hit = counter_hits.data_ptr<bool>();
    c.pending = {pending.data_ptr<int64_t>(), counts + kCounterCount};
    total = at::empty_like(tids);
  }
  if (n) {
    const int blocks = (n + kBlock - 1) / kBlock;
    auto stream = at::cuda::getCurrentCUDAStream().stream();
    DISPATCH_SCORE_POLICY(policy, P, [&] {
      auto kernel =
          four_lanes
              ? placement_kernel<P, 4>(frequency.has_value(), pm != nullptr)
              : placement_kernel<P, 1>(frequency.has_value(), pm != nullptr);
      const int grid = (n * (four_lanes ? 4 : 1) + kBlock - 1) / kBlock;
      kernel<<<grid, kBlock, 0, stream>>>(
          storage, c, n, k, t, sc, f, pm, hits.data_ptr<bool>(),
          row.data_ptr<int64_t>(), admitted.data_ptr<bool>(),
          total ? total->data_ptr<int64_t>() : nullptr,
          plan.data_ptr<int64_t>(), insert, diagnostics);
    });
    if (frequency) {
      update_counter_hits<<<blocks, kBlock, 0, stream>>>(
          c, admitted.data_ptr<bool>(), total->data_ptr<int64_t>(), n);
      place_counter_misses<<<blocks, kBlock, 0, stream>>>(
          c, k, t, total->data_ptr<int64_t>());
      publish_counters<<<blocks, kBlock, 0, stream>>>(
          c, admitted.data_ptr<bool>(), k, n);
    }
    DEMB_CUDA_KERNEL_LAUNCH_CHECK();
  }
  return std::make_tuple(hits, row, admitted, total, plan, writes, full_inputs,
                         initial_scores);
}

void undo_storage_inserts(const TableLayout &layout, const Tensor &sizes,
                          const Tensor &rows, const Tensor &row_counts,
                          const Tensor &tids, const Tensor &journal) {
  c10::cuda::CUDAGuard guard(journal.device());
  auto dev = journal.device();
  const auto n = journal.numel(), num_tables = std::get<1>(layout).numel() - 1;
  auto map = make_view(layout, dev, num_tables);
  if (n) {
    undo_new_keys<<<(n + kBlock - 1) / kBlock, kBlock, 0,
                    at::cuda::getCurrentCUDAStream()>>>(
        map.table,
        vector_on(sizes, dev, at::kInt, map.table.num_buckets_, "bucket sizes")
            .data_ptr<int>(),
        vector_on(rows, dev, at::kLong, table_capacity(map.table), "rows")
            .data_ptr<int64_t>(),
        vector_on(row_counts, dev, at::kLong, num_tables, "row counters")
            .data_ptr<int64_t>(),
        vector_on(tids, dev, at::kLong, n, "table IDs").data_ptr<int64_t>(),
        vector_on(journal, dev, at::kLong, n, "insert journal")
            .data_ptr<int64_t>(),
        n);
    DEMB_CUDA_KERNEL_LAUNCH_CHECK();
  }
}

// Only mixed batches need to temporarily exclude their own directly inserted
// keys from victim selection. Already-stored hits can be recycled after
// exchange.
template <bool Lock>
__global__ void protect_direct_inserts(Table map, const Key *keys,
                                       const int64_t *positions,
                                       const int64_t *journal, int64_t n) {
  auto j = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (j >= n)
    return;
  auto i = positions[j], entry = journal[i];
  if (entry < 0)
    return;
  auto flat = entry / 4, width = map.bucket_capacity();
  auto b = map[flat / width];
  int64_t s = flat % width;
  Key key = keys[i];
  if constexpr (Lock) {
    bool locked = b.try_lock(s, key);
    CUDA_KERNEL_ASSERT(locked);
  } else
    b.unlock(s, key);
}

__global__ void evict_storage(TableView map, int *sizes, const Key *keys,
                              const int64_t *tids, const ScoreType *scores,
                              const int64_t *full, int64_t n,
                              const int64_t *rows, int64_t *writes,
                              int64_t *replaced_slots, Key *previous_keys,
                              ScoreType *previous_scores, Key *victims,
                              int64_t *victim_tids, int64_t *count) {
  __shared__ ScoreType scratch[kBlock * 8];
  auto j = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (j >= n)
    return;
  const auto i = full[j], tid = tids[i];
  const Key key = keys[i];
  auto h = home(map, tid, Table::hash(key));
  auto b = map.table[h.id];
  Key old;
  int64_t s;
  InsertResult result;
  replaced_slots[j] = -1;
  // All supported one-word policies compare against the same maximum score.
  insert<1, 8, ScorePolicy<ScorePolicyType::Assign>>(
      b, key, scores[i], sizes, h.id, 0, scratch, InsertResult::Init, &s,
      &result, &old, previous_scores + j, nullptr, 0);
  if (!isInsertSuccess(result))
    return;
  CUDA_KERNEL_ASSERT(result == InsertResult::Evict);
  *b.scores(s) = scores[i];
  writes[i] = rows[h.id * b.capacity() + s];
  CUDA_KERNEL_ASSERT(writes[i] >= 0);
  replaced_slots[j] = h.id * b.capacity() + s;
  previous_keys[j] = old;
  if (victims) {
    auto pos = atomicAdd(count, int64_t{1});
    victims[pos] = old;
    victim_tids[pos] = tid;
  }
}

template <bool Undo>
__global__ void finish_replacement(Table table, const int64_t *slots, int64_t n,
                                   const Key *keys, const int64_t *inputs,
                                   const ScoreType *previous_scores) {
  const auto j = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (j >= n || slots[j] < 0)
    return;
  const auto width = table.bucket_capacity(), flat = slots[j];
  auto b = table[flat / width];
  int64_t s = flat % width;
  if constexpr (Undo) {
    *b.digests(s) = Bucket::key_to_digest(keys[j]);
    *b.scores(s) = previous_scores[j];
    b.unlock(s, keys[j]);
  } else
    b.unlock(s, keys[inputs[j]]);
}

using Replacements = std::tuple<Tensor, Tensor, Tensor>;

void undo_storage_evictions(const TableLayout &layout,
                            const Replacements &replacements) {
  const auto &[slots, keys, scores] = replacements;
  const auto n = slots.numel();
  c10::cuda::CUDAGuard guard(slots.device());
  auto dev = slots.device();
  auto map = make_view(layout, dev, std::get<1>(layout).numel() - 1);
  if (n) {
    finish_replacement<true><<<(n + kBlock - 1) / kBlock, kBlock, 0,
                               at::cuda::getCurrentCUDAStream()>>>(
        map.table,
        vector_on(slots, dev, at::kLong, n, "replacement slots")
            .data_ptr<int64_t>(),
        n,
        reinterpret_cast<const Key *>(
            vector_on(keys, dev, at::kUInt64, n, "previous keys").data_ptr()),
        nullptr,
        vector_on(scores, dev, at::kUInt64, n, "previous scores")
            .data_ptr<ScoreType>());
    DEMB_CUDA_KERNEL_LAUNCH_CHECK();
  }
}

auto evict_storage_misses(const TableLayout &layout, const Tensor &sizes,
                          const Tensor &rows, const Tensor &keys,
                          const Tensor &tids, const Tensor &initial_scores,
                          const Tensor &journal, const Tensor &writes,
                          const Tensor &new_pos, const Tensor &full,
                          bool retain) {
  c10::cuda::CUDAGuard guard(keys.device());
  auto dev = keys.device();
  auto map = make_view(layout, dev, std::get<1>(layout).numel() - 1);
  const auto n = keys.numel(), m = full.numel(), inserted = new_pos.numel();
  TORCH_CHECK(m <= inserted && inserted <= n, "invalid storage eviction batch");
  const auto *k = key_vector(keys);
  auto check = [&](const Tensor &t, int64_t len, const char *name) {
    return vector_on(t, dev, at::kLong, len, name).data_ptr<int64_t>();
  };
  auto ids = check(tids, n, "table IDs"), dest = check(writes, n, "write rows"),
       plan = check(journal, n, "journal");
  auto pos = check(new_pos, inserted, "new positions"),
       pending = check(full, m, "full positions"),
       r = check(rows, table_capacity(map.table), "rows");
  auto sz =
      vector_on(sizes, dev, at::kInt, map.table.num_buckets_, "bucket sizes")
          .data_ptr<int>();
  auto sc = vector_on(initial_scores, dev, at::kUInt64, n, "insert scores")
                .data_ptr<ScoreType>();
  auto replaced_slots = at::empty({m}, tids.options()),
       old_keys = at::empty({m}, keys.options().dtype(at::kUInt64)),
       old_scores = at::empty_like(old_keys);
  auto victims = at::empty({retain ? m : 0}, keys.options()),
       vt = at::empty({retain ? m : 0}, tids.options());
  auto count = at::zeros({1}, tids.options());
  if (m) {
    auto stream = at::cuda::getCurrentCUDAStream().stream();
    const int blocks = (m + kBlock - 1) / kBlock,
              protect_blocks = (inserted + kBlock - 1) / kBlock;
    if (m < inserted)
      protect_direct_inserts<true><<<protect_blocks, kBlock, 0, stream>>>(
          map.table, k, pos, plan, inserted);
    auto flat = replaced_slots.data_ptr<int64_t>();
    evict_storage<<<blocks, kBlock, 0, stream>>>(
        map, sz, k, ids, sc, pending, m, r, dest, flat,
        old_keys.data_ptr<Key>(), old_scores.data_ptr<ScoreType>(),
        retain ? reinterpret_cast<Key *>(victims.data_ptr()) : nullptr,
        vt.data_ptr<int64_t>(), count.data_ptr<int64_t>());
    finish_replacement<false><<<blocks, kBlock, 0, stream>>>(
        map.table, flat, m, k, pending, nullptr);
    if (m < inserted)
      protect_direct_inserts<false><<<protect_blocks, kBlock, 0, stream>>>(
          map.table, k, pos, plan, inserted);
    DEMB_CUDA_KERNEL_LAUNCH_CHECK();
  }
  return std::make_tuple(count, victims, vt,
                         Replacements{replaced_slots, old_keys, old_scores});
}

// The probe and pin launches finish before any victim selection (including
// overflow shared between buckets). Sort once and reuse that grouping to rank
// only as many victims as there are eligible misses in each bucket.
__global__ void count_cache_misses(TableView map, const Key *keys,
                                   const int64_t *tids, int64_t n,
                                   const bool *hits, const bool *stored,
                                   const bool *admit, int *needed) {
  auto i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n && !hits[i] && (stored[i] || admit[i]) &&
      Bucket::is_valid(keys[i])) {
    auto h = home(map, tids[i], Table::hash(keys[i]));
    if (h.capacity)
      atomicAdd(needed + h.id, 1);
  }
}
__global__ void rank_cache_misses(Table table, const int32_t *pins,
                                  const int *sizes, const uint64_t *words,
                                  int bits, const int *starts,
                                  const int *groups, const int *needed,
                                  int *slots, ScoreType *scores) {
  if (blockIdx.x >= *groups)
    return;
  int begin = starts[blockIdx.x];
  int64_t bucket = words[begin] >> bits;
  if (bucket >= table.num_buckets_ || !needed[bucket] ||
      sizes[bucket] != table.bucket_capacity())
    return;
  ranked_victims::rank_bucket(
      table, bucket, pins, {slots + begin, scores + begin},
      min(needed[bucket], ranked_victims::kBucketSlots));
}

template <typename Evictor>
__device__ int64_t claim_cache_slot(Bucket b, int64_t bucket_id, int64_t hash,
                                    bool full, int32_t *pins,
                                    ScoreType *scratch, const Evictor &evictor,
                                    Key &old) {
  const auto offset = bucket_id * b.capacity();
  if (!full) {
    auto r = claim_remaining(b, offset, hash);
    if (r >= 0) {
      old = (r & 1) ? Bucket::ReclaimKey : Bucket::EmptyKey;
      return r / 2 - offset;
    }
  }
  int64_t s = 0;
  for (;;) {
    ScoreType score = UINT64_MAX;
    if (!evictor.template operator()<1, 8>(b, s, old, score, scratch, pins,
                                           offset, 0))
      return -1;
    if (b.try_lock(s, old)) {
      if (::atomicAdd(pins + offset + s, 0) == 0)
        return s;
      b.unlock(s, old);
    }
  }
}

__device__ int64_t claim_overflow(Bucket b, int32_t *pins, int64_t hash,
                                  Key &old) {
  for (int64_t j = 0; j < b.capacity(); ++j) {
    int64_t s = (hash % b.capacity() + j) % b.capacity();
    old = reinterpret_cast<Bucket::AtomicKey *>(b.keys(s))->load(
        cuda::memory_order_relaxed);
    if (old != Bucket::LockedKey && !::atomicAdd(pins + s, 0) &&
        b.try_lock(s, old))
      return s;
  }
  return -1;
}

// A vacant slot is safe to reserve during lookup: no input can hit its
// sentinel. Live-key replacement waits until all main and overflow hits are
// pinned.
__global__ void cache_lookup_reserve_vacancy(CacheView cache, const Key *keys,
                                             const int64_t *tids, int64_t n,
                                             const bool *stored,
                                             const bool *admitted, bool *hits,
                                             int64_t *slots, Key *previous) {
  const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= n)
    return;
  slots[i] = -1;
  hits[i] = false;
  previous[i] = Bucket::EmptyKey;
  const Key key = keys[i];
  if (!Bucket::is_valid(key))
    return;
  const auto tid = tids[i], hash = Table::hash(key);
  const auto h = home(cache.map, tid, hash);
  if (!h.capacity)
    return;
  auto bucket = cache.map.table[h.id];
  const Probe candidate = probe(bucket, key, hash);
  auto score = Timer::get(nullptr, i);
  const auto hit =
      lookup_slot<Table, 1, ScorePolicyType::GlobalTimer, true, true>(
          cache.map.table, cache.map.offsets, key, tid, hash, score,
          cache.overflow, cache.overflow_offsets, candidate.hit, cache.pins);
  if (hit >= 0) {
    slots[i] = hit;
    hits[i] = true;
  } else if ((stored[i] || admitted[i]) && candidate.vacant >= 0) {
    auto slot = candidate.vacant;
    auto old = candidate.original;
    if (bucket.try_lock(slot, old)) {
      previous[i] = old;
      slots[i] = (h.id - h.first) * bucket.capacity() + slot;
    }
  }
}

template <bool Ranked>
__global__ void
reserve_cache_misses(CacheView c, const int *sizes, const Key *keys,
                     const int64_t *tids, int64_t n, const bool *stored,
                     const bool *admitted, const bool *hits, int64_t *slots,
                     Key *old_keys, int64_t *refused,
                     ranked_victims::SortedRankedEvictor ranked) {
  __shared__ ScoreType scratch[kBlock * 8];
  int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= n)
    return;
  if constexpr (Ranked)
    old_keys[i] = Bucket::EmptyKey;
  if (hits[i] || slots[i] >= 0 || !(stored[i] || admitted[i]))
    return;
  auto key = keys[i];
  auto tid = tids[i];
  auto hash = Table::hash(key);
  auto h = home(c.map, tid, hash);
  Key old;
  int64_t slot = -1;
  if (h.capacity) {
    auto b = c.map.table[h.id];
    bool full = sizes[h.id] == b.capacity();
    if (Ranked && full)
      slot =
          claim_cache_slot(b, h.id, hash, true, c.pins, scratch, ranked, old);
    else
      slot = claim_cache_slot(b, h.id, hash, full, c.pins, scratch,
                              DefaultEvictor{}, old);
    if (slot >= 0)
      slot += (h.id - h.first) * b.capacity();
    else {
      auto ov = c.overflow[tid];
      slot = claim_overflow(
          ov, c.pins + c.map.table.capacity() + tid * ov.capacity(), hash, old);
      if (slot >= 0)
        slot += c.overflow_offsets[tid];
    }
  }
  if (slot < 0)
    atomicAdd(refused, int64_t{1});
  else
    old_keys[i] = old;
  slots[i] = slot;
}

// No value has been overwritten during reservation. If any input was refused,
// restore *all* reservations and release this call's hit pins, including on a
// different bucket. Older batches retain their own pins.
__global__ void finish_cache_plan(CacheView c, int *sizes, int *overflow_sizes,
                                  const int64_t *tids, int64_t n,
                                  const bool *hits, const int64_t *slots,
                                  const Key *keys, const Key *old,
                                  const int64_t *refused, bool publish) {
  int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= n || slots[i] < 0)
    return;
  const auto tid = tids[i], slot = slots[i];
  bool overflow = slot >= c.overflow_offsets[tid];
  const auto w =
      overflow ? c.overflow.bucket_capacity() : c.map.table.bucket_capacity();
  int64_t id = overflow ? tid : c.map.offsets[tid] + slot / w;
  auto b = overflow ? c.overflow[id] : c.map.table[id];
  int64_t s = overflow ? slot - c.overflow_offsets[tid] : slot % w;
  auto pin = c.pins + (overflow ? c.map.table.capacity() : 0) + id * w + s;
  if (!publish || *refused) {
    if (hits[i])
      atomicAdd(pin, -1);
    else
      b.unlock(s, old[i]);
    return;
  }
  if (hits[i])
    return;
  if (!Bucket::is_valid(old[i]))
    atomicAdd((overflow ? overflow_sizes : sizes) + id, 1);
  *b.scores(s) = Timer::get(nullptr, i);
  *b.digests(s) = Bucket::key_to_digest(keys[i]);
  atomicAdd(pin, 1);
  b.unlock(s, keys[i]);
}

struct CacheArgs {
  CacheView cache;
  int *sizes, *overflow_sizes;
};
CacheArgs cache_args(const CacheLayout &layout, const Tensor &sizes,
                     const Tensor &ov_sizes, const c10::Device &dev) {
  const auto &[main, overflow, width, offsets, pins] = layout;
  auto num_tables = std::get<1>(main).numel() - 1;
  auto map = make_view(main, dev, num_tables);
  TORCH_CHECK(map.table.num_scores_ == 1, "cache must use timestamps");
  auto ov = make_table(overflow, width, 1, dev);
  TORCH_CHECK(ov.num_buckets_ == num_tables,
              "expected one overflow bucket per table");
  return {{map, ov,
           vector_on(offsets, dev, at::kLong, num_tables, "overflow offsets")
               .data_ptr<int64_t>(),
           vector_on(pins, dev, at::kInt,
                     table_capacity(map.table) + table_capacity(ov), "pins")
               .data_ptr<int>()},
          vector_on(sizes, dev, at::kInt, map.table.num_buckets_, "sizes")
              .data_ptr<int>(),
          vector_on(ov_sizes, dev, at::kInt, num_tables, "overflow sizes")
              .data_ptr<int>()};
}

auto cache_lookup_and_insert_and_evict(
    const CacheLayout &layout, const Tensor &sizes, const Tensor &ov_sizes,
    const Tensor &keys, const Tensor &tids, const Tensor &stored,
    const Tensor &admitted, bool prefer_sorted) {
  const auto *k = key_vector(keys);
  auto dev = keys.device();
  c10::cuda::CUDAGuard guard(dev);
  const auto n = keys.numel();
  auto ids =
      vector_on(tids, dev, at::kLong, n, "table IDs").data_ptr<int64_t>();
  auto st =
      vector_on(stored, dev, at::kBool, n, "storage hits").data_ptr<bool>();
  auto adm =
      vector_on(admitted, dev, at::kBool, n, "admission").data_ptr<bool>();
  auto [c, sz, osz] = cache_args(layout, sizes, ov_sizes, dev);
  auto hits = at::empty_like(stored), slots = at::empty_like(tids),
       old = at::empty_like(keys);
  auto refused = at::zeros({1}, tids.options());
  if (n) {
    const auto blocks = (n + kBlock - 1) / kBlock;
    auto stream = at::cuda::getCurrentCUDAStream().stream();
    auto found = hits.data_ptr<bool>();
    auto dest = slots.data_ptr<int64_t>();
    auto old_data = reinterpret_cast<Key *>(old.data_ptr());
    auto failures = refused.data_ptr<int64_t>();
    bucket_sorted_evict::SortedBatch batch;
    if (bucket_sorted_lookup::use_sorted_lookup(c.map.table, prefer_sorted,
                                                n) &&
        bucket_sorted_evict::sort_batch_by_bucket(
            c.map.table, c.map.offsets, k, ids, n, true, stream, batch)) {
      auto scores = at::empty_like(tids);
      const auto buckets = c.map.table.num_buckets_;
      auto tickets = at::zeros({static_cast<int64_t>(buckets)}, tids.options());
      auto needed = at::zeros({static_cast<int64_t>(buckets)}, sizes.options());
      auto vslots = at::empty({n}, sizes.options()),
           vscores = at::empty_like(tids);
      ranked_victims::SortedRankedEvictor evictor{
          batch.bucket_start.data_ptr<int>(), needed.data_ptr<int>(),
          reinterpret_cast<unsigned long long *>(tickets.data_ptr()),
          vslots.data_ptr<int>(),
          reinterpret_cast<ScoreType *>(vscores.data_ptr())};
      constexpr int threads = bucket_sorted_lookup::kThreads;
      constexpr int warps = threads / 32;
      bucket_sorted_lookup::warp_lookup<Table, ScorePolicyType::GlobalTimer,
                                        true, true>
          <<<(batch.max_chunks + warps - 1) / warps, threads, 0, stream>>>(
              c.map.table, c.map.offsets, k, ids, found, dest, nullptr,
              scores.data_ptr<int64_t>(), c.overflow, c.overflow_offsets,
              batch.words(), batch.index_bits,
              batch.chunk_starts.data_ptr<int>(),
              batch.num_chunks.data_ptr<int>(),
              batch.bucket_start.data_ptr<int>(),
              batch.bucket_keys.data_ptr<int>(), c.pins);
      count_cache_misses<<<blocks, kBlock, 0, stream>>>(
          c.map, k, ids, n, found, st, adm, needed.data_ptr<int>());
      rank_cache_misses<<<batch.max_groups, ranked_victims::kThreads, 0,
                          stream>>>(
          c.map.table, c.pins, sz, batch.words(), batch.index_bits,
          batch.group_starts.data_ptr<int>(), batch.num_groups.data_ptr<int>(),
          needed.data_ptr<int>(), evictor.slots, evictor.scores);
      reserve_cache_misses<true><<<blocks, kBlock, 0, stream>>>(
          c, sz, k, ids, n, st, adm, found, dest, old_data, failures, evictor);
    } else {
      cache_lookup_reserve_vacancy<<<blocks, kBlock, 0, stream>>>(
          c, k, ids, n, st, adm, found, dest, old_data);
      reserve_cache_misses<false><<<blocks, kBlock, 0, stream>>>(
          c, sz, k, ids, n, st, adm, found, dest, old_data, failures, {});
    }
    DEMB_CUDA_KERNEL_LAUNCH_CHECK();
  }
  return std::make_tuple(hits, slots, old, refused);
}

struct NeedsWork {
  WorkList list;
  const bool *hits, *stored, *admitted;
  const Key *old;
  __host__ __device__ bool operator()(int64_t i) const {
    switch (list) {
    case WorkList::Miss:
      return !hits[i] && (stored[i] || admitted[i]);
    case WorkList::Initialize:
      return !hits[i] && admitted[i];
    case WorkList::Backfill:
      return hits[i] && admitted[i];
    case WorkList::Rejected:
      return !hits[i] && !stored[i] && !admitted[i];
    case WorkList::Victim:
      return (old[i] & Bucket::ReserveKeyMask) != Bucket::ReserveKeyMask;
    default:
      return false;
    }
  }
};

// Preserve input order for initialization and gather all exact lengths,
// including the failure count, with one device-to-host transfer for the Python
// value path.
auto compact_placement(const Tensor &hits, const Tensor &stored,
                       const Tensor &admitted, const Tensor &old,
                       const Tensor &refused, bool can_reject,
                       const OptionalTensor &work_counts) {
  const Key *previous = key_vector(old);
  auto device = old.device();
  c10::cuda::CUDAGuard guard(device);
  const auto n = old.numel();
  auto h = vector_on(hits, device, at::kBool, n, "cache hits").data_ptr<bool>();
  auto st =
      vector_on(stored, device, at::kBool, n, "storage hits").data_ptr<bool>();
  auto adm =
      vector_on(admitted, device, at::kBool, n, "admitted").data_ptr<bool>();
  constexpr int lists = kLists;
  auto options = old.options().dtype(at::kLong);
  auto counts = work_counts ? vector_on(*work_counts, device, at::kLong,
                                        kCountWords, "placement counts")
                            : at::zeros({kCountWords}, options);
  counts.narrow(0, lists, 1)
      .copy_(vector_on(refused, device, at::kLong, 1, "refused"));
  std::vector<Tensor> output;
  auto stream = at::cuda::getCurrentCUDAStream().stream();
  for (int i = 0; i < lists; ++i) {
    WorkList list = static_cast<WorkList>(i);
    bool enabled = can_reject || list != WorkList::Rejected;
    auto offsets = at::empty({enabled ? n : 0}, options);
    if (enabled && n) {
      auto flags = thrust::make_transform_iterator(
          thrust::counting_iterator<int64_t>(0),
          NeedsWork{list, h, st, adm, previous});
      select_index_async<int64_t, int64_t>(
          n, flags, offsets.data_ptr<int64_t>(), counts.data_ptr<int64_t>() + i,
          device, stream);
    }
    output.push_back(offsets);
  }
  const auto host = counts.cpu();
  const auto *lengths = host.data_ptr<int64_t>();
  for (int i = 0; i < lists; ++i)
    output[i] = output[i].narrow(0, 0, lengths[i]);
  return std::make_tuple(output, lengths[kRefusedCount], lengths[kFullCount]);
}

void finish_cache_insert(const CacheLayout &layout, const Tensor &sizes,
                         const Tensor &ov_sizes, const Tensor &keys,
                         const Tensor &tids, const Tensor &hits,
                         const Tensor &slots, const Tensor &old,
                         const Tensor &refused, bool publish) {
  const auto *k = key_vector(keys);
  auto dev = keys.device();
  c10::cuda::CUDAGuard guard(dev);
  auto [c, sz, osz] = cache_args(layout, sizes, ov_sizes, dev);
  auto n = keys.numel();
  if (n) {
    auto stream = at::cuda::getCurrentCUDAStream().stream();
    finish_cache_plan<<<(n + kBlock - 1) / kBlock, kBlock, 0, stream>>>(
        c, sz, osz,
        vector_on(tids, dev, at::kLong, n, "table IDs").data_ptr<int64_t>(), n,
        vector_on(hits, dev, at::kBool, n, "hits").data_ptr<bool>(),
        vector_on(slots, dev, at::kLong, n, "slots").data_ptr<int64_t>(), k,
        reinterpret_cast<const Key *>(
            vector_on(old, dev, keys.scalar_type(), n, "previous keys")
                .data_ptr()),
        vector_on(refused, dev, at::kLong, 1, "refusals").data_ptr<int64_t>(),
        publish);
    DEMB_CUDA_KERNEL_LAUNCH_CHECK();
  }
}
} // namespace
} // namespace dyn_emb::inclusive

void bind_inclusive_placement(pybind11::module &m) {
  using namespace dyn_emb::inclusive;
  using pybind11::arg;
  m.def("storage_lookup_admit_insert", &storage_lookup_admit_insert,
        arg("keys"), arg("tids"), arg("layout"), arg("rows"), arg("scores"),
        arg("policy"), arg("frequency"), arg("increments"),
        arg("probability_mask"), arg("four_lanes"), arg("bucket_sizes"),
        arg("row_counts"), arg("row_limits"), arg("insert_policy"),
        arg("insert_scores"), arg("use_totals"), arg("work_counts"),
        arg("retry_offsets") = std::nullopt);
  m.def("undo_storage_inserts", &undo_storage_inserts);
  m.def("evict_storage_misses", &evict_storage_misses);
  m.def("undo_storage_evictions", &undo_storage_evictions);
  m.def("cache_lookup_and_insert_and_evict",
        &cache_lookup_and_insert_and_evict);
  m.def("new_placement_counts", [](const Tensor &tids) {
    return at::zeros({kCountWords}, tids.options());
  });
  m.def("compact_placement", &compact_placement);
  m.def("compact_placement",
        [](const Tensor &hits, const Tensor &stored, const Tensor &admitted,
           const Tensor &old, const Tensor &refused, bool can_reject) {
          auto [work, failures, unused] = compact_placement(
              hits, stored, admitted, old, refused, can_reject, std::nullopt);
          return std::make_tuple(work, failures);
        });
  m.def("finish_cache_insert", &finish_cache_insert);
}
#endif
