// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0

#include "table_view.cuh"
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cooperative_groups.h>

namespace dyn_emb::rehash {
using table::Bucket;
using table::OptionalTensor;
using table::Table;
using table::Tensor;
using table::make_table;
using table::table_capacity;
using table::check_tensor_vector;

namespace cg = cooperative_groups;
using Warp = cg::thread_block_tile<32, cg::thread_block>;
constexpr int kThreads = 256;

// Views are sliced to one logical table. Slot and row numbers are table local.
using Region = std::tuple<Tensor, OptionalTensor, OptionalTensor>;
struct Map {
  Table table;
  int64_t *rows;
  int32_t *pins;
};

struct Migration {
  Map src, dst;
  int32_t *sizes;
  int64_t *dst_slot_by_src; // SLOT only: destination indexed by source slot
  int64_t global_capacity;

  __device__ int64_t destination_bucket(int64_t hash) const {
    return home_bucket_of(hash, 0, dst.table.num_buckets_,
                          dst.table.bucket_capacity(), &global_capacity, 0);
  }

  // There is exactly one warp writing a destination bucket at any time.
  // Follow the same aligned, cyclic probe as lookup. Only empty slots are
  // available: reclaimed rows are installed after all live keys.
  __device__ bool place(Warp warp, int64_t from, int64_t id, int64_t first,
                        bool reclaimed) const {
    const auto width = dst.table.bucket_capacity();
    auto b = dst.table[id];
    for (int64_t step = 0; step < width; step += 32) {
      const auto offset = step + warp.thread_rank();
      auto slot = first + offset;
      if (slot >= width)
        slot -= width;
      const auto mask =
          warp.ballot(offset < width && *b.keys(slot) == Bucket::EmptyKey);
      if (!mask)
        continue;
      if (warp.thread_rank() == __ffs(mask) - 1) {
        const auto to = id * width + slot;
        if (dst_slot_by_src)
          dst_slot_by_src[from] = to;
        else
          dst.rows[to] = src.rows[from];
        if (reclaimed) {
          *b.keys(slot) = Bucket::ReclaimKey;
          *b.digests(slot) = Bucket::reclaimed_digest();
        } else {
          auto old = src.table[from / width];
          const auto s = from % width;
          *b.keys(slot) = *old.keys(s);
          *b.digests(slot) = *old.digests(s);
          *b.scores(slot) = *old.scores(s);
          if (b.num_scores() == 2)
            *b.scores(slot, 1) = *old.scores(s, 1);
          if (src.pins)
            dst.pins[to] = src.pins[from];
          ++sizes[id];
        }
      }
      warp.sync();
      return true;
    }
    return false;
  }
};

__device__ inline int64_t warp_id() {
  return (int64_t(blockIdx.x) * kThreads + threadIdx.x) / 32;
}

__device__ inline int64_t probe_start(int64_t hash, int64_t width) {
  return hash % width / Bucket::BufferDim * Bucket::BufferDim;
}

// If new_count is a multiple of old_count, (g % new_count) % old_count
// equals g % old_count, including for a folded global bucket map. One warp
// owns the old bucket and all its children. Process slots in physical order.
__global__ void split_buckets(Migration m) {
  auto warp = cg::tiled_partition<32>(cg::this_thread_block());
  const auto id = warp_id();
  const int64_t old_count = m.src.table.num_buckets_;
  if (id >= old_count)
    return;
  auto b = m.src.table[id];
  const auto width = b.capacity();
  bool has_reclaimed = false;
  for (int64_t i = 0; i < width; i += 32) {
    const auto slot = i + warp.thread_rank();
    const auto key = slot < width ? *b.keys(slot) : Bucket::EmptyKey;
    has_reclaimed |= key == Bucket::ReclaimKey;
    const auto hash = Bucket::hash(key);
    const auto dest = m.destination_bucket(hash);
    const auto start = probe_start(hash, width);
    auto live = warp.ballot(Bucket::is_valid(key));
    while (live) {
      const int lane = __ffs(live) - 1;
      const auto target = warp.shfl(dest, lane);
      const auto first = warp.shfl(start, lane);
      const bool ok = m.place(warp, id * width + i + lane, target, first, false);
      CUDA_KERNEL_ASSERT(ok);
      live &= live - 1;
    }
  }
  if (!m.src.rows || !warp.any(has_reclaimed))
    return;

  // Even a single child has room for all the parent's remaining rows.
  // Spread them round-robin across the children without a CAS or a counter.
  const int64_t children = m.dst.table.num_buckets_ / old_count;
  int64_t next = 0;
  for (int64_t i = 0; i < width; i += 32) {
    const auto slot = i + warp.thread_rank();
    auto erased = warp.ballot(slot < width && *b.keys(slot) == Bucket::ReclaimKey &&
                              m.src.rows[id * width + slot] >= 0);
    while (erased) {
      const auto s = i + __ffs(erased) - 1;
      const bool ok = m.place(warp, id * width + s, id + next * old_count, s, true);
      CUDA_KERNEL_ASSERT(ok);
      if (++next == children)
        next = 0;
      erased &= erased - 1;
    }
  }
}

// At a non-integral growth step, several parents can feed one bucket.
// Group a bounded slice by destination only. Stable sorting plus serial
// slices on the same stream preserve old slot order across slice boundaries.
__global__ void compute_destination_buckets(Migration m, int64_t base, int64_t n,
                                            int64_t *dst_bucket_ids) {
  const auto i = int64_t(blockIdx.x) * kThreads + threadIdx.x;
  if (i >= n)
    return;
  const auto width = m.src.table.bucket_capacity();
  const auto s = base + i;
  const auto key = *m.src.table[s / width].keys(s % width);
  dst_bucket_ids[i] =
      Bucket::is_valid(key) ? m.destination_bucket(Bucket::hash(key)) : -1;
}

__global__ void merge_buckets(Migration m, int64_t base, int64_t n,
                              const int64_t *dst_bucket_ids,
                              const int64_t *sorted_input_positions, int32_t *failed) {
  auto warp = cg::tiled_partition<32>(cg::this_thread_block());
  const auto begin = warp_id();
  if (begin >= n)
    return;
  const auto id = dst_bucket_ids[begin];
  if (id < 0 || (begin && dst_bucket_ids[begin - 1] == id))
    return;
  const auto width = m.src.table.bucket_capacity();
  for (auto j = begin; j < n && dst_bucket_ids[j] == id; ++j) {
    const auto from = base + sorted_input_positions[j];
    const auto key = *m.src.table[from / width].keys(from % width);
    if (!m.place(warp, from, id, probe_start(Bucket::hash(key), width), false)) {
      if (!warp.thread_rank())
        atomicExch(failed, 1);
      return;
    }
  }
}

// With multiple parents, a source bucket's reclaimed rows may not fit in any
// one of its children. Prefixes give each free slot and each reclaimed row a
// stable ordinal. Only per-bucket scratch is needed, even for a large table.
__global__ void count_reclaimed(Map src, int64_t *counts) {
  auto warp = cg::tiled_partition<32>(cg::this_thread_block());
  const auto id = warp_id();
  if (id >= src.table.num_buckets_)
    return;
  auto b = src.table[id];
  int64_t count = 0;
  for (int64_t i = 0; i < b.capacity(); i += 32) {
    const auto s = i + warp.thread_rank();
    count += __popc(warp.ballot(s < b.capacity() && *b.keys(s) == Bucket::ReclaimKey &&
                                src.rows[id * b.capacity() + s] >= 0));
  }
  if (!warp.thread_rank())
    counts[id] = count;
}

__global__ void distribute_reclaimed(Migration m, const int64_t *erased_end,
                                     const int64_t *free_end) {
  auto warp = cg::tiled_partition<32>(cg::this_thread_block());
  const auto id = warp_id();
  const auto n = erased_end[m.src.table.num_buckets_ - 1];
  if (!n || id >= m.dst.table.num_buckets_)
    return;

  // Divide free slots into n intervals of length q or q+1. Each bucket
  // takes the rows whose intervals start in it, filling its first vacancies.
  // Integer division avoids multiplying two potentially large capacities.
  const auto total = free_end[m.dst.table.num_buckets_ - 1];
  CUDA_KERNEL_ASSERT(total >= n);
  const auto q = total / n, extra = total % n;
  const auto cut = (q + 1) * extra;
  const auto begin = id ? free_end[id - 1] : 0;
  auto rank = begin < cut ? (begin + q) / (q + 1)
                          : extra + (begin - cut + q - 1) / q;
  const auto width = m.dst.table.bucket_capacity();
  int64_t next = 0;
  for (; rank < n && rank * q + min(rank, extra) < free_end[id]; ++rank) {
    // Locate this ordinal among the old buckets and then among its slots.
    int64_t lo = 0, hi = m.src.table.num_buckets_;
    while (lo < hi) {
      const auto mid = lo + (hi - lo) / 2;
      if (erased_end[mid] <= rank)
        lo = mid + 1;
      else
        hi = mid;
    }
    auto b = m.src.table[lo];
    auto k = rank - (lo ? erased_end[lo - 1] : 0);
    for (int64_t i = 0; i < width; i += 32) {
      const auto s = i + warp.thread_rank();
      auto mask = warp.ballot(s < width && *b.keys(s) == Bucket::ReclaimKey &&
                              m.src.rows[lo * width + s] >= 0);
      if (k >= __popc(mask)) {
        k -= __popc(mask);
        continue;
      }
      while (k-- > 0)
        mask &= mask - 1;
      const auto from = lo * width + i + __ffs(mask) - 1;
      const bool ok = m.place(warp, from, id, next, true);
      CUDA_KERNEL_ASSERT(ok);
      ++next;
      break;
    }
  }
}

static void rehash_by_destination(Migration m, const Tensor &sizes,
                                  cudaStream_t stream) {
  constexpr int64_t chunk = 1 << 18;
  auto failed = at::zeros({}, sizes.options());
  const auto capacity = table_capacity(m.src.table);
  auto opts = sizes.options().dtype(at::kLong);
  for (int64_t base = 0; base < capacity; base += chunk) {
    const auto n = std::min(chunk, capacity - base);
    auto dst_bucket_ids = at::empty({n}, opts);
    compute_destination_buckets<<<(n + kThreads - 1) / kThreads, kThreads, 0, stream>>>(
        m, base, n, dst_bucket_ids.data_ptr<int64_t>());
    DEMB_CUDA_KERNEL_LAUNCH_CHECK();
    auto [sorted_bucket_ids, sorted_input_positions] =
        at::sort(dst_bucket_ids, /*stable=*/true, /*dim=*/0, false);
    constexpr int warps = kThreads / 32;
    merge_buckets<<<(n + warps - 1) / warps, kThreads, 0, stream>>>(
        m, base, n, sorted_bucket_ids.data_ptr<int64_t>(),
        sorted_input_positions.data_ptr<int64_t>(), failed.data_ptr<int32_t>());
    DEMB_CUDA_KERNEL_LAUNCH_CHECK();
  }
  // A non-integral resize can overfill a bucket. Never publish a partial map.
  TORCH_CHECK(!failed.item<int32_t>(),
              "deterministic rehash would overflow a destination bucket");
  if (!m.src.rows)
    return;
  constexpr int warps = kThreads / 32;
  auto counts = at::empty({int64_t(m.src.table.num_buckets_)}, opts);
  count_reclaimed<<<(counts.numel() + warps - 1) / warps, kThreads, 0, stream>>>(
      m.src, counts.data_ptr<int64_t>());
  DEMB_CUDA_KERNEL_LAUNCH_CHECK();
  auto erased_end = counts.cumsum(0);
  auto free_end = (m.dst.table.bucket_capacity_ - sizes).cumsum(0, at::kLong);
  distribute_reclaimed<<<(sizes.numel() + warps - 1) / warps, kThreads, 0, stream>>>(
      m, erased_end.data_ptr<int64_t>(), free_end.data_ptr<int64_t>());
  DEMB_CUDA_KERNEL_LAUNCH_CHECK();
}

static OptionalTensor rehash_table(const Region &source, const Region &destination,
                                   const Tensor &sizes, int64_t width,
                                   int64_t scores, int64_t global_capacity) {
  const auto dev = sizes.device();
  TORCH_CHECK(dev.is_cuda() && width > 0 && width % Bucket::BufferDim == 0,
              "expected CUDA rehash with aligned bucket width");
  c10::cuda::CUDAGuard guard(dev);
  auto view = [&](const Region &region) {
    const auto &[storage, rows, pins] = region;
    auto table = make_table(storage, width, scores, dev);
    const auto cap = table_capacity(table);
    if (rows)
      check_tensor_vector(*rows, dev, at::kLong, cap, "rows");
    if (pins)
      check_tensor_vector(*pins, dev, at::kInt, cap, "pins");
    return Map{table, rows ? rows->data_ptr<int64_t>() : nullptr,
               pins ? pins->data_ptr<int32_t>() : nullptr};
  };
  auto src = view(source), dst = view(destination);
  check_tensor_vector(sizes, dev, at::kInt, dst.table.num_buckets_,
                      "bucket sizes");
  TORCH_CHECK(dst.table.num_buckets_ >= src.table.num_buckets_ &&
                  std::get<1>(source).has_value() == std::get<1>(destination).has_value() &&
                  std::get<2>(source).has_value() == std::get<2>(destination).has_value() &&
                  (!global_capacity || (global_capacity >= table_capacity(dst.table) &&
                                        global_capacity % width == 0)),
              "incompatible rehash regions");
  OptionalTensor dst_slot_by_src;
  if (!std::get<1>(source))
    dst_slot_by_src =
        at::full({table_capacity(src.table)}, -1, sizes.options().dtype(at::kLong));
  if (!src.table.num_buckets_)
    return dst_slot_by_src;
  TORCH_CHECK(src.table.storage_ != dst.table.storage_, "rehash needs a fresh table");
  auto stream = at::cuda::getCurrentCUDAStream().stream();
  Migration m{src, dst, sizes.data_ptr<int32_t>(),
              dst_slot_by_src ? dst_slot_by_src->data_ptr<int64_t>() : nullptr,
              global_capacity};
  if (dst.table.num_buckets_ % src.table.num_buckets_) {
    rehash_by_destination(m, sizes, stream);
    return dst_slot_by_src;
  }
  constexpr int warps = kThreads / 32;
  const auto blocks = (src.table.num_buckets_ + warps - 1) / warps;
  split_buckets<<<blocks, kThreads, 0, stream>>>(m);
  DEMB_CUDA_KERNEL_LAUNCH_CHECK();
  return dst_slot_by_src;
}
} // namespace dyn_emb::rehash

void bind_deterministic_rehash(pybind11::module &m) {
  m.def("table_rehash_ordered", &dyn_emb::rehash::rehash_table,
        "Rehash one storage table into an empty region in old slot order.");
}
