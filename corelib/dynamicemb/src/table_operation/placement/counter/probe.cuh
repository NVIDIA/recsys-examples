// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "../counts.cuh"
#include "../probe.cuh"
#include "../views.cuh"
#include "../digest.cuh"

namespace dyn_emb::placement {
namespace {
struct Queue {
  int64_t *positions, *size;
  __device__ void push(int64_t i) const {
    positions[atomicAdd(size, int64_t{1})] = i;
  }
};

struct CounterWork : CounterView {
  Queue pending;
};

// Every lane participates, including storage hits and lanes past the end.
// A group of four threads takes one miss per round. The original owner
// keeps its storage probe and performs the admission update exactly once.
__device__ Probe cooperative_counter_probe(CounterWork c, Key key, int64_t hash,
                                            Home ch) {
  constexpr unsigned all = 0xffffffffu;
  const int lane = threadIdx.x % 32;
  const int base = threadIdx.x - lane;
  const bool search = ch.capacity != 0;
  const unsigned misses = __ballot_sync(all, search);
  __shared__ int owners[kBlock];
  __shared__ int64_t hits[kBlock], vacancies[kBlock];
  auto tile = cg::tiled_partition<4>(cg::this_thread_block());
  if (search)
    owners[base + __popc(misses & ((1u << lane) - 1))] = lane;
  __syncwarp();
  // Eight tiles per warp. Shuffle sources must participate even after
  // their own request has completed.
  const int count = __popc(misses);
  for (int j = 0; j < count; j += 8) {
    const int rank = j + lane / 4;
    const int owner = rank < count ? owners[base + rank] : 0;
    const auto q = __shfl_sync(all, key, owner);
    const auto h = __shfl_sync(all, hash, owner);
    const auto id = __shfl_sync(all, ch.id, owner);
    if (rank < count) {
      auto probe = placement_probe<4>(tile, c.map.table[id], q, h, c.sizes, id);
      if (tile.thread_rank() == 0) {
        hits[base + owner] = probe.hit;
        // As in claim(), the low bit distinguishes reclaimed slots.
        vacancies[base + owner] =
            2 * probe.vacant + (probe.original == Bucket::ReclaimKey);
      }
    }
  }
  __syncwarp();
  Probe result;
  if (search) {
    result.hit = hits[threadIdx.x];
    const auto vacant = vacancies[threadIdx.x];
    result.vacant = vacant / 2;
    result.original = (vacant & 1) ? Bucket::ReclaimKey : Bucket::EmptyKey;
  }
  return result;
}

// For a wide counter, separate read-only lookup from both mutations.
// A storage miss temporarily owns its unused slot and row outputs. Keep a
// positive code for hits and a negative code for vacancies, with a low
// bit for the sentinel the later CAS must verify. Zero means a full miss.
__device__ int64_t encode_probe_result(Probe p) {
  return p.hit >= 0 ? p.hit + 1
                    : -(2 * (p.vacant + 1) + (p.original == Bucket::ReclaimKey));
}

__device__ Probe decode_and_clear_probe_result(int64_t &code) {
  Probe p;
  if (code > 0) {
    p.hit = code - 1;
  } else if (code < 0) {
    p.vacant = -code / 2 - 1;
    if (code & 1)
      p.original = Bucket::ReclaimKey;
  }
  code = -1;
  return p;
}

constexpr int kWideCounter = 1024;
constexpr int kCounterLanes = 8;

// Each tile probes 256 digests per round. Load both vectors before
// following any candidate key. Preserve the first terminating segment
// and the earliest usable vacancy, including across the wraparound.
__device__ Probe probe_wide_counter(
    const cg::thread_block_tile<kCounterLanes, cg::thread_block> &tile,
    Bucket b, Key key, int64_t hash, bool full) {
  constexpr int stride = Bucket::BufferDim;
  constexpr int span = 2 * stride;
  constexpr int mask = kWideCounter - 1;
  static_assert(kWideCounter % (span * kCounterLanes) == 0);
  const auto target = Bucket::digest_to_vector(Bucket::hashcode_to_digest(hash));
  const auto empty = Bucket::digest_to_vector(Bucket::empty_digest());
  const auto tomb = Bucket::digest_to_vector(Bucket::reclaimed_digest());
  const int first = ((hash & mask) & ~(stride - 1)) + span * tile.thread_rank();
  Probe p;
#pragma unroll 1
  for (int step = 0; step < kWideCounter; step += kCounterLanes * span) {
    const int base = first + step;
    uint4 data[2];
    unsigned matches[2];
#pragma unroll
    for (int j = 0; j < 2; ++j)
      data[j] = load_probe_digests<false>(b, (base + j * stride) & mask);
#pragma unroll
    for (int j = 0; j < 2; ++j)
      matches[j] = digest_matches(data[j], target);
    int hit = -1, stop = -1, vacant = -1;
    bool reclaimed = false;
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      const int segment = (base + j * stride) & mask;
      if (hit < 0 && stop < 0) {
        hit = verify_matches(b, key, matches[j], segment);
        if (!full && hit < 0) {
          stop = b.find_in_segment(data[j], segment, empty, Bucket::EmptyKey);
          if (p.vacant < 0 && vacant < 0) {
            const int t = b.find_in_segment(data[j], segment, tomb, Bucket::ReclaimKey);
            reclaimed = t >= 0 && (stop < 0 || t < stop);
            vacant = reclaimed ? t : stop;
          }
        }
      }
    }
    if (finish_probe_window<kCounterLanes>(tile, p, full, hit, stop, vacant,
                                         reclaimed))
      break;
  }
  return p;
}

__global__ void lookup_wide_counters(CounterWork counter, const Key *keys,
                                     const int64_t *tids, int64_t *probes,
                                     Queue misses) {
  auto tile = cg::tiled_partition<kCounterLanes>(cg::this_thread_block());
  const auto pos =
      (int64_t(blockIdx.x) * blockDim.x + threadIdx.x) / kCounterLanes;
  if (pos >= *misses.size)
    return;
  const auto i = misses.positions[pos];
  const auto key = keys[i];
  const auto hash = Table::hash(key);
  const auto ch = get_home_bucket(counter.map, tids[i], hash);
  if (!ch.capacity)
    return;
  // No counter key, digest or size changes until the apply kernel.
  const int count = tile.thread_rank() == 0 ? counter.sizes[ch.id] : 0;
  auto p = probe_wide_counter(tile, counter.map.table[ch.id], key, hash,
                              tile.shfl(count, 0) == kWideCounter);
  if (tile.thread_rank() == 0)
    probes[i] = encode_probe_result(p);
}
} // namespace
} // namespace dyn_emb::placement
