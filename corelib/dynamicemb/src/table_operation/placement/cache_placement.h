// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <ATen/core/Tensor.h>
#include <ATen/cuda/CUDAEvent.h>
#include <memory>

namespace dyn_emb::table {
struct KeyTable;
}

namespace dyn_emb::placement {
// Only storage creates queue lengths. Cache retries on the producer stream
// reuse the eviction statistics but must start with zero refusals.
struct StoragePlacementCounts {
  at::Tensor values;
  c10::cuda::CUDAStream stream;
  std::shared_ptr<table::KeyTable> storage;
  uint64_t storage_mutation;
  bool cache_started = false;
};

// Keep the exact lengths with the offsets that produced them. Mixing counts
// from a different batch could underallocate the compacted outputs.
struct CachePlacement {
  at::Tensor keys, tids, rows, actions, slots, previous_keys, offsets, host_counts;
  c10::cuda::CUDAStream stream;
  std::shared_ptr<table::KeyTable> cache;
  std::shared_ptr<table::KeyTable> storage;
  uint64_t storage_mutation = 0;
  at::cuda::CUDAEvent counts_ready;
  bool synchronized = false;

  void synchronize();
};
} // namespace dyn_emb::placement
