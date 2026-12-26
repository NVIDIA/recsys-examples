// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <ATen/core/Tensor.h>
#include <ATen/cuda/CUDAEvent.h>
#include <pybind11/pybind11.h>

namespace dyn_emb::placement {
// Keep the exact lengths with the offsets that produced them. Mixing counts
// from a different batch could underallocate the compacted outputs.
struct CachePlacement {
  at::Tensor keys, tids, status, rows, hits, slots, previous_keys, offsets, host_counts;
  c10::cuda::CUDAStream stream;
  at::cuda::CUDAEvent counts_ready;
  bool synchronized = false;

  void synchronize() {
    {
      pybind11::gil_scoped_release release;
      counts_ready.synchronize();
    }
    synchronized = true;
  }
};
} // namespace dyn_emb::placement
