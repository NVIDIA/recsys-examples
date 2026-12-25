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

// Runtime loader/linker for the LruLfu eviction cubins. The default (Lex)
// evictor is a prebuilt complete fatbin loaded directly; a custom score_function
// is a numba-compiled LTO-IR linked into the custom fatbin via nvJitLink. Both
// expose the dyn_emb_evict_entry_{ovf,noovf}_abi<N> entries (N is
// DYN_EMB_EVICT_ABI, evict_abi.cuh: an image of another EvictParams layout does
// not export them, and loading it raises) and are launched the same way.
// Includable by both nvcc (insert_and_evict.cu routing) and the host
// compiler (jit_link.cpp) -- only cuda.h + the POD EvictParams.
#pragma once

#include <cstddef>
#include <cstdint>
#include <cuda.h>

#include "evict_abi.cuh"

namespace dyn_emb {

// Register the default (Lex) evictor fatbin bytes (complete SASS). Called once
// from Python for any LruLfu table; no numba, and the custom fatbin is NOT
// needed for the default eviction path.
void demb_set_lex_fatbin(const void *lex, size_t lex_size);

// Link a numba-compiled user_score_fn (LTO-IR) into the custom evict fatbin
// (passed here only when a score_function is actually used) for the given device
// compute capability, and cache the resulting entries under `key`. Idempotent
// per key. Throws std::runtime_error on link/load failure.
void demb_register_score_function(int64_t key, const void *ltoir,
                                  size_t ltoir_size, const void *cust,
                                  size_t cust_size, int cc_major, int cc_minor);

// Evict entry CUfunction for (key, overflow). key == 0 selects the default Lex
// evictor (loaded lazily from the packaged fatbin; no numba). key != 0 must have
// been registered via demb_register_score_function.
CUfunction demb_get_evict_fn(int64_t key, bool overflow);

// Plain-insert entry CUfunction for `key` (same key space and module as
// demb_get_evict_fn). Routes a full-bucket eviction through the ranked
// comparator instead of the single-score reduce(). Launch it with
// demb_launch_evict (same by-value EvictParams contract).
CUfunction demb_get_insert_fn(int64_t key);

// Plain-insert entry that ALSO retains evicted victims' (key, table_id) into
// EvictParams::evicted_keys / evicted_table_ids (count in evicted_counter). Same
// key space / module as demb_get_insert_fn; the "retain evicted keys" last-tier
// path for LruLfu tables. Launch with demb_launch_evict.
CUfunction demb_get_insert_collect_fn(int64_t key);

// Launch the evict kernel over `batch` keys (block 256), passing `params` as the
// single by-value argument, on `stream`. Throws on launch error.
void demb_launch_evict(CUfunction fn, EvictParams params, int64_t batch,
                       CUstream stream);

// Resolve and size the launch before the probe starts locking slots.
struct PlacementLaunch {
  CUfunction kernel;
  int blocks;
  void launch(PlacementVictims params, CUstream stream) const;
};
PlacementLaunch demb_prepare_placement(int64_t key, int64_t batch, int num_sms);

// Resolve before lookup so an invalid registration cannot leave keys locked.
CUfunction demb_get_ordered_victims_fn(int64_t key);
void demb_launch_ordered_victims(CUfunction fn, OrderedPlacementVictims params,
                                 int blocks, int threads, CUstream stream);

} // namespace dyn_emb
