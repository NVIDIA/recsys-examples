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

#include <cstdint>
#include <cuda.h>
#include <string>

#include "evict_abi.cuh"

namespace dyn_emb {

struct PlacementLaunch {
  CUfunction kernel;
  int blocks;
  void launch(PlacementVictims params, CUstream stream) const;
};

struct EvictModule;

// A table binds its two-column eviction policy once, on its own CUDA context.
// The context cache owns the module, so launches and captured CUDA graphs
// remain valid when a table grows or drops its Python handle.
class EvictionPolicy {
 public:
  // An empty LTO image selects the packaged (frequency, timestamp) comparator.
  EvictionPolicy(const std::string &fatbin, const std::string &ltoir);
  bool is_custom() const;
  int device_index() const { return device_; }
  void check_context() const;

  void insert(EvictParams params, CUstream stream) const;
  void insert_and_evict(EvictParams params, bool overflow, CUstream stream) const;
  PlacementLaunch make_victim_launch(int64_t batch, int num_sms) const;
  // The built-in deterministic comparator lives in the extension.
  CUfunction ordered_victim_kernel() const;

 private:
  CUcontext context_;
  CUdevice device_;
  const EvictModule *module_;
};

void demb_launch_ordered_victims(CUfunction fn, OrderedPlacementVictims params,
                                 int blocks, int threads, CUstream stream);

} // namespace dyn_emb
