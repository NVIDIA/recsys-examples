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

#include "jit_link.h"

#include <algorithm>
#include <cstdio>
#include <map>
#include <mutex>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <cuda_runtime_api.h>
#include <nvJitLink.h>

namespace dyn_emb {

struct EvictModule {
  CUmodule module = nullptr;
  CUfunction ovf = nullptr;
  CUfunction noovf = nullptr;
  CUfunction insert = nullptr;
  CUfunction insert_collect = nullptr;
  CUfunction placement = nullptr;
  CUfunction ordered_victims = nullptr;
  int placement_blocks_per_sm = 0;
};

namespace {
constexpr int kPlacementThreads = 128;

void cu_check(CUresult r, const char *what) {
  if (r != CUDA_SUCCESS) {
    const char *msg = nullptr;
    cuGetErrorString(r, &msg);
    throw std::runtime_error(std::string("dynamicemb jit_link: ") + what +
                             " failed: " + (msg ? msg : "unknown"));
  }
}

EvictModule load_from_image(const void *image, bool custom) {
  EvictModule m;
  cu_check(cuModuleLoadData(&m.module, image), "cuModuleLoadData(eviction)");
  // If any entry is missing (e.g. a stale/mismatched image), unload the module
  // we just loaded before propagating -- otherwise it leaks. The entry points
  // are named for the EvictParams ABI they were built against
  // (DYN_EMB_EVICT_NAME), so an image from another layout is missing them all.
  try {
    cu_check(cuModuleGetFunction(&m.ovf, m.module,
                                 DYN_EMB_EVICT_NAME("dyn_emb_evict_entry_ovf")),
             "cuModuleGetFunction(ovf)");
    cu_check(cuModuleGetFunction(
                 &m.noovf, m.module,
                 DYN_EMB_EVICT_NAME("dyn_emb_evict_entry_noovf")),
             "cuModuleGetFunction(noovf)");
    cu_check(cuModuleGetFunction(&m.insert, m.module,
                                 DYN_EMB_EVICT_NAME("dyn_emb_insert_entry")),
             "cuModuleGetFunction(insert)");
    cu_check(cuModuleGetFunction(
                 &m.insert_collect, m.module,
                 DYN_EMB_EVICT_NAME("dyn_emb_insert_collect_entry")),
             "cuModuleGetFunction(insert_collect)");
    cu_check(cuModuleGetFunction(&m.placement, m.module,
                                 DYN_EMB_EVICT_NAME("dyn_emb_placement_victims")),
             "cuModuleGetFunction(placement victims)");
    cu_check(cuOccupancyMaxActiveBlocksPerMultiprocessor(
                 &m.placement_blocks_per_sm, m.placement, kPlacementThreads, 0),
             "cuOccupancyMaxActiveBlocksPerMultiprocessor(placement victims)");
    if (custom)
      cu_check(cuModuleGetFunction(&m.ordered_victims, m.module,
                                   DYN_EMB_EVICT_NAME("dyn_emb_ordered_victims")),
               "cuModuleGetFunction(ordered victims)");
  } catch (const std::exception &e) {
    cuModuleUnload(m.module);
    throw std::runtime_error(
        std::string(e.what()) +
        " -- the evict image does not export the entry points of EvictParams "
        "ABI " DYN_EMB_STR(DYN_EMB_EVICT_ABI)
        ": the extension and its evict fatbins were built from different "
        "sources. Rebuild both together (python setup.py install).");
  }
  return m;
}

EvictModule link_custom(const std::string &fatbin, const std::string &ltoir,
                        CUdevice device) {
  int major, minor;
  cu_check(cuDeviceGetAttribute(&major, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR,
                                device), "cuDeviceGetAttribute(major)");
  cu_check(cuDeviceGetAttribute(&minor, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR,
                                device), "cuDeviceGetAttribute(minor)");
  char arch[32];
  std::snprintf(arch, sizeof(arch), "-arch=sm_%d%d", major, minor);
  const char *opts[] = {arch, "-lto"};

  nvJitLinkHandle handle;
  auto jl_check = [&](nvJitLinkResult res, const char *what) {
    if (res != NVJITLINK_SUCCESS) {
      std::string log;
      size_t log_size = 0;
      if (nvJitLinkGetErrorLogSize(handle, &log_size) == NVJITLINK_SUCCESS &&
          log_size > 0) {
        log.resize(log_size);
        nvJitLinkGetErrorLog(handle, log.data());
      }
      throw std::runtime_error(std::string("dynamicemb jit_link: ") + what +
                               " failed: " + log);
    }
  };

  if (nvJitLinkCreate(&handle, 2, opts) != NVJITLINK_SUCCESS)
    throw std::runtime_error("dynamicemb jit_link: nvJitLinkCreate failed");
  // Destroy the linker handle on every exit path: jl_check throws on failure,
  // and load_from_image can throw too. jl_check reads the error log off `handle`
  // before it throws, so the handle is still live at that point.
  struct HandleGuard {
    nvJitLinkHandle &h;
    ~HandleGuard() { nvJitLinkDestroy(&h); }
  } handle_guard{handle};
  jl_check(nvJitLinkAddData(handle, NVJITLINK_INPUT_FATBIN, fatbin.data(),
                            fatbin.size(), "evict_custom"),
           "nvJitLinkAddData(custom fatbin)");
  jl_check(nvJitLinkAddData(handle, NVJITLINK_INPUT_LTOIR, ltoir.data(),
                            ltoir.size(), "user_score_fn"),
           "nvJitLinkAddData(user ltoir)");
  jl_check(nvJitLinkComplete(handle), "nvJitLinkComplete");
  size_t cubin_size = 0;
  jl_check(nvJitLinkGetLinkedCubinSize(handle, &cubin_size),
           "nvJitLinkGetLinkedCubinSize");
  std::vector<char> cubin(cubin_size);
  jl_check(nvJitLinkGetLinkedCubin(handle, cubin.data()),
           "nvJitLinkGetLinkedCubin");
  return load_from_image(cubin.data(), true);
}

void launch_evict(CUfunction fn, EvictParams &params, CUstream stream) {
  constexpr int block = 256;
  if (params.batch <= 0)
    return;
  unsigned grid = static_cast<unsigned>((params.batch + block - 1) / block);
  void *args[] = {&params};
  cu_check(cuLaunchKernel(fn, grid, 1, 1, block, 1, 1, 0, stream, args, nullptr),
           "cuLaunchKernel(evict)");
}
} // namespace

EvictionPolicy::EvictionPolicy(const std::string &fatbin,
                               const std::string &ltoir) {
  // Binding can precede the first CUDA tensor on this thread.
  cu_check(cuCtxGetCurrent(&context_), "cuCtxGetCurrent");
  if (!context_) {
    const auto err = cudaFree(nullptr);
    if (err != cudaSuccess)
      throw std::runtime_error(std::string("CUDA init failed: ") +
                               cudaGetErrorString(err));
    cu_check(cuCtxGetCurrent(&context_), "cuCtxGetCurrent");
  }
  cu_check(cuCtxGetDevice(&device_), "cuCtxGetDevice");

  // Numba has already remapped the logical columns in the compiled IR.
  // Cache by the exact IR and context. Map insertion preserves references.
  static std::mutex mutex;
  static std::map<std::pair<CUcontext, std::string>, EvictModule> modules;
  std::lock_guard<std::mutex> lock(mutex);
  const auto key = std::make_pair(context_, ltoir);
  auto it = modules.find(key);
  if (it == modules.end()) {
    auto module = ltoir.empty() ? load_from_image(fatbin.data(), false)
                                : link_custom(fatbin, ltoir, device_);
    it = modules.emplace(key, module).first;
  }
  module_ = &it->second;
}

bool EvictionPolicy::is_custom() const {
  return module_->ordered_victims != nullptr;
}

void EvictionPolicy::check_context() const {
  CUcontext current;
  cu_check(cuCtxGetCurrent(&current), "cuCtxGetCurrent");
  if (current != context_)
    throw std::runtime_error("EvictionPolicy belongs to another CUDA context");
}

void EvictionPolicy::insert(EvictParams params, CUstream stream) const {
  launch_evict(params.evicted_counter ? module_->insert_collect : module_->insert,
               params, stream);
}

void EvictionPolicy::insert_and_evict(EvictParams params, bool overflow,
                                      CUstream stream) const {
  launch_evict(overflow ? module_->ovf : module_->noovf, params, stream);
}

PlacementLaunch EvictionPolicy::make_victim_launch(int64_t batch,
                                                   int num_sms) const {
  constexpr int warps = kPlacementThreads / 32;
  const int resident = module_->placement_blocks_per_sm * num_sms;
  return {module_->placement, static_cast<int>(std::min<int64_t>(
                                  resident, (batch + warps - 1) / warps))};
}

CUfunction EvictionPolicy::ordered_victim_kernel() const {
  return module_->ordered_victims;
}

void demb_launch_ordered_victims(CUfunction fn, OrderedPlacementVictims params,
                                 int blocks, int threads, CUstream stream) {
  void *args[] = {&params};
  cu_check(cuLaunchKernel(fn, blocks, 1, 1, threads, 1, 1, 0, stream, args,
                          nullptr),
           "cuLaunchKernel(ordered victims)");
}

void PlacementLaunch::launch(PlacementVictims params, CUstream stream) const {
  void *args[] = {&params};
  cu_check(cuLaunchKernel(kernel, blocks, 1, 1, kPlacementThreads, 1, 1, 0,
                          stream, args, nullptr),
           "cuLaunchKernel(placement victims)");
}

} // namespace dyn_emb
