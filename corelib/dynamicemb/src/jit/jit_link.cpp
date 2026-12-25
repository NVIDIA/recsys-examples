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
#include <unordered_map>
#include <utility>
#include <vector>

#include <cuda_runtime_api.h>
#include <nvJitLink.h>

namespace dyn_emb {
namespace {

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

// Source material for a custom score_function, kept device-agnostic so the
// module can be (re)linked per device. cc is the arch numba compiled the LTO-IR
// for; all devices in a (homogeneous) process share it.
struct RegInfo {
  std::vector<char> ltoir;
  std::vector<char> cust;
  int cc_major = 0;
  int cc_minor = 0;
};

std::mutex g_mu;
std::vector<char> g_lex_fatbin;                 // device-agnostic default fatbin
std::unordered_map<int64_t, RegInfo> g_reg;     // key != 0 -> registration source
// A CUmodule is bound to the context it was loaded in, so cache one module per
// (device, key). key 0 == default (Lex). This makes eviction correct when a
// single process drives more than one GPU (each device gets its own module).
std::map<std::pair<int, int64_t>, EvictModule> g_mod;

void cu_check(CUresult r, const char *what) {
  if (r != CUDA_SUCCESS) {
    const char *msg = nullptr;
    cuGetErrorString(r, &msg);
    throw std::runtime_error(std::string("dynamicemb jit_link: ") + what +
                             " failed: " + (msg ? msg : "unknown"));
  }
}

int current_device() {
  CUdevice d;
  cu_check(cuCtxGetDevice(&d), "cuCtxGetDevice");
  return static_cast<int>(d);
}

EvictModule load_from_image(const void *image, const char *ctx) {
  EvictModule m;
  cu_check(cuModuleLoadData(&m.module, image), ctx);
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

EvictModule link_custom(const RegInfo &r) {
  char arch[32];
  std::snprintf(arch, sizeof(arch), "-arch=sm_%d%d", r.cc_major, r.cc_minor);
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
  jl_check(nvJitLinkAddData(handle, NVJITLINK_INPUT_FATBIN, r.cust.data(),
                            r.cust.size(), "evict_custom"),
           "nvJitLinkAddData(custom fatbin)");
  jl_check(nvJitLinkAddData(handle, NVJITLINK_INPUT_LTOIR, r.ltoir.data(),
                            r.ltoir.size(), "user_score_fn"),
           "nvJitLinkAddData(user ltoir)");
  jl_check(nvJitLinkComplete(handle), "nvJitLinkComplete");
  size_t cubin_size = 0;
  jl_check(nvJitLinkGetLinkedCubinSize(handle, &cubin_size),
           "nvJitLinkGetLinkedCubinSize");
  std::vector<char> cubin(cubin_size);
  jl_check(nvJitLinkGetLinkedCubin(handle, cubin.data()),
           "nvJitLinkGetLinkedCubin");
  return load_from_image(cubin.data(), "cuModuleLoadData(custom cubin)");
}

// Build (or fetch cached) the module for (dev, key) in the CURRENT context.
// Caller must hold g_mu.
EvictModule &get_module_locked(int dev, int64_t key) {
  auto it = g_mod.find({dev, key});
  if (it != g_mod.end())
    return it->second;
  EvictModule m;
  if (key == 0) {
    if (g_lex_fatbin.empty())
      throw std::runtime_error("dynamicemb jit_link: default evict fatbin not "
                               "set (call demb_set_lex_fatbin first)");
    m = load_from_image(g_lex_fatbin.data(), "cuModuleLoadData(lex fatbin)");
  } else {
    auto r = g_reg.find(key);
    if (r == g_reg.end())
      throw std::runtime_error("dynamicemb jit_link: score_function key " +
                               std::to_string(key) + " not registered");
    m = link_custom(r->second);
  }
  return g_mod.emplace(std::make_pair(dev, key), m).first->second;
}

} // namespace

void demb_set_lex_fatbin(const void *lex, size_t lex_size) {
  std::lock_guard<std::mutex> lk(g_mu);
  // Set-once: the default (Lex) fatbin bytes are device-agnostic; per-device
  // modules are loaded lazily from them. Ignore repeat calls so the stored bytes
  // never diverge. (Python's ensure_lex_fatbin_loaded() is already idempotent.)
  if (!g_lex_fatbin.empty())
    return;
  g_lex_fatbin.assign(static_cast<const char *>(lex),
                      static_cast<const char *>(lex) + lex_size);
}

void demb_register_score_function(int64_t key, const void *ltoir,
                                  size_t ltoir_size, const void *cust,
                                  size_t cust_size, int cc_major,
                                  int cc_minor) {
  if (key == 0)
    throw std::runtime_error("dynamicemb jit_link: score_function key 0 is "
                             "reserved for the default evictor");
  // Table creation can register a callback before the first CUDA tensor.
  // Materialize the runtime's current context before using the driver API.
  CUcontext context = nullptr;
  cu_check(cuCtxGetCurrent(&context), "cuCtxGetCurrent");
  if (!context) {
    const auto err = cudaFree(nullptr);
    if (err != cudaSuccess)
      throw std::runtime_error(std::string("dynamicemb jit_link: CUDA init failed: ") +
                               cudaGetErrorString(err));
  }
  std::lock_guard<std::mutex> lk(g_mu);
  RegInfo &r = g_reg[key];
  if (r.ltoir.empty()) { // first registration of this key: record the source
    r.ltoir.assign(static_cast<const char *>(ltoir),
                   static_cast<const char *>(ltoir) + ltoir_size);
    r.cust.assign(static_cast<const char *>(cust),
                  static_cast<const char *>(cust) + cust_size);
    r.cc_major = cc_major;
    r.cc_minor = cc_minor;
  }
  // Eager-build for the current device so the link cost stays at table-creation
  // time (not the first forward). Other devices link lazily on first use.
  get_module_locked(current_device(), key);
}

CUfunction demb_get_evict_fn(int64_t key, bool overflow) {
  std::lock_guard<std::mutex> lk(g_mu);
  EvictModule &m = get_module_locked(current_device(), key);
  return overflow ? m.ovf : m.noovf;
}

CUfunction demb_get_insert_fn(int64_t key) {
  std::lock_guard<std::mutex> lk(g_mu);
  EvictModule &m = get_module_locked(current_device(), key);
  return m.insert;
}

CUfunction demb_get_insert_collect_fn(int64_t key) {
  std::lock_guard<std::mutex> lk(g_mu);
  EvictModule &m = get_module_locked(current_device(), key);
  return m.insert_collect;
}

CUfunction demb_get_ordered_victims_fn(int64_t key) {
  std::lock_guard<std::mutex> lk(g_mu);
  auto &m = get_module_locked(current_device(), key);
  if (!m.ordered_victims)
    cu_check(cuModuleGetFunction(&m.ordered_victims, m.module,
                                 DYN_EMB_EVICT_NAME("dyn_emb_ordered_victims")),
             "cuModuleGetFunction(ordered victims)");
  return m.ordered_victims;
}

void demb_launch_ordered_victims(CUfunction fn, OrderedPlacementVictims params,
                                 int blocks, int threads, CUstream stream) {
  void *args[] = {&params};
  cu_check(cuLaunchKernel(fn, blocks, 1, 1, threads, 1, 1, 0, stream, args,
                          nullptr),
           "cuLaunchKernel(ordered victims)");
}

void demb_launch_evict(CUfunction fn, EvictParams params, int64_t batch,
                       CUstream stream) {
  constexpr int BLOCK = 256;
  if (batch <= 0)
    return;
  unsigned grid = static_cast<unsigned>((batch + BLOCK - 1) / BLOCK);
  void *args[] = {&params};
  cu_check(cuLaunchKernel(fn, grid, 1, 1, BLOCK, 1, 1, 0, stream, args,
                          nullptr),
           "cuLaunchKernel(evict)");
}

namespace {
constexpr int kPlacementThreads = 128;
}

PlacementLaunch demb_prepare_placement(int64_t key, int64_t batch, int num_sms) {
  std::lock_guard<std::mutex> lk(g_mu);
  auto &m = get_module_locked(current_device(), key);
  if (!m.placement_blocks_per_sm) {
    cu_check(cuModuleGetFunction(&m.placement, m.module,
                                 DYN_EMB_EVICT_NAME("dyn_emb_placement_victims")),
             "cuModuleGetFunction(placement victims)");
    cu_check(cuOccupancyMaxActiveBlocksPerMultiprocessor(
                 &m.placement_blocks_per_sm, m.placement, kPlacementThreads, 0),
             "cuOccupancyMaxActiveBlocksPerMultiprocessor(placement victims)");
  }
  constexpr int warps = kPlacementThreads / 32;
  const int resident = m.placement_blocks_per_sm * num_sms;
  return {m.placement, static_cast<int>(std::min<int64_t>(
                           resident, (batch + warps - 1) / warps))};
}

void PlacementLaunch::launch(PlacementVictims params, CUstream stream) const {
  void *args[] = {&params};
  cu_check(cuLaunchKernel(kernel, blocks, 1, 1, kPlacementThreads, 1, 1, 0,
                          stream, args, nullptr),
           "cuLaunchKernel(placement victims)");
}

} // namespace dyn_emb
