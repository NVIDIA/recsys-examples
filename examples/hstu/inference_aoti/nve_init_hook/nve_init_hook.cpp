// Copyright 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "nve_loader_plugin.h"

#include <cstdio>
#include <exception>
#include <memory>

using recsys::nve_loader::NveLoaderPlugin;

// Called once per model, before constructing the AOTI package loader.
extern "C" void* triton_pytorch_model_init(
    const char* model_dir, int device_index) noexcept {
  try {
    auto plugin = std::make_unique<NveLoaderPlugin>(model_dir ? model_dir : "");
    if (!plugin->requires_aoti_loader()) {
      plugin->create_state(nullptr, device_index < 0 ? 0 : device_index);
      std::fprintf(stderr, "[nve-init-hook] loaded NVE 26.05 layers\n");
    }
    return plugin.release();
  } catch (const std::exception& error) {
    std::fprintf(
        stderr, "[nve-init-hook] initialization failed: %s\n", error.what());
  } catch (...) {
    std::fprintf(stderr, "[nve-init-hook] initialization failed\n");
  }
  return nullptr;
}

// Called for each newly constructed AOTI loader. NVE 26.10 must update the
// marker constants of the exact loader that will execute the exported graph.
extern "C" int triton_pytorch_model_init_loader(
    void* state, void* loader, int device_index) noexcept {
  if (!state || !loader) {
    return -1;
  }
  try {
    auto& plugin = *static_cast<NveLoaderPlugin*>(state);
    if (plugin.requires_aoti_loader()) {
      plugin.create_state(loader, device_index < 0 ? 0 : device_index);
      std::fprintf(
          stderr, "[nve-init-hook] bound default NVE layers to AOTI loader\n");
    }
    return 0;
  } catch (const std::exception& error) {
    std::fprintf(stderr, "[nve-init-hook] binding failed: %s\n", error.what());
  } catch (...) {
    std::fprintf(stderr, "[nve-init-hook] binding failed\n");
  }
  return -1;
}

extern "C" void triton_pytorch_model_fini(void* state) noexcept {
  delete static_cast<NveLoaderPlugin*>(state);
}
