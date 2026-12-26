// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <pybind11/pybind11.h>

namespace dyn_emb::placement {
void bind_storage_key_placement(pybind11::module &m);
void bind_cache_key_placement(pybind11::module &m);
void bind_compact_placement_results(pybind11::module &m);
} // namespace dyn_emb::placement
