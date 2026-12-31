/******************************************************************************
# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES.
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

#include <pybind11/pybind11.h>
#include "state/private_stream.h"

namespace py = pybind11;

void bind_dyn_emb_op(py::module &m);
void bind_unique_op(py::module &m);
void bind_bucktiz_kernel_op(py::module &m);
void bind_optimizer_kernel_op(py::module &m);
void bind_utils(py::module &m);
void bind_index_calculation_op(py::module &m);
void bind_initializer_op(py::module &m);
void bind_table_operation(py::module &m);
void bind_vmm_op(py::module &m);
void bind_mixed_dim_view(py::module &m);
#ifndef DEMB_NO_HIER_OUTPUT_DIST // defined by setup.py without NCCL >= 2.30.7
void bind_hier_output_dist(py::module &m);
#endif

PYBIND11_MODULE(dynamicemb_extensions, m) {
  m.doc() = "DYNAMICEMB"; // Optional

  // The views first: entry points taking them are bound after.
  bind_mixed_dim_view(m);
  bind_dyn_emb_op(m);
  bind_unique_op(m);
  bind_bucktiz_kernel_op(m);
  bind_optimizer_kernel_op(m);
  bind_index_calculation_op(m);
  bind_initializer_op(m);
  bind_utils(m);
  bind_table_operation(m);
  pybind11::class_<dyn_emb::PrivateStream>(m, "_PrivateStream")
      .def(pybind11::init<c10::DeviceIndex>())
      .def_property_readonly("ptr", [](const dyn_emb::PrivateStream &stream) {
        return reinterpret_cast<uintptr_t>(stream.get().stream());
      });
  bind_vmm_op(m);
#ifndef DEMB_NO_HIER_OUTPUT_DIST
  bind_hier_output_dist(m);
#endif
}
