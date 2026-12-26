// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <ATen/core/Tensor.h>
#include <ATen/cuda/CUDAEvent.h>
#include <vector>

namespace dyn_emb {

struct MappedHostTable {
  char *base;
  int64_t rows;
};

// An empty result selects the ordinary GPU exchange.
std::vector<MappedHostTable>
writeback_destinations(const std::vector<at::Tensor> &tables, const at::Tensor &values,
                       int64_t num_tables, int64_t row_elements,
                       c10::cuda::CUDAStream producer);

void writeback_host_rows(const std::vector<MappedHostTable> &tables,
                         const at::Tensor &rows, const at::Tensor &table_ids,
                         const at::Tensor &values, at::cuda::CUDAEvent &ready);

} // namespace dyn_emb
