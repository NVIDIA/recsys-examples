// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "jit/jit_link.h"
#include "score.cuh"
#include <c10/cuda/CUDAGuard.h>

namespace dyn_emb {

// Only two-column tables launch driver kernels. Bind their device before
// selecting a stream or mutating the table, even when another GPU is current.
class EvictionPolicyGuard {
 public:
  EvictionPolicyGuard(const EvictionPolicy *policy, c10::Device device,
                      int64_t num_scores, ScorePolicyType update) {
    TORCH_CHECK((num_scores == 2) == (policy != nullptr) &&
                    (update != ScorePolicyType::LruLfu || policy),
                "two-column inserts require a matching EvictionPolicy");
    if (policy) {
      guard_.set_device(device);
      policy->check_context();
    }
  }

 private:
  c10::cuda::OptionalCUDAGuard guard_;
};

} // namespace dyn_emb
