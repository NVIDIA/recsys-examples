// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <c10/cuda/CUDAStream.h>

namespace dyn_emb {

// PyTorch's round-robin pool can hand a writer the active training stream.
// Lease a nonblocking stream outside that pool for the lifetime of its user.
class PrivateStream {
public:
  explicit PrivateStream(c10::DeviceIndex device);
  ~PrivateStream();
  PrivateStream(const PrivateStream &) = delete;
  PrivateStream &operator=(const PrivateStream &) = delete;

  c10::cuda::CUDAStream get() const { return stream_; }

private:
  c10::cuda::CUDAStream stream_;
};

} // namespace dyn_emb
