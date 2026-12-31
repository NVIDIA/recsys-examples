// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#ifdef __x86_64__
#include <cstdint>
#include <immintrin.h>

namespace dyn_emb {
// The destination and row width are cache-line aligned. Fence once per worker.
__attribute__((target("avx512f"))) inline void
stream_host_row(char *dst, const char *src, int64_t bytes) {
  for (int64_t j = 0; j < bytes; j += 64)
    _mm512_stream_si512(reinterpret_cast<__m512i *>(dst + j),
                        _mm512_loadu_si512(src + j));
}
} // namespace dyn_emb
#endif
