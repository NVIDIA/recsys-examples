// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "types.cuh"
#include "table_operation/bucket_lookup_pipeline.cuh"

namespace dyn_emb::placement {
// VectorComparator puts each match in the low bit of its byte. Interleave
// the four words so a match in byte b of word w sets bit 8*b+w. The upper
// nibble of each byte is free for a second vector.
__device__ __forceinline__ uint32_t digest_matches(uint4 v, uint32_t target) {
  using Compare = Bucket::VectorComparator;
  return Compare::compare(v.x, target) | (Compare::compare(v.y, target) << 1) |
         (Compare::compare(v.z, target) << 2) |
         (Compare::compare(v.w, target) << 3);
}

__device__ __forceinline__ int verify_matches(Bucket b, Key key, uint32_t bits,
                                               int base, int distance = 0) {
  while (bits) {
    const int bit = __ffs(bits) - 1;
    const int slot = base + bit / 8 + (bit % 4) * 4 + ((bit & 4) ? distance : 0);
    if (bucket_sorted_lookup::pipeline::read_key(b, slot) == key)
      return slot;
    bits &= bits - 1;
  }
  return -1;
}
} // namespace dyn_emb::placement
