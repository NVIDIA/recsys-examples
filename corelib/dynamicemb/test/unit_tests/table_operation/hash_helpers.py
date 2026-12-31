# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import numpy as np
import torch
from dynamicemb.key_ownership import INT64_MAX, murmur3_fmix64


def oracle_hash(keys: np.ndarray) -> np.ndarray:
    """``murmur3(key) & INT64_MAX`` -- what LinearBucket::hash computes."""
    return (murmur3_fmix64(keys) & np.uint64(INT64_MAX)).astype(np.int64)


def keys_in_last_segment(width, num_keys):
    """Generate distinct keys probing the final 16 slots of one bucket."""
    candidates = np.arange(2 * num_keys * width // 16, dtype=np.int64)
    home_slots = oracle_hash(candidates) % width
    keys = candidates[home_slots >= width - 16][:num_keys]
    assert keys.size == num_keys
    assert np.all(oracle_hash(keys) % width >= width - 16)
    return torch.as_tensor(keys, device="cuda")
