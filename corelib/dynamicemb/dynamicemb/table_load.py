# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0
"""Nonblocking load estimates for one generation of a hash table."""

import torch


class TableLoadSampler:
    """Keep the last completed estimate and at most one outstanding count.

    Recreate this sampler with the table on resize. A mutation during a copy
    requests a new count once that copy completes. The estimate is only a
    scheduling hint and must never be used to decide whether a key fits.
    """

    def __init__(self):
        self._load = 0.0
        self._pending = None
        self._dirty = True

    def invalidate(self) -> None:
        self._dirty = True

    def sample(self, bucket_sizes: torch.Tensor, capacity: int) -> float:
        if not capacity:
            return 0.0
        if self._pending is None and not self._dirty:
            return self._load
        if torch.cuda.is_current_stream_capturing():
            return self._load

        if self._pending is not None:
            ready, host_count = self._pending
            if not ready.query():
                return self._load
            self._load = host_count.item() / capacity
            self._pending = None

        if self._dirty:
            host_count = torch.empty((), dtype=torch.int64, device="cpu", pin_memory=True)
            host_count.copy_(bucket_sizes.sum(dtype=torch.int64), non_blocking=True)
            ready = torch.cuda.current_stream(bucket_sizes.device).record_event()
            self._pending = ready, host_count
            self._dirty = False
        return self._load
