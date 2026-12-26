# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0
"""Nonblocking load factor tracking for one generation of a hash table."""

import torch


class AsyncLoadFactorTracker:
    """Cache the last completed load factor with at most one count in flight.

    Recreate this tracker with the table on resize. A mutation during a copy
    requests a new count once that copy completes. Use the potentially stale value
    only for scheduling. Never use it to decide whether a key fits.
    """

    def __init__(self):
        self._load_factor = 0.0
        self._pending_copy = None
        self._dirty = True

    def invalidate(self) -> None:
        self._dirty = True

    def get(self, bucket_sizes: torch.Tensor, capacity: int) -> float:
        """Return the cached load factor and start any pending refresh without waiting."""
        if not capacity:
            return 0.0
        if self._pending_copy is None and not self._dirty:
            return self._load_factor
        if torch.cuda.is_current_stream_capturing():
            return self._load_factor

        if self._pending_copy is not None:
            count_ready, host_count = self._pending_copy
            if not count_ready.query():
                return self._load_factor
            self._load_factor = host_count.item() / capacity
            self._pending_copy = None

        if self._dirty:
            host_count = torch.empty(
                (), dtype=torch.int64, device="cpu", pin_memory=True
            )
            host_count.copy_(bucket_sizes.sum(dtype=torch.int64), non_blocking=True)
            count_ready = torch.cuda.current_stream(bucket_sizes.device).record_event()
            self._pending_copy = count_ready, host_count
            self._dirty = False
        return self._load_factor
