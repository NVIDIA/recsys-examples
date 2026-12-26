# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0

"""Row transfers between cache and backing storage."""

from typing import NamedTuple

import torch


class CacheRefill(NamedTuple):
    """Negative rows or slots are skipped. num_reads counts valid pairs."""

    storage_rows: torch.Tensor
    cache_slots: torch.Tensor
    table_ids: torch.Tensor
    num_reads: int


class CacheWriteback(NamedTuple):
    """Victim snapshots. A negative row means storage no longer owns the key."""

    storage_rows: torch.Tensor
    table_ids: torch.Tensor
    values: torch.Tensor


class ExchangePlan(NamedTuple):
    refill: CacheRefill
    writeback: CacheWriteback
