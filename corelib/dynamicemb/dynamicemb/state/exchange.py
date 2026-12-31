# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0

"""Row transfers between cache and backing storage."""

from typing import Callable, NamedTuple, Optional, Tuple

import torch
from dynamicemb.state.mixed_dim_buffers import MixedDimBuffers
from dynamicemb_extensions import exchange_flat_table_rows as _exchange_rows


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

    def record_stream(self, stream: torch.cuda.Stream) -> None:
        rows, slots, tids, _ = self.refill
        for tensor in (rows, slots, tids, *self.writeback):
            tensor.record_stream(stream)


# The native launcher consumes the four gather tensors positionally.
_GatherArgs = Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor], torch.Tensor]


class RowExchange:
    """Exchange rows on the current stream."""

    def __init__(
        self,
        storage: MixedDimBuffers,
        cache: MixedDimBuffers,
    ):
        self.storage = storage
        self.cache = cache

    def submit(
        self,
        plan: ExchangePlan,
        *,
        gather: Optional[_GatherArgs] = None,
        pdl: bool = False,
        prepare_gather: Optional[Callable[[], None]] = None,
        region_bytes: Optional[int] = None,
    ) -> None:
        storage, cache = self.storage, self.cache
        read_rows, cache_rows, read_tids, _ = plan.refill
        write_rows, write_tids, write_values = plan.writeback
        _exchange_rows(
            storage.flat_tables_view(),
            cache.flat_tables_view(),
            storage.row_indices_on_device(read_rows),
            read_tids,
            cache.row_indices_on_device(cache_rows),
            storage.row_indices_on_device(write_rows),
            write_tids,
            write_values,
            *(gather or ()),
            pdl_sequence=pdl,
            **({"prepare_sequence": prepare_gather} if prepare_gather is not None else {}),
            **({"region_bytes": region_bytes} if region_bytes is not None else {}),
        )
