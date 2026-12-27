# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0

"""Row transfers between cache and backing storage."""

from functools import partial
from typing import Callable, NamedTuple, Optional, Tuple

import torch
from dynamicemb.state.mixed_dim_buffers import MixedDimBuffers
from dynamicemb_extensions import HostRowReader, exchange_flat_table_rows as _exchange_rows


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
    """Choose the transfer backend and exchange rows on the current stream."""

    def __init__(
        self,
        storage: MixedDimBuffers,
        cache: MixedDimBuffers,
        *,
        read_ahead: bool = False,
    ):
        self.storage = storage
        self.cache = cache
        self.read_ahead = read_ahead

    def _select_host_reader(self, num_reads: int) -> Optional[HostRowReader]:
        storage, cache = self.storage, self.cache
        reader = storage.host_reader
        if reader is None or reader.mode == "gpu" or not cache.on_device:
            return None
        if reader.mode == "auto" and not (
            self.read_ahead
            and storage.host_writeback.background
            and storage.host_writeback.tables
            and storage.dtype == torch.float32
            and storage.max_emb_dim == storage.max_value_dim == 128
        ):
            return None
        row_bytes = storage.max_value_dim * storage.dtype.itemsize
        if (
            num_reads * row_bytes < (8 << 20)
            or row_bytes % 16
            or not storage.uniform_dims
            or not storage.same_layout_as(cache)
            or torch.cuda.is_current_stream_capturing()
        ):
            return None
        return reader.get_or_create(cache)

    def prepare(
        self, plan: ExchangePlan
    ) -> Tuple[ExchangePlan, Optional[HostRowReader]]:
        """Compact valid CPU read pairs on the producer before the refill stream waits."""
        rows, slots, tids, num_reads = plan.refill
        reader = self._select_host_reader(num_reads)
        if reader is not None and num_reads != rows.numel():
            positions = torch.nonzero_static(
                (rows >= 0) & (slots >= 0), size=num_reads
            ).flatten()
            rows, slots, tids = (t.index_select(0, positions) for t in (rows, slots, tids))
            plan = ExchangePlan(CacheRefill(rows, slots, tids, num_reads), plan.writeback)
        return plan, reader

    def submit(
        self,
        plan: ExchangePlan,
        *,
        host_reader: Optional[HostRowReader] = None,
        defer_writeback: bool = False,
        gather: Optional[_GatherArgs] = None,
        pdl: bool = False,
        prepare_gather: Optional[Callable[[], None]] = None,
        region_bytes: Optional[int] = None,
    ) -> Optional[Callable[[], None]]:
        """Submit disjoint reads and victim writes under the table gate.

        Negative rows skip a transfer. Gather slots must be ready before the
        gather launch and disjoint from refill destinations. With deferred
        writeback, run the returned callback in a finally block before leaving
        the gate, even if another prefetch task fails.
        """
        storage, cache = self.storage, self.cache
        read_rows, cache_rows, read_tids, _ = plan.refill
        write_rows, write_tids, write_values = plan.writeback
        writer = storage.host_writeback
        background = writer is not None and writer.background
        # Join the last victim write before either reader can touch the backing rows.
        storage_view = storage.borrow_row_view()
        if host_reader is not None:
            host_reader.submit(read_rows, read_tids, cache_rows)
            # The CPU reader owns the refill. The native exchange only writes victims.
            read_rows = read_tids = cache_rows = read_rows[:0]
        try:
            finish = _exchange_rows(
                storage_view,
                cache.borrow_row_view(),
                storage.row_indices_on_device(read_rows),
                read_tids,
                cache.row_indices_on_device(cache_rows),
                storage.row_indices_on_device(write_rows),
                write_tids,
                write_values,
                *(gather or ()),
                host_tables=writer.tables if writer is not None and cache.on_device else (),
                defer_host_writeback=background or defer_writeback,
                pdl_sequence=pdl,
                **({"prepare_sequence": prepare_gather} if prepare_gather is not None else {}),
                **({"region_bytes": region_bytes} if region_bytes is not None else {}),
            )
        finally:
            if host_reader is not None:
                host_reader.join()
        if finish is None:
            return None
        if background:
            finish = partial(writer.submit, finish)
        if defer_writeback:
            return finish
        finish()
        return None
