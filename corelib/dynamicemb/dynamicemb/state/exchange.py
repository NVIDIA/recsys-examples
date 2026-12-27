# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0

"""Row transfers between cache and backing storage."""

from functools import partial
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


# The native PDL launcher consumes the four gather tensors positionally.
_GatherArgs = Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor], torch.Tensor]


class RowExchange:
    """Submit transfers under the table gate, after snapshotting cache victims."""

    def __init__(
        self,
        storage: MixedDimBuffers,
        cache: MixedDimBuffers,
        *,
        read_ahead: bool = False,
        refill_stream: Optional[torch.cuda.Stream] = None,
    ):
        self.storage = storage
        self.cache = cache
        self.read_ahead = read_ahead
        self.refill_stream = refill_stream

    def submit(
        self,
        plan: ExchangePlan,
        *,
        defer_writeback: bool = False,
        pdl_gather: Optional[_GatherArgs] = None,
        prepare_gather: Optional[Callable[[], None]] = None,
    ) -> Optional[Callable[[], None]]:
        """Return optional CPU work to run after launching the other prefetch tasks.

        When deferring, call the result in a finally block before leaving the table gate.
        """
        refill, writeback = plan
        rows, slots, tids, num_reads = refill
        reader = None
        if pdl_gather is None and self.storage.host_reader is not None:
            reader = self.storage.host_reader.select(
                self.storage, self.cache, num_reads, self.read_ahead
            )
            if reader is not None and num_reads != rows.numel():
                # Only the CPU reader needs dense pairs. Placement already counted them.
                positions = torch.nonzero_static(
                    (rows >= 0) & (slots >= 0), size=num_reads
                ).flatten()
                rows, slots, tids = (t.index_select(0, positions) for t in (rows, slots, tids))

        tensors = (rows, tids, slots, *writeback)
        with torch.cuda.nvtx.range("op:exchange_rows"):
            stream = self.refill_stream
            if stream is None:
                return exchange_rows(
                    self.storage, self.cache, *tensors,
                    host_reader=reader,
                    background_writeback=True,
                    defer_writeback=defer_writeback,
                    sequence=pdl_gather,
                    pdl_sequence=pdl_gather is not None,
                    prepare_sequence=prepare_gather,
                )
            # Explicit prefetch never gathers early. The gate publishes the
            # refill event to forward, so the producer need not wait here.
            assert pdl_gather is None
            stream.wait_stream(torch.cuda.current_stream(self.cache.device))
            with torch.cuda.stream(stream):
                for tensor in tensors:
                    tensor.record_stream(stream)
                return exchange_rows(
                    self.storage, self.cache, *tensors,
                    host_reader=reader,
                    background_writeback=True,
                    defer_writeback=defer_writeback,
                )


def exchange_rows(
    storage: MixedDimBuffers,
    cache: MixedDimBuffers,
    read_rows: torch.Tensor,
    read_tids: torch.Tensor,
    cache_rows: torch.Tensor,
    write_rows: torch.Tensor,
    write_tids: torch.Tensor,
    write_values: torch.Tensor,
    sequence: Optional[_GatherArgs] = None,
    *,
    host_reader=None,
    background_writeback: bool = False,
    region_bytes: Optional[int] = None,
    pdl_sequence: bool = False,
    prepare_sequence: Optional[Callable[[], None]] = None,
    defer_writeback: bool = False,
) -> Optional[Callable[[], None]]:
    """Copy ``storage`` rows ``read_rows`` into ``cache`` rows
    ``cache_rows``, and write the padded rows ``write_values`` to ``storage`` rows
    ``write_rows``. A negative row skips its entry. Both directions of the link
    to a host-resident storage run at once. Within a table, write destinations
    must be unique and disjoint from the rows being read. Omit ``region_bytes``
    to use the native 4 KiB sort region.

    A host reader gathers uniform backing rows into pinned chunks for H2D.
    The current stream joins its scatter before exposing the cache values.

    With ``defer_writeback`` the caller must invoke the returned callback (if any)
    before releasing the table gate, even when submitting other work fails.

    Placement can request background writeback of its private victim snapshot.
    The next backing value access joins that job before using the rows.

    Pass ``(slots, table_ids, reverse_indices, out)`` to gather ready cache rows.
    Omit the reverse map for one output per unique key. Negative slots skip a row.
    With ``pdl_sequence=True`` the gather can overlap the exchange on SM90+.
    Every nonnegative sequence slot must then be disjoint from the cache fill
    destinations. Its value must be ready before the gather starts. The optional
    prepare_sequence callback establishes this dependency just before its launch.
    """
    writer = storage.host_writeback
    background = background_writeback and writer is not None and writer.background
    storage_view = storage.borrow_row_view()  # Join any older victim writes before reading.
    if host_reader is not None:
        host_reader.submit(read_rows, read_tids, cache_rows)
        # The host reader owns the fill. The native exchange only has victims to write.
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
            *(sequence or ()),
            host_tables=writer.tables if writer is not None and cache.on_device else (),
            defer_host_writeback=background or defer_writeback,
            pdl_sequence=pdl_sequence,
            **({"prepare_sequence": prepare_sequence} if prepare_sequence is not None else {}),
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
