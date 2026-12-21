# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0

"""Order cache snapshots, backing transfers, initialization and sequence reads."""

from contextlib import contextmanager
from dataclasses import dataclass
from functools import partial
from typing import Callable, Optional, Tuple

import torch
from dynamicemb.state import mixed_dim_buffers as io
from dynamicemb.types import CopyMode


@dataclass(frozen=True)
class ExchangePlan:
    """Placement results. Fresh rows are negative entries in read_rows."""

    read_rows: torch.Tensor
    slots: torch.Tensor
    tids: torch.Tensor
    victims: torch.Tensor
    victim_slots: torch.Tensor
    victim_tids: torch.Tensor
    num_fresh: int
    initialize: Optional[Callable]
    inplace: bool
    sequence: Optional[Tuple[torch.Tensor, ...]]


def _exchange_on_stream(stream, exchange, storage, cache, *indices_and_values):
    stream.wait_stream(
        torch.cuda.current_stream(cache.device)
    )  # includes the victim snapshot
    with torch.cuda.stream(stream):
        for tensor in indices_and_values:
            tensor.record_stream(stream)
        exchange(storage, cache, *indices_and_values)


class ExchangeExecutor:
    """Submit under the placement gate. Buffers own reusable streams and readers."""

    def __init__(self, cache: io.MixedDimBuffers):
        self.cache = cache

    def submit(
        self, storage, plan: ExchangePlan, transfer, *, read_ahead, refill_stream
    ):
        # Both initialization and refill can overwrite a dirty victim slot.
        values = self.cache.load_to_padded(
            plan.victim_slots, plan.victim_tids, copy_mode=CopyMode.VALUE
        )
        backing = storage._state.buffers
        rows, slots, tids = plan.read_rows, plan.slots, plan.tids
        initialize_pdl = None
        if plan.initialize and plan.inplace and self.cache._combined_wait == "chain":
            initialize_pdl = partial(plan.initialize, True)

        with self.sequence_exchange(
            plan.sequence, initialize=plan.initialize, initialize_pdl=initialize_pdl
        ) as exchange:
            if plan.sequence is None or not self.cache._sequence_pdl:
                num_reads = rows.numel() - plan.num_fresh
                reader = backing._reader_for(self.cache, num_reads, read_ahead)
                if reader is not None:
                    if plan.num_fresh:
                        selected = torch.nonzero_static(
                            rows >= 0, size=num_reads
                        ).flatten()
                        rows, slots, tids = (
                            t.index_select(0, selected) for t in (rows, slots, tids)
                        )
                    exchange = partial(exchange, host_reader=reader)
            if backing._background_writeback:
                exchange = partial(exchange, background_writeback=True)
            if refill_stream is not None:
                exchange = partial(_exchange_on_stream, refill_stream, exchange)
            # Resolve victim keys under the map gate. Only row I/O can be deferred.
            transfer(
                storage,
                None,
                self.cache,
                rows,
                slots,
                tids,
                plan.victims,
                plan.victim_tids,
                values,
                exchange=exchange,
            )

    @contextmanager
    def sequence_exchange(self, sequence, *, initialize=None, initialize_pdl=None):
        """Submit the exchange, then initialize fresh slots before gathering them."""
        if sequence is not None and self.cache._sequence_pdl:
            if initialize is None:
                yield partial(io.exchange_rows, sequence=sequence, pdl_sequence=True)
                return
            if initialize_pdl is not None:
                # The three launches are adjacent on the producer stream.
                # Native code selects ordinary init if no PDL exchange launches.
                yield partial(
                    io.exchange_rows,
                    sequence=sequence,
                    pdl_sequence=True,
                    prepare_sequence=initialize,
                    initialize_after_exchange_trigger=initialize_pdl,
                )
                return
            producer = torch.cuda.current_stream(self.cache.device)
            reader = self.cache._sequence_reader()
            reader.wait_stream(producer)  # snapshot dirty slots before recycling them
            if self.cache._combined_wait == "before":
                try:
                    with torch.cuda.stream(reader):
                        initialize()
                finally:
                    producer.wait_stream(reader)
                yield partial(io.exchange_rows, sequence=sequence, pdl_sequence=True)
                return

            def prepare_sequence():
                # On the PDL path bulk is already queued. Publish fresh rows
                # before the combined gather can read any cache slot.
                with torch.cuda.stream(reader):
                    initialize()
                    ready = reader.record_event()
                if (
                    self.cache._combined_wait == "event"
                    or torch.cuda.is_current_stream_capturing()
                ):
                    producer.wait_event(ready)
                else:
                    ready.synchronize()

            try:
                yield partial(
                    io.exchange_rows,
                    sequence=sequence,
                    pdl_sequence=True,
                    prepare_sequence=prepare_sequence,
                )
            finally:
                producer.wait_stream(reader)
            return
        if sequence is None and initialize is None:
            yield io.exchange_rows
            return
        with self.gather_sequence_hits(sequence, initialize) as writebacks:
            yield partial(io.exchange_rows, writebacks=writebacks)

    @contextmanager
    def gather_sequence_hits(self, sequence, initialize=None):
        """Fork after the victim snapshot and rejoin before releasing the cache slots."""
        if sequence is None and initialize is None:
            yield
            return
        producer = torch.cuda.current_stream(self.cache.device)
        reader = self.cache._sequence_reader()
        reader.wait_stream(producer)
        writebacks = []
        try:
            yield writebacks
            with torch.cuda.stream(reader):
                if initialize is not None:
                    initialize()
                if sequence is not None:
                    slots, tids, reverse, output = sequence
                    sms = self.cache._sequence_sms
                    max_blocks = 4 * sms if writebacks else max(1, sms // 2)
                    if initialize is not None:
                        # Measured with fresh rows on the H100, using the same cap as PDL.
                        max_blocks = 264
                    io._load_emb(
                        self.cache._row_io_view(),
                        slots,
                        tids,
                        output,
                        reverse,
                        None,
                        max_blocks,
                    )
        finally:
            try:
                for finish in writebacks:
                    finish()
            finally:
                # Both streams must finish with these slots before the table gate opens.
                producer.wait_stream(reader)
