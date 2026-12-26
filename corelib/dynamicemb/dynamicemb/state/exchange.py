# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0

"""Order cache snapshots, backing transfers, initialization and sequence reads."""

from contextlib import contextmanager
from dataclasses import dataclass
from functools import partial
from typing import Callable, Optional, Tuple

import torch
from dynamicemb.state import mixed_dim_buffers as io


@dataclass(frozen=True)
class ExchangePlan:
    """Resolved row I/O. Only pairs with a valid source and destination transfer."""

    read_rows: torch.Tensor
    slots: torch.Tensor
    tids: torch.Tensor
    num_backing_reads: int
    write_rows: torch.Tensor
    write_tids: torch.Tensor
    write_values: torch.Tensor
    initialize: Optional[Callable]
    init_in_place: bool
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
        self, backing: io.MixedDimBuffers, plan: ExchangePlan, *, read_ahead, refill_stream
    ):
        rows, slots, tids = plan.read_rows, plan.slots, plan.tids
        initialize_pdl = None
        if (
            plan.initialize
            and plan.init_in_place
            and self.cache._combined_wait == "chain"
        ):
            initialize_pdl = partial(plan.initialize, True)

        with self.sequence_exchange(
            plan.sequence, initialize=plan.initialize, initialize_pdl=initialize_pdl
        ) as exchange:
            if plan.sequence is None or not self.cache._sequence_pdl:
                num_backing_reads = plan.num_backing_reads
                host_reader = backing._reader_for(
                    self.cache, num_backing_reads, read_ahead
                )
                if host_reader is not None:
                    if num_backing_reads != rows.numel():
                        read_positions = torch.nonzero_static(
                            (rows >= 0) & (slots >= 0), size=num_backing_reads
                        ).flatten()
                        rows, slots, tids = (
                            t.index_select(0, read_positions)
                            for t in (rows, slots, tids)
                        )
                    exchange = partial(exchange, host_reader=host_reader)
            if backing._background_writeback:
                exchange = partial(exchange, background_writeback=True)
            if refill_stream is not None:
                exchange = partial(_exchange_on_stream, refill_stream, exchange)
            with torch.cuda.nvtx.range("op:exchange_rows"):
                exchange(
                    backing, self.cache, rows, tids, slots,
                    plan.write_rows, plan.write_tids, plan.write_values,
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
            producer_stream = torch.cuda.current_stream(self.cache.device)
            sequence_stream = self.cache._sequence_reader()
            # Snapshot dirty slots before recycling them.
            sequence_stream.wait_stream(producer_stream)
            if self.cache._combined_wait == "before":
                try:
                    with torch.cuda.stream(sequence_stream):
                        initialize()
                finally:
                    producer_stream.wait_stream(sequence_stream)
                yield partial(io.exchange_rows, sequence=sequence, pdl_sequence=True)
                return

            def prepare_sequence():
                # On the PDL path bulk is already queued. Publish fresh rows
                # before the combined gather can read any cache slot.
                with torch.cuda.stream(sequence_stream):
                    initialize()
                    init_done = sequence_stream.record_event()
                if (
                    self.cache._combined_wait == "event"
                    or torch.cuda.is_current_stream_capturing()
                ):
                    producer_stream.wait_event(init_done)
                else:
                    init_done.synchronize()

            try:
                yield partial(
                    io.exchange_rows,
                    sequence=sequence,
                    pdl_sequence=True,
                    prepare_sequence=prepare_sequence,
                )
            finally:
                producer_stream.wait_stream(sequence_stream)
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
        producer_stream = torch.cuda.current_stream(self.cache.device)
        sequence_stream = self.cache._sequence_reader()
        sequence_stream.wait_stream(producer_stream)
        writebacks = []
        try:
            yield writebacks
            with torch.cuda.stream(sequence_stream):
                if initialize is not None:
                    initialize()
                if sequence is not None:
                    slots, tids, reverse_indices, output = sequence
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
                        reverse_indices,
                        None,
                        max_blocks,
                    )
        finally:
            try:
                for finish in writebacks:
                    finish()
            finally:
                # Both streams must finish with these slots before the table gate opens.
                producer_stream.wait_stream(sequence_stream)
