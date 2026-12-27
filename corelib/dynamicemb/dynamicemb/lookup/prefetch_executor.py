# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0

"""Schedule row exchange, fresh cache rows and early embedding gathers."""

from typing import Callable, NamedTuple, Optional

import torch
from dynamicemb.initializer import MultiTableInitializer
from dynamicemb.lookup.initialization import create_initialized_rows
from dynamicemb.optimizer import BaseDynamicEmbeddingOptimizer
from dynamicemb.state import mixed_dim_buffers as io
from dynamicemb.state.exchange import ExchangePlan


class InitializationPlan(NamedTuple):
    keys: torch.Tensor
    table_ids: torch.Tensor
    cache_slots: torch.Tensor


class GatherPlan(NamedTuple):
    """Read only ready slots. Omit reverse_indices for a unique-row destination."""

    cache_slots: torch.Tensor
    table_ids: torch.Tensor
    reverse_indices: Optional[torch.Tensor]
    output: torch.Tensor


class PrefetchExecutor:
    """Submit under the table gate after taking a snapshot of dirty victims."""

    def __init__(
        self,
        cache_buffers: io.MixedDimBuffers,
        storage_buffers: io.MixedDimBuffers,
        initializer: MultiTableInitializer,
        optimizer: BaseDynamicEmbeddingOptimizer,
        *,
        read_ahead: bool = False,
        refill_stream: Optional[torch.cuda.Stream] = None,
    ):
        self.cache = cache_buffers
        self.storage = storage_buffers
        self.initializer = initializer
        self.optimizer = optimizer
        self.read_ahead = read_ahead
        self.refill_stream = refill_stream

    @classmethod
    def for_inclusive(
        cls,
        cache,
        storage,
        initializer: MultiTableInitializer,
        optimizer: BaseDynamicEmbeddingOptimizer,
        *,
        table_gate,
        forward_stream: Optional[torch.cuda.Stream],
        pending_prefetches: int,
    ) -> "PrefetchExecutor":
        """Select the streams before taking the gate or changing table capacity."""
        if getattr(table_gate, "exclusive_unique", False) is not True:
            raise ValueError(
                "Inclusive prefetch requires exclusive access to the unique batch"
            )
        backing = storage._state.buffers
        refill_stream = None
        if (
            forward_stream is not None
            and getattr(table_gate, "ordered_refill", False) is True
        ):
            refill_stream = backing.refill_stream()
        return cls(
            cache._state.buffers,
            backing,
            initializer,
            optimizer,
            # Four queued batches give the host reader a depth-five schedule.
            read_ahead=forward_stream is not None and pending_prefetches >= 4,
            refill_stream=refill_stream,
        )

    def submit(
        self,
        *,
        exchange: Optional[ExchangePlan] = None,
        initialization: Optional[InitializationPlan] = None,
        gather: Optional[GatherPlan] = None,
        initialize_rejected: Optional[Callable[[], None]] = None,
    ) -> None:
        if initialization is None and gather is None and initialize_rejected is None:
            if exchange is not None:
                self._exchange(exchange)
        elif exchange is not None and gather is not None and self.cache._sequence_pdl:
            self._submit_pdl(exchange, initialization, gather, initialize_rejected)
        else:
            self._submit_streams(exchange, initialization, gather, initialize_rejected)

    def _exchange(
        self, plan: ExchangePlan, *, pdl_gather: Optional[GatherPlan] = None, **options
    ) -> None:
        refill, writeback = plan.refill, plan.writeback
        rows, slots, tids = refill.storage_rows, refill.cache_slots, refill.table_ids
        if pdl_gather is not None:
            # The native launcher submits exchange and gather on the same stream.
            options.update(sequence=pdl_gather, pdl_sequence=True)
        else:
            reader = self.storage._reader_for(self.cache, refill.num_reads, self.read_ahead)
            if reader is not None:
                if refill.num_reads != rows.numel():
                    positions = torch.nonzero_static(
                        (rows >= 0) & (slots >= 0), size=refill.num_reads
                    ).flatten()
                    rows, slots, tids = (
                        t.index_select(0, positions) for t in (rows, slots, tids)
                    )
                options["host_reader"] = reader
        if self.storage._background_writeback:
            options["background_writeback"] = True
        tensors = (
            rows, tids, slots, writeback.storage_rows, writeback.table_ids, writeback.values
        )
        with torch.cuda.nvtx.range("op:exchange_rows"):
            stream = self.refill_stream
            if stream is None:
                io.exchange_rows(self.storage, self.cache, *tensors, **options)
            else:
                stream.wait_stream(torch.cuda.current_stream(self.cache.device))
                with torch.cuda.stream(stream):
                    for tensor in tensors:
                        tensor.record_stream(stream)
                    io.exchange_rows(self.storage, self.cache, *tensors, **options)

    def initialize_cache_rows(self, plan: InitializationPlan) -> None:
        with torch.cuda.nvtx.range("op:initialize_cache_rows"):
            rows = create_initialized_rows(
                self.cache, self.initializer, self.optimizer, plan.keys, plan.table_ids
            )
            self.cache.store_from_padded(plan.cache_slots, plan.table_ids, rows.values)

    def _submit_streams(
        self,
        exchange: Optional[ExchangePlan],
        initialization: Optional[InitializationPlan],
        gather: Optional[GatherPlan],
        initialize_rejected: Optional[Callable[[], None]],
    ) -> None:
        """Overlap exchange with initialization followed by gather on the auxiliary stream."""
        producer = torch.cuda.current_stream(self.cache.device)
        auxiliary = self.cache._sequence_reader()
        auxiliary.wait_stream(producer)  # Include the victim snapshot, exclude exchange.
        writebacks = []
        try:
            if exchange is not None:
                self._exchange(exchange, writebacks=writebacks)
            with torch.cuda.stream(auxiliary):
                if initialization is not None:
                    self.initialize_cache_rows(initialization)
                if initialize_rejected is not None:
                    initialize_rejected()
                if gather is not None:
                    sms = self.cache._sequence_sms
                    max_blocks = 4 * sms if writebacks else max(1, sms // 2)
                    if initialization is not None:
                        # Measured with fresh rows on the H100, using the same cap as PDL.
                        max_blocks = 264
                    io._load_emb(
                        self.cache._row_io_view(),
                        gather.cache_slots,
                        gather.table_ids,
                        gather.output,
                        gather.reverse_indices,
                        None,
                        max_blocks,
                    )
        finally:
            try:
                for finish in writebacks:
                    finish()
            finally:
                producer.wait_stream(auxiliary)

    def _submit_pdl(
        self,
        exchange: ExchangePlan,
        initialization: Optional[InitializationPlan],
        gather: GatherPlan,
        initialize_rejected: Optional[Callable[[], None]],
    ) -> None:
        """Only fresh slots must be visible to the PDL gather before it starts."""
        if initialization is None and initialize_rejected is None:
            self._exchange(exchange, pdl_gather=gather)
            return

        producer = torch.cuda.current_stream(self.cache.device)
        auxiliary = self.cache._sequence_reader()
        auxiliary.wait_stream(producer)

        def prepare_gather():
            with torch.cuda.stream(auxiliary):
                if initialization is not None:
                    self.initialize_cache_rows(initialization)
                    init_done = auxiliary.record_event()
                # These unique rows have negative slots in both gathers. They
                # can finish independently, after fresh has consumed its RNG.
                if initialize_rejected is not None:
                    initialize_rejected()
            if initialization is None:
                return
            if self.cache._combined_wait != "host" or torch.cuda.is_current_stream_capturing():
                producer.wait_event(init_done)
            else:
                init_done.synchronize()

        try:
            if self.cache._combined_wait == "before":
                prepare_gather()
                self._exchange(exchange, pdl_gather=gather)
            else:
                self._exchange(exchange, pdl_gather=gather, prepare_sequence=prepare_gather)
        finally:
            producer.wait_stream(auxiliary)
