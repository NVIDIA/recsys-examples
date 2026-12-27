# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0

"""Schedule row exchange, fresh cache rows and early embedding gathers."""

import os
from typing import Callable, NamedTuple, Optional

import torch
from dynamicemb.initializer import MultiTableInitializer
from dynamicemb.lookup.initialization import InitializationPlan, create_initialized_rows
from dynamicemb.optimizer import BaseDynamicEmbeddingOptimizer
from dynamicemb.state.exchange import ExchangePlan, RowExchange
from dynamicemb.state.mixed_dim_buffers import MixedDimBuffers


class GatherPlan(NamedTuple):
    """Read only ready slots. Omit reverse_indices for a unique-row destination."""

    cache_slots: torch.Tensor
    table_ids: torch.Tensor
    reverse_indices: Optional[torch.Tensor]
    output: torch.Tensor


class PrefetchStreams:
    """Allocate streams lazily, keeping the same stream identities across batches."""

    def __init__(self):
        self.use_pdl = os.getenv("DYNAMICEMB_SEQUENCE_PDL") == "1"
        self.pdl_wait = os.getenv("DYNAMICEMB_PDL_COMBINED_WAIT", "host")
        self._separate_refill = os.getenv("DYNAMICEMB_PREFETCH_REFILL_STREAM") == "1"
        self._refill = None
        self._auxiliary = None

    def refill(self, device: torch.device) -> Optional[torch.cuda.Stream]:
        if not self._separate_refill or torch.cuda.is_current_stream_capturing():
            return None
        if self._refill is None:
            self._refill = torch.cuda.Stream(device=device)
        return self._refill

    def auxiliary(self, device: torch.device) -> torch.cuda.Stream:
        # Fresh and rejected rows share the initializer's RNG state.
        if self._auxiliary is None:
            self._auxiliary = torch.cuda.Stream(device=device)
            self.num_sms = torch.cuda.get_device_properties(device).multi_processor_count
        return self._auxiliary


class PrefetchExecutor:
    """Submit under the table gate after taking a snapshot of dirty victims."""

    def __init__(
        self,
        cache_buffers: MixedDimBuffers,
        storage_buffers: MixedDimBuffers,
        initializer: MultiTableInitializer,
        optimizer: BaseDynamicEmbeddingOptimizer,
        *,
        streams: Optional[PrefetchStreams] = None,
        read_ahead: bool = False,
        refill_stream: Optional[torch.cuda.Stream] = None,
    ):
        self.cache = cache_buffers
        self.streams = streams if streams is not None else PrefetchStreams()
        self.initializer = initializer
        self.optimizer = optimizer
        self.refill_stream = refill_stream
        self.row_exchange = RowExchange(storage_buffers, cache_buffers, read_ahead=read_ahead)

    @classmethod
    def for_inclusive(
        cls,
        cache,
        storage,
        initializer: MultiTableInitializer,
        optimizer: BaseDynamicEmbeddingOptimizer,
        *,
        table_gate,
        streams: PrefetchStreams,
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
            backing.kind == "host"
            and forward_stream is not None
            and getattr(table_gate, "ordered_refill", False) is True
        ):
            refill_stream = streams.refill(backing.device)
        return cls(
            cache._state.buffers,
            backing,
            initializer,
            optimizer,
            streams=streams,
            # Four queued batches give the host reader a depth-five schedule.
            read_ahead=refill_stream is not None and pending_prefetches >= 4,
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
                self._submit_exchange(exchange)
        elif exchange is not None and gather is not None and self.streams.use_pdl:
            self._submit_pdl(exchange, initialization, gather, initialize_rejected)
        else:
            self._submit_streams(exchange, initialization, gather, initialize_rejected)

    def _submit_exchange(
        self,
        plan: ExchangePlan,
        *,
        defer_writeback: bool = False,
        pdl_gather: Optional[GatherPlan] = None,
        prepare_gather: Optional[Callable[[], None]] = None,
    ) -> Optional[Callable[[], None]]:
        stream = self.refill_stream
        # PDL pairs the GPU exchange and gather on the producer. Explicit
        # prefetch leaves all gathering to forward.
        if pdl_gather is not None:
            assert stream is None
            with torch.cuda.nvtx.range("op:exchange_rows"):
                return self.row_exchange.submit(
                    plan, gather=pdl_gather, pdl=True, prepare_gather=prepare_gather
                )

        plan, reader = self.row_exchange.prepare(plan)
        with torch.cuda.nvtx.range("op:exchange_rows"):
            if stream is None:
                return self.row_exchange.submit(
                    plan, host_reader=reader, defer_writeback=defer_writeback
                )
            # Include compaction in the dependency. The gate publishes refill
            # completion to forward without making the producer wait for it.
            stream.wait_stream(torch.cuda.current_stream(self.cache.device))
            with torch.cuda.stream(stream):
                plan.record_stream(stream)
                return self.row_exchange.submit(
                    plan, host_reader=reader, defer_writeback=defer_writeback
                )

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
        auxiliary = self.streams.auxiliary(self.cache.device)
        auxiliary.wait_stream(producer)  # Include the victim snapshot, exclude exchange.
        finish_writeback = None
        try:
            if exchange is not None:
                finish_writeback = self._submit_exchange(exchange, defer_writeback=True)
            with torch.cuda.stream(auxiliary):
                if initialization is not None:
                    self.initialize_cache_rows(initialization)
                if initialize_rejected is not None:
                    initialize_rejected()
                if gather is not None:
                    sms = self.streams.num_sms
                    max_blocks = 4 * sms if finish_writeback is not None else max(1, sms // 2)
                    if initialization is not None:
                        # Measured with fresh rows on the H100, using the same cap as PDL.
                        max_blocks = 264
                    self.cache.gather_emb_by_entry(
                        gather.cache_slots,
                        gather.table_ids,
                        gather.reverse_indices,
                        gather.output,
                        max_blocks=max_blocks,
                    )
        finally:
            try:
                if finish_writeback is not None:
                    finish_writeback()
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
            self._submit_exchange(exchange, pdl_gather=gather)
            return

        producer = torch.cuda.current_stream(self.cache.device)
        auxiliary = self.streams.auxiliary(self.cache.device)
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
            if self.streams.pdl_wait != "host" or torch.cuda.is_current_stream_capturing():
                producer.wait_event(init_done)
            else:
                init_done.synchronize()

        try:
            if self.streams.pdl_wait == "before":
                prepare_gather()
                self._submit_exchange(exchange, pdl_gather=gather)
            else:
                self._submit_exchange(exchange, pdl_gather=gather, prepare_gather=prepare_gather)
        finally:
            producer.wait_stream(auxiliary)
