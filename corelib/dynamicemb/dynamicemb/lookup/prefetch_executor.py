# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0

"""Schedule row exchange, fresh cache rows and early embedding gathers."""

import os
from dataclasses import dataclass
from enum import Enum, auto
from functools import cached_property
from typing import TYPE_CHECKING, Callable, NamedTuple, Optional

import torch
from dynamicemb.initializer import MultiTableInitializer
from dynamicemb.lookup.initialization import InitializationPlan, create_initialized_rows
from dynamicemb.optimizer import BaseDynamicEmbeddingOptimizer
from dynamicemb.state.exchange import ExchangePlan, RowExchange

if TYPE_CHECKING:
    from dynamicemb.state.table_runtime import TableRuntime


class GatherPlan(NamedTuple):
    """Read only ready slots. Omit reverse_indices for a unique-row destination."""

    cache_slots: torch.Tensor
    table_ids: torch.Tensor
    reverse_indices: Optional[torch.Tensor]
    output: torch.Tensor


class GatherMode(Enum):
    AUXILIARY_STREAM = auto()
    PDL_HOST_WAIT = auto()
    PDL_EVENT_WAIT = auto()
    PDL_WAIT_BEFORE_EXCHANGE = auto()


@dataclass(frozen=True)
class PrefetchConfig:
    """Scheduling preferences captured once when the table is constructed."""

    gather_mode: GatherMode = GatherMode.AUXILIARY_STREAM
    use_refill_stream: bool = False
    # Measured on H100. Depth includes the batch being submitted.
    min_host_read_depth: int = 5
    fresh_gather_max_blocks: int = 264

    def has_read_ahead_depth(self, num_queued_batches: int) -> bool:
        """Depth threshold for automatic host reads on a separate refill stream."""
        return num_queued_batches + 1 >= self.min_host_read_depth

    def auxiliary_gather_blocks(
        self, num_sms: int, *, has_fresh_rows: bool, has_deferred_writeback: bool
    ) -> int:
        """Limit gather's grid while it shares the device with exchange."""
        if has_fresh_rows:
            return self.fresh_gather_max_blocks
        return 4 * num_sms if has_deferred_writeback else max(1, num_sms // 2)

    @classmethod
    def from_env(cls) -> "PrefetchConfig":
        mode = GatherMode.AUXILIARY_STREAM
        if os.getenv("DYNAMICEMB_SEQUENCE_PDL") == "1":
            wait = os.getenv("DYNAMICEMB_PDL_COMBINED_WAIT", "host")
            modes = {
                "host": GatherMode.PDL_HOST_WAIT,
                "event": GatherMode.PDL_EVENT_WAIT,
                "before": GatherMode.PDL_WAIT_BEFORE_EXCHANGE,
            }
            if wait not in modes:
                raise ValueError(
                    "DYNAMICEMB_PDL_COMBINED_WAIT must be host, event or before, "
                    f"got {wait!r}"
                )
            mode = modes[wait]
        return cls(
            gather_mode=mode,
            use_refill_stream=os.getenv("DYNAMICEMB_PREFETCH_REFILL_STREAM") == "1",
        )


class PrefetchStreams:
    """Lazy CUDA resources shared by all batches on one table device."""

    def __init__(self, device: torch.device):
        self.device = device

    @cached_property
    def refill_stream(self) -> torch.cuda.Stream:
        return torch.cuda.Stream(device=self.device)

    @cached_property
    def auxiliary_stream(self) -> torch.cuda.Stream:
        # Fresh and rejected rows share the initializer's RNG state.
        return torch.cuda.Stream(device=self.device)

    @cached_property
    def num_sms(self) -> int:
        return torch.cuda.get_device_properties(self.device).multi_processor_count


class PrefetchExecutor:
    """Submit under the table gate after taking a snapshot of dirty victims."""

    def __init__(
        self,
        row_exchange: RowExchange,
        initializer: MultiTableInitializer,
        optimizer: BaseDynamicEmbeddingOptimizer,
        *,
        config: PrefetchConfig,
        streams: PrefetchStreams,
        refill_stream: Optional[torch.cuda.Stream] = None,
    ):
        self.row_exchange = row_exchange
        self.cache = row_exchange.cache
        self.config = config
        self.streams = streams
        self.initializer = initializer
        self.optimizer = optimizer
        self.refill_stream = refill_stream

    @classmethod
    def for_inclusive(
        cls,
        cache,
        storage,
        initializer: MultiTableInitializer,
        optimizer: BaseDynamicEmbeddingOptimizer,
        *,
        runtime: "TableRuntime",
        forward_stream: Optional[torch.cuda.Stream],
    ) -> "PrefetchExecutor":
        """Select the streams before taking the gate or changing table capacity."""
        config, streams = runtime.prefetch_config, runtime.prefetch_streams
        assert config is not None and streams is not None
        backing = storage._state.buffers
        refill_stream = None
        if (
            config.use_refill_stream
            and backing.kind == "host"
            and forward_stream is not None
            and not torch.cuda.is_current_stream_capturing()
        ):
            refill_stream = streams.refill_stream
        read_ahead = refill_stream is not None and config.has_read_ahead_depth(
            runtime.num_queued_batches
        )
        return cls(
            RowExchange(backing, cache._state.buffers, read_ahead=read_ahead),
            initializer,
            optimizer,
            config=config,
            streams=streams,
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
        use_pdl = (
            exchange is not None
            and gather is not None
            and self.config.gather_mode is not GatherMode.AUXILIARY_STREAM
        )
        # Exchange alone or a PDL gather of existing rows needs no auxiliary stream.
        needs_initialization = initialization is not None or initialize_rejected is not None
        if not needs_initialization and (gather is None or use_pdl):
            if exchange is not None:
                self._submit_exchange(exchange, pdl_gather=gather)
            return

        producer = torch.cuda.current_stream(self.cache.device)
        auxiliary = self.streams.auxiliary_stream
        auxiliary.wait_stream(producer)  # Include the victim snapshot, exclude exchange.
        try:
            if use_pdl:
                self._submit_pdl(exchange, initialization, gather, initialize_rejected)
            else:
                self._submit_streams(exchange, initialization, gather, initialize_rejected)
        finally:
            producer.wait_stream(auxiliary)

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

    def _initialize_rows(
        self,
        initialization: Optional[InitializationPlan],
        initialize_rejected: Optional[Callable[[], None]],
        *,
        signal_fresh: bool,
    ) -> Optional[torch.cuda.Event]:
        """Run on the auxiliary stream, preserving the initializer's RNG order."""
        fresh_ready = None
        if initialization is not None:
            self.initialize_cache_rows(initialization)
            if signal_fresh:
                fresh_ready = self.streams.auxiliary_stream.record_event()
        # Rejected rows have negative slots. The gather never reads them.
        if initialize_rejected is not None:
            initialize_rejected()
        return fresh_ready

    def _submit_streams(
        self,
        exchange: Optional[ExchangePlan],
        initialization: Optional[InitializationPlan],
        gather: Optional[GatherPlan],
        initialize_rejected: Optional[Callable[[], None]],
    ) -> None:
        """Gather on the same stream as initialization, concurrently with exchange."""
        finish_writeback = None
        try:
            if exchange is not None:
                finish_writeback = self._submit_exchange(exchange, defer_writeback=True)
            with torch.cuda.stream(self.streams.auxiliary_stream):
                self._initialize_rows(initialization, initialize_rejected, signal_fresh=False)
                if gather is not None:
                    max_blocks = self.config.auxiliary_gather_blocks(
                        self.streams.num_sms,
                        has_fresh_rows=initialization is not None,
                        has_deferred_writeback=finish_writeback is not None,
                    )
                    self.cache.gather_emb_by_entry(*gather, max_blocks=max_blocks)
        finally:
            if finish_writeback is not None:
                finish_writeback()

    def _submit_pdl(
        self,
        exchange: ExchangePlan,
        initialization: Optional[InitializationPlan],
        gather: GatherPlan,
        initialize_rejected: Optional[Callable[[], None]],
    ) -> None:
        """Order the producer's PDL gather after fresh slots become visible."""
        mode = self.config.gather_mode

        def prepare_gather():
            with torch.cuda.stream(self.streams.auxiliary_stream):
                fresh_ready = self._initialize_rows(
                    initialization, initialize_rejected, signal_fresh=True
                )
            if fresh_ready is None:
                return
            if (
                mode is GatherMode.PDL_HOST_WAIT
                and not torch.cuda.is_current_stream_capturing()
            ):
                fresh_ready.synchronize()
            else:
                torch.cuda.current_stream(self.cache.device).wait_event(fresh_ready)

        if mode is GatherMode.PDL_WAIT_BEFORE_EXCHANGE:
            prepare_gather()
            self._submit_exchange(exchange, pdl_gather=gather)
        else:
            self._submit_exchange(exchange, pdl_gather=gather, prepare_gather=prepare_gather)
