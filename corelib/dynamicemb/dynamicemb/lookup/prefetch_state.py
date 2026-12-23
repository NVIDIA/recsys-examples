# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0
"""Batch-owned tensors and completion event transferred to forward."""

from dataclasses import dataclass
from typing import Callable, ContextManager, Optional, Union

import torch
from dynamicemb.lookup.batch import BatchPlacement, EmbeddingBatch
from dynamicemb.state.storage_layout import StorageLayout
from dynamicemb.state.table_execution import TableExecution


@dataclass
class SequencePrefetch:
    """Fill one output row per input key from cache slots during inline prefetch.

    After gathering hits or freshly initialized rows, ``pending_rows`` gives
    forward the remaining slots.
    Negative entries mark completed rows. With ``None``, forward gathers every row.
    """

    output: torch.Tensor
    reverse_indices: Optional[torch.Tensor] = None
    pending_rows: Optional[torch.Tensor] = None


@dataclass
class PrefetchState:
    # Generic storage defers placement until forward.
    data: Union[EmbeddingBatch, BatchPlacement]
    reverse_indices: torch.Tensor
    storage_layout: StorageLayout
    table_gate: Optional[Callable[[], ContextManager]] = None
    # Optional output destination. Only inline prefetch can have filled rows.
    # With no pending-row mask, forward reads every value from its current slot.
    sequence_output: Optional[torch.Tensor] = None
    sequence_pending_rows: Optional[torch.Tensor] = None

    # Explicit placement can finish its value transfer on a different stream.
    placement_ready: Optional[torch.cuda.Event] = None

    execution: Optional[TableExecution] = None

    @property
    def placement(self) -> Optional[BatchPlacement]:
        return self.data if isinstance(self.data, BatchPlacement) else None

    @property
    def unique_batch(self) -> EmbeddingBatch:
        return (
            self.data.unique_batch
            if isinstance(self.data, BatchPlacement)
            else self.data
        )

    def wait_on(self, stream: torch.cuda.Stream) -> None:
        if self.placement_ready is not None:
            stream.wait_event(self.placement_ready)

    def record_stream(self, stream: torch.cuda.Stream) -> None:
        """Marks the per-batch tensors used on ``stream``: a prefetch pipeline
        makes them on its own stream, and the forward that takes them and its
        backward read them on another, past the point where the caching
        allocator would otherwise hand their blocks to the next prefetch."""
        self.data.record_stream(stream)
        self.reverse_indices.record_stream(stream)
        for tensor in (
            self.sequence_output,
            self.sequence_pending_rows,
        ):
            if tensor is not None:
                tensor.record_stream(stream)
