# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0
"""Batch-owned tensors and completion event transferred to forward."""

from dataclasses import dataclass
from typing import Callable, ContextManager, Optional

import torch
from dynamicemb.lookup.embedding_batch import (
    BatchPlacement,
    EmbeddingBatch,
    PrefetchedEmbeddings,
)
from dynamicemb.state.storage_layout import StorageLayout
from dynamicemb.state.table_execution import TableExecution


@dataclass
class PrefetchState:
    unique_batch: EmbeddingBatch
    offsets: torch.Tensor
    reverse_indices: torch.Tensor
    storage_layout: StorageLayout
    execution: TableExecution
    # Captured before STEP advances. Generic lookup consumes it in forward.
    table_score: int

    # Generic storage defers placement until forward.
    placement: Optional[BatchPlacement] = None
    prefetched_embs: Optional[PrefetchedEmbeddings] = None

    table_gate: Optional[Callable[[], ContextManager]] = None
    batch_ready: Optional[torch.cuda.Event] = None

    def wait_on(self, stream: torch.cuda.Stream) -> None:
        if self.batch_ready is not None:
            stream.wait_event(self.batch_ready)

    def record_stream(self, stream: torch.cuda.Stream) -> None:
        """Marks the per-batch tensors used on ``stream``: a prefetch pipeline
        makes them on its own stream, and the forward that takes them and its
        backward read them on another, past the point where the caching
        allocator would otherwise hand their blocks to the next prefetch."""
        self.unique_batch.record_stream(stream)
        self.offsets.record_stream(stream)
        self.reverse_indices.record_stream(stream)
        if self.placement is not None:
            self.placement.record_stream(stream)
        if self.prefetched_embs is not None:
            for tensor in self.prefetched_embs:
                if tensor is not None:
                    tensor.record_stream(stream)
