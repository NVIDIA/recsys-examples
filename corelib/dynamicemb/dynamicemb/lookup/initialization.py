# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0
"""Initialize admitted rows and non-admitted embeddings."""

from typing import NamedTuple, Optional

import torch
from dynamicemb.initializer import MultiTableInitializer
from dynamicemb.lookup.embedding_batch import EmbeddingBatch
from dynamicemb.optimizer import BaseDynamicEmbeddingOptimizer
from dynamicemb.state.mixed_dim_buffers import MixedDimBuffers, PaddedBuffer


class InitializationPlan(NamedTuple):
    keys: torch.Tensor
    table_ids: torch.Tensor
    cache_slots: torch.Tensor


def create_initialized_rows(
    buffers: MixedDimBuffers,
    initializer: MultiTableInitializer,
    optimizer: BaseDynamicEmbeddingOptimizer,
    keys: torch.Tensor,
    table_ids: torch.Tensor,
) -> PaddedBuffer:
    """Fresh ``[len(keys), max_value_dim]`` rows: initialized embedding, reset optimizer state."""
    n = keys.numel()
    padded_view = buffers.padded_buffer_view()
    rows = PaddedBuffer.empty(padded_view, n, buffers.dtype, keys.device)
    with torch.cuda.nvtx.range("op:initializer"):
        initializer(
            rows.emb(),
            keys,
            table_ids,
            torch.arange(n, dtype=torch.int64, device=keys.device),
        )
    if rows.has_state:
        optimizer.reset_optimizer_states(
            rows.state(), emb_dims=padded_view.emb_dims[table_ids]
        )
    return rows


def initialize_non_admitted(
    unique_embs: torch.Tensor,
    unique_batch: EmbeddingBatch,
    positions: torch.Tensor,
    initializer,
    admitter,
    *,
    stream: Optional[torch.cuda.Stream] = None,
) -> None:
    """Initialize each rejected unique key once, without a cache or optimizer row."""
    rejected_initializer = (
        admitter.non_admitted_initializer if admitter is not None else None
    )
    initialize = rejected_initializer or initializer
    with torch.cuda.nvtx.range("op:initializer"):
        if stream is None:
            initialize(unique_embs, unique_batch.keys, unique_batch.tids, positions)
            return

        # A later queued batch can still be consuming this initializer's
        # cuRAND state. Issue both initializations on the cache's same stream.
        consumer = torch.cuda.current_stream(unique_embs.device)
        stream.wait_stream(consumer)
        try:
            with torch.cuda.stream(stream):
                initialize(unique_embs, unique_batch.keys, unique_batch.tids, positions)
        finally:
            consumer.wait_stream(stream)
