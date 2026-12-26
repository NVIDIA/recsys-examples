# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0
"""Allocate and initialize complete rows for new embeddings."""

import torch
from dynamicemb.initializer import MultiTableInitializer
from dynamicemb.optimizer import BaseDynamicEmbeddingOptimizer
from dynamicemb.state.mixed_dim_buffers import MixedDimBuffers, PaddedBuffer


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
