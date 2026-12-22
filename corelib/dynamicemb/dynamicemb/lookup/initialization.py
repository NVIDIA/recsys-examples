# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0
"""Allocate and initialize complete rows for new embeddings."""

import torch
from dynamicemb.initializer import MultiTableInitializer
from dynamicemb.state.mixed_dim_buffers import PaddedBuffer
from dynamicemb_extensions import PaddedBufferView


def _initialize_rows(
    state,
    initializer: MultiTableInitializer,
    keys: torch.Tensor,
    table_ids: torch.Tensor,
    padded_view: PaddedBufferView,
    emb_dtype: torch.dtype,
) -> PaddedBuffer:
    """Fresh ``[len(keys), max_value_dim]`` rows: initialized embedding, reset optimizer state."""
    n = keys.numel()
    rows = PaddedBuffer.empty(padded_view, n, emb_dtype, keys.device)
    with torch.cuda.nvtx.range("op:initializer"):
        initializer(
            rows.emb(),
            keys,
            table_ids,
            torch.arange(n, dtype=torch.int64, device=keys.device),
        )
    if rows.has_state:
        state.optimizer.reset_optimizer_states(
            rows.state(), emb_dims=padded_view.emb_dims[table_ids]
        )
    return rows
