# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0
"""Padded row layouts and indexed reads shared by the lookup paths."""

import torch
from dynamicemb.key_value_table import DynamicEmbStorage, Storage
from dynamicemb.types import CopyMode
from dynamicemb_extensions import PaddedBufferView


def _padded_buffer_view(storage: Storage) -> PaddedBufferView:
    """The dims of the padded rows ``storage`` hands out, for the whole batch.

    Per-table embedding dims (on the CUDA device) let the padded-buffer kernels place each
    row's optimizer state at the max_emb_dim offset using the row's own width.
    ``all_dims_vec4`` must reflect per-table dims, not just max_emb_dim: a vec4 store on a
    row whose edim % 4 != 0 would run past its m region into v. ``storage.all_dims_vec4()``
    is the per-table-correct flag used by load/store too.
    """
    return PaddedBufferView(
        storage.embedding_dims(on_device=True),
        storage.max_embedding_dim(),
        storage.max_value_dim(),
        storage.all_dims_vec4(),
    )


def _load_storage_values(
    storage: DynamicEmbStorage,
    storage_rows: torch.Tensor,
    miss_tids: torch.Tensor,
) -> torch.Tensor:
    """Values of the misses, from the rows a key-only storage lookup found.

    A miss storage lacks has a -1 row, which the load skips: its row is left
    unwritten.
    """
    return storage._state.buffers.load_to_padded(
        storage_rows, miss_tids, copy_mode=CopyMode.VALUE
    )
