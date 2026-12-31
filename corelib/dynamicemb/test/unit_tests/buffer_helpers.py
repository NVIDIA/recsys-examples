# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from typing import Sequence

import torch
from dynamicemb.state.mixed_dim_buffers import MixedDimBuffers


def make(
    kind: str = "fixed",
    rows: Sequence[int] = (32, 48),
    emb_dims: Sequence[int] = (4, 8),
    value_dims: Sequence[int] = (12, 8),  # table 0 also has 8 floats of optimizer state
) -> MixedDimBuffers:
    return MixedDimBuffers(
        emb_dims,
        value_dims,
        rows,
        torch.float32,
        torch.device("cuda", torch.cuda.current_device()),
        kind,
    )


def idx(x) -> torch.Tensor:
    return torch.tensor(x, dtype=torch.int64, device="cuda")
