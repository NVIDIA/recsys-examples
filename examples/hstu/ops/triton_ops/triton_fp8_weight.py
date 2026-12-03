# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0

import torch
import triton
import triton.language as tl
from commons.ops.triton_ops.common import triton_autotune

from .triton_layer_norm import _maximum_with_nan

_FP8_DTYPE = torch.float8_e4m3fn
_FP8_MAX = torch.finfo(_FP8_DTYPE).max


@triton_autotune(
    configs=[
        triton.Config(
            {"BLOCK_N": block_n},
            num_warps=4,
        )
        for block_n in (1, 2, 4, 8)
    ]
    + [triton.Config({"BLOCK_N": block_n}, num_warps=8) for block_n in (4, 8)],
    key=["K", "N", "stride_k", "stride_n"],
    prune_configs_by={
        # Bound the tile size while keeping a single channel for wide K.
        "early_config_prune": lambda configs, _named_args, *, BLOCK_K, **_: [
            config
            for config in configs
            if BLOCK_K * config.kwargs["BLOCK_N"] <= max(8192, BLOCK_K)
        ],
    },
)
@triton.jit
def _quantize_fp8_weight(
    weight,
    quantized,
    scale,
    K,
    N,
    stride_k,
    stride_n,
    BLOCK_K: tl.constexpr,
    BLOCK_N: tl.constexpr,
    FP8_MAX: tl.constexpr,
):
    rows = tl.arange(0, BLOCK_K)
    channels = tl.program_id(0) * BLOCK_N + tl.arange(0, BLOCK_N)
    mask = (rows[:, None] < K) & (channels[None, :] < N)
    offsets = (
        rows[:, None].to(tl.int64) * stride_k
        + channels[None, :].to(tl.int64) * stride_n
    )
    values = tl.load(weight + offsets, mask=mask, other=0.0).to(tl.float32)
    amax = tl.reduce(tl.abs(values), 0, _maximum_with_nan)
    descale = amax * (1.0 / FP8_MAX)
    descale = tl.where(descale == 0.0, 1.0, descale)
    scaled = tl.clamp(
        tl.div_rn(values, descale[None, :]),
        -FP8_MAX,
        FP8_MAX,
        propagate_nan=tl.PropagateNan.ALL,
    ).to(quantized.dtype.element_ty)

    # Store output channels as contiguous rows for the column-major GEMM operand.
    output_offsets = channels[:, None].to(tl.int64) * K + rows[None, :]
    tl.store(quantized + output_offsets, tl.trans(scaled), mask=tl.trans(mask))
    tl.store(scale + channels, descale, mask=channels < N)


def triton_quantize_fp8_weight(
    weight: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize 16-bit floating-point CUDA weights [K, N] to contiguous E4M3 [N, K]."""
    if (
        weight.dim() != 2
        or weight.dtype not in (torch.bfloat16, torch.float16)
        or not weight.is_cuda
    ):
        raise ValueError(
            "FP8 weight quantization requires a 16-bit floating-point CUDA matrix"
        )
    k, n = weight.shape
    quantized = weight.new_empty((n, k), dtype=_FP8_DTYPE)
    scale = weight.new_empty((n, 1), dtype=torch.float32)

    _quantize_fp8_weight[lambda meta: (triton.cdiv(n, meta["BLOCK_N"]),)](
        weight,
        quantized,
        scale,
        k,
        n,
        weight.stride(0),
        weight.stride(1),
        BLOCK_K=triton.next_power_of_2(k),
        FP8_MAX=_FP8_MAX,
    )
    return quantized, scale
