# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0

import torch
import triton
import triton.language as tl

from .triton_layer_norm import _maximum_with_nan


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
    descale = amax * (1.0 / 448.0)
    descale = tl.where(descale == 0.0, 1.0, descale)
    scaled = tl.clamp(
        tl.div_rn(values, descale[None, :]),
        -448.0,
        448.0,
        propagate_nan=tl.PropagateNan.ALL,
    ).to(tl.float8e4nv)

    # Store output channels as contiguous rows for the column-major GEMM operand.
    output_offsets = channels[:, None].to(tl.int64) * K + rows[None, :]
    tl.store(quantized + output_offsets, tl.trans(scaled), mask=tl.trans(mask))
    tl.store(scale + channels, descale, mask=channels < N)


def triton_quantize_fp8_weight(
    weight: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize a BF16 CUDA weight [K, N] to contiguous E4M3 [N, K] and scales [N, 1]."""
    if weight.dim() != 2 or weight.dtype != torch.bfloat16 or not weight.is_cuda:
        raise ValueError("FP8 weight quantization requires a BF16 CUDA matrix")
    k, n = weight.shape
    if k == 0:
        raise ValueError("FP8 weight quantization requires a nonempty K dimension")
    quantized = weight.new_empty((n, k), dtype=torch.float8_e4m3fn)
    scale = weight.new_empty((n, 1), dtype=torch.float32)
    if n == 0:
        return quantized, scale

    block_k = triton.next_power_of_2(k)
    block_n = min(8, max(1, 4096 // block_k))
    _quantize_fp8_weight[(triton.cdiv(n, block_n),)](
        weight,
        quantized,
        scale,
        k,
        n,
        weight.stride(0),
        weight.stride(1),
        BLOCK_K=block_k,
        BLOCK_N=block_n,
        num_warps=4 if block_k <= 8192 else 8,
    )
    return quantized, scale
