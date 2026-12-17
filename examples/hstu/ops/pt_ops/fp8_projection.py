# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import torch
import torch.nn.functional as F
from ops.triton_ops.triton_fp8_weight import triton_quantize_fp8_weight

# for now (until backwards fp8 implemented) fp8 is e4m3
FP8_DTYPE = torch.float8_e4m3fn
FP8_MAX = torch.finfo(FP8_DTYPE).max


def _quantize_fp8_per_row(tensor: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    tensor = tensor.to(dtype=torch.float32, memory_format=torch.contiguous_format)
    scale = tensor.abs().amax(dim=1, keepdim=True) / FP8_MAX
    scale = torch.where(scale == 0, 1.0, scale)
    return (tensor / scale).clamp(-FP8_MAX, FP8_MAX).to(FP8_DTYPE), scale


def allocate_fp8_activation(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Allocate E4M3 activation values and one FP32 descale per token."""
    return (
        x.new_empty(x.shape, dtype=torch.float8_e4m3fn),
        x.new_empty((x.size(0), 1), dtype=torch.float32),
    )


def validate_fp8_projection_shape(w: torch.Tensor) -> None:
    """Require positive input and output widths divisible by 16 for FP8 GEMMs."""
    k, n = w.shape
    if k == 0 or n == 0 or k % 16 or n % 16:
        raise ValueError(
            "FP8 projection requires K and N to be positive multiples of 16, "
            f"got K={k}, N={n}"
        )


@torch.no_grad()
def rowwise_fp8_projection(
    x: torch.Tensor,
    w: torch.Tensor,
    y: torch.Tensor | None,
    *,
    quantized_input: tuple[torch.Tensor, torch.Tensor] | None = None,
    quantized_weight: tuple[torch.Tensor, torch.Tensor] | None = None,
) -> torch.Tensor:
    """Apply an FP8 projection to packed rows with an optional bias or residual.

    Inference can reuse the (E4M3 values, FP32 scales) pair returned by
    triton_quantize_fp8_weight. Training quantizes its updated weight each step.
    """
    validate_fp8_projection_shape(w)
    n = w.size(1)
    if x.size(0) == 0:
        return x.new_empty((0, n))

    if quantized_input is None:
        quantized_input = _quantize_fp8_per_row(x)
    x_fp8, x_scale = quantized_input
    if quantized_weight is None:
        quantized_weight = triton_quantize_fp8_weight(w)
    w_fp8, w_scale = quantized_weight
    bias = y.contiguous() if y is not None and y.ndim == 1 else None
    residual = y if y is not None and y.ndim == 2 else None
    # [M, K] @ [K, N] -> [M, N], with M packed tokens, K input features,
    # and N output features.
    gemm_args = (
        x_fp8,
        w_fp8.t(),
        x_scale,
        F.ScalingType.RowWise,
        w_scale.t(),
        F.ScalingType.RowWise,
    )
    if residual is not None:
        # Use F.scaled_addmm directly once the minimum supported PyTorch
        # version provides it.
        scaled_addmm = getattr(F, "scaled_addmm", None)
        if (
            scaled_addmm is not None
            and residual.shape == (x.size(0), n)
            and residual.dtype == x.dtype
            and residual.stride() == (n, 1)
            and residual.data_ptr() % 16 == 0
            and not residual.is_neg()
        ):
            try:
                return scaled_addmm(residual, *gemm_args, use_fast_accum=True)
            except NotImplementedError:
                # Some builds route row-wise scaled_mm through CUTLASS.
                pass

    if residual is not None and residual.dtype == x.dtype == torch.float16:
        # Add the residual before rounding to FP16, as in the fused epilogue.
        value = F.scaled_mm(*gemm_args, output_dtype=torch.float32, use_fast_accum=True)
        return value.add_(residual).to(x.dtype)

    value = F.scaled_mm(
        *gemm_args, bias=bias, output_dtype=x.dtype, use_fast_accum=True
    )
    return value + residual if residual is not None else value
