# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from collections.abc import Callable
from dataclasses import dataclass
from functools import partial

import nvtx
import torch
import torch.nn.functional as F


def _quantize(
    tensor: torch.Tensor,
    *,
    columnwise: bool,
    gradient: bool = False,
    block_scaling_dim: int | None = None,
) -> torch.Tensor:
    with nvtx.annotate("fp8 projection quantizer setup"):
        from transformer_engine.pytorch import DType

        dtype = DType.kFloat8E5M2 if gradient else DType.kFloat8E4M3
        if block_scaling_dim is None:
            from transformer_engine.pytorch import Float8CurrentScalingQuantizer

            # Current scaling also needs rowwise storage for columnwise operands.
            quantizer = Float8CurrentScalingQuantizer(
                dtype, tensor.device, rowwise=True, columnwise=columnwise
            )
        else:
            from transformer_engine.pytorch import Float8BlockQuantizer

            quantizer = Float8BlockQuantizer(
                dtype,
                rowwise=True,
                columnwise=columnwise,
                block_scaling_dim=block_scaling_dim,
            )
    with nvtx.annotate("fp8 projection contiguous operand"):
        contiguous = tensor.contiguous()
    with nvtx.annotate("fp8 projection quantize operand"):
        return quantizer(contiguous)


def te_fp8_addmm_silu_fwd(
    x: torch.Tensor,
    w: torch.Tensor,
    y: torch.Tensor | None,
    silu: bool = False,
    *,
    block_scaling: tuple[int, int] | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Compute a BF16 projection and optional SiLU using an FP8 GEMM."""
    rows = x.size(0)
    if rows == 0:
        z = x.new_empty((0, w.size(1)))
        return z, F.silu(z) if silu else None

    from transformer_engine.pytorch.cpp_extensions import general_gemm

    x_block_dim, w_block_dim = block_scaling or (None, None)
    # Pad within the projection so neither attention offsets nor loss rows change.
    padding = (-rows) % 16
    if padding:
        with nvtx.annotate("fp8 projection pad forward input"):
            padded_x = F.pad(x, (0, 0, 0, padding))
        x_fp8 = _quantize(padded_x, columnwise=False, block_scaling_dim=x_block_dim)
        del padded_x
    else:
        x_fp8 = _quantize(x, columnwise=False, block_scaling_dim=x_block_dim)
    if w_block_dim is None:
        w_fp8 = _quantize(w, columnwise=True)
        layout = "NN"
    else:
        # Quantize [out, in] weights so the K blocks are contiguous for TN.
        w_fp8 = _quantize(w.t(), columnwise=False, block_scaling_dim=w_block_dim)
        layout = "TN"
    if y is None or y.ndim == 1:
        z, *_ = general_gemm(w_fp8, x_fp8, layout=layout, out_dtype=x.dtype, bias=y)
    else:
        if padding:
            with nvtx.annotate("fp8 projection pad residual"):
                residual = F.pad(y, (0, 0, 0, padding))
        else:
            with nvtx.annotate("fp8 projection clone residual"):
                residual = y.contiguous().clone()
        z, *_ = general_gemm(
            w_fp8,
            x_fp8,
            layout=layout,
            out_dtype=x.dtype,
            out=residual,
            accumulate=True,
        )
    z = z[:rows]
    return z, F.silu(z) if silu else None


def _quantize_fp8_per_row(tensor: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    fp8_dtype = torch.float8_e4m3fn
    fp8_max = torch.finfo(fp8_dtype).max
    with nvtx.annotate("fp8 projection contiguous operand"):
        tensor = tensor.to(dtype=torch.float32, memory_format=torch.contiguous_format)
    with nvtx.annotate("fp8 projection quantize operand"):
        scale = tensor.abs().amax(dim=1, keepdim=True) / fp8_max
        scale = torch.where(scale == 0, 1.0, scale)
        quantized = (tensor / scale).clamp(-fp8_max, fp8_max).to(fp8_dtype)
    return quantized, scale


def rowwise_fp8_addmm_silu_fwd(
    x: torch.Tensor, w: torch.Tensor, y: torch.Tensor | None, silu: bool = False
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Use one E4M3 scale per activation row and weight output channel."""
    if x.size(0) == 0:
        z = x.new_empty((0, w.size(1)))
        return z, F.silu(z) if silu else None

    x_fp8, x_scale = _quantize_fp8_per_row(x)
    weight_fp8, weight_scale = _quantize_fp8_per_row(w.t())
    bias = y.contiguous() if y is not None and y.ndim == 1 else None
    z = F.scaled_mm(
        x_fp8,
        weight_fp8.t(),
        x_scale,
        F.ScalingType.RowWise,
        weight_scale.t(),
        F.ScalingType.RowWise,
        bias=bias,
        output_dtype=x.dtype,
        use_fast_accum=True,
    )
    if y is not None and bias is None:
        z = z + y
    return z, F.silu(z) if silu else None


@dataclass(frozen=True)
class ProjectionRecipe:
    """Projection forward kernel and supported execution paths."""

    forward: Callable[..., tuple[torch.Tensor, torch.Tensor | None]]
    supports_fp8_backward: bool = False
    supports_cuda_graph: bool = False


_PROJECTION_RECIPES = {
    ("fp8", 9): {
        "per-tensor": ProjectionRecipe(
            te_fp8_addmm_silu_fwd, supports_fp8_backward=True
        ),
        "rowwise": ProjectionRecipe(
            rowwise_fp8_addmm_silu_fwd, supports_cuda_graph=True
        ),
        "block-1x128-1x128": ProjectionRecipe(
            partial(te_fp8_addmm_silu_fwd, block_scaling=(1, 1)),
            supports_cuda_graph=True,
        ),
        "block-1x128-128x128": ProjectionRecipe(
            partial(te_fp8_addmm_silu_fwd, block_scaling=(1, 2)),
            supports_cuda_graph=True,
        ),
        "block-128x128-1x128": ProjectionRecipe(
            partial(te_fp8_addmm_silu_fwd, block_scaling=(2, 1))
        ),
    }
}


def get_projection_recipe(
    precision: str, scaling: str, sm_major: int | None = None
) -> ProjectionRecipe:
    """Resolve scaling on the selected CUDA architecture, or check its name offline."""
    if not isinstance(precision, str) or not any(
        dtype == precision for dtype, _ in _PROJECTION_RECIPES
    ):
        raise ValueError(f"Unsupported HSTU projection precision: {precision!r}")
    if not isinstance(scaling, str):
        raise ValueError(
            f"Unsupported HSTU {precision.upper()} projection scaling: {scaling!r}"
        )
    if sm_major is None and torch.cuda.is_available():
        sm_major = torch.cuda.get_device_capability()[0]

    for (dtype, major), recipes in _PROJECTION_RECIPES.items():
        if dtype == precision and (sm_major is None or major == sm_major):
            recipe = recipes.get(scaling)
            if recipe is not None:
                return recipe

    device = f" on CUDA compute capability {sm_major}.x" if sm_major is not None else ""
    raise ValueError(
        f"Unsupported HSTU {precision.upper()} projection scaling {scaling!r}{device}"
    )


def te_fp8_linear_bwd(
    x: torch.Tensor, w: torch.Tensor, dz: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute BF16 input and weight gradients using FP8 GEMMs."""
    rows = x.size(0)
    if rows == 0:
        return torch.empty_like(x), torch.zeros_like(w)

    from transformer_engine.pytorch.cpp_extensions import general_gemm

    padding = (-rows) % 16
    if padding:
        with nvtx.annotate("fp8 projection pad backward operands"):
            x = F.pad(x, (0, 0, 0, padding))
            dz = F.pad(dz, (0, 0, 0, padding))
    x_fp8 = _quantize(x, columnwise=True)
    w_fp8 = _quantize(w, columnwise=False)
    dz_fp8 = _quantize(dz, columnwise=True, gradient=True)
    # TN computes dz @ w.T and NT computes x.T @ dz.
    dx, *_ = general_gemm(
        w_fp8, dz_fp8, layout="TN", out_dtype=x.dtype, use_split_accumulator=True
    )
    dw, *_ = general_gemm(
        dz_fp8, x_fp8, layout="NT", out_dtype=w.dtype, use_split_accumulator=True
    )
    return dx[:rows], dw
