# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
import torch.nn.functional as F
from ops.triton_ops.triton_fp8_weight import triton_quantize_fp8_weight

if TYPE_CHECKING:
    from transformer_engine.common.recipe import Recipe


class TEProjection:
    """Apply a TE linear module to existing HSTU projection parameters."""

    def __init__(
        self,
        linear: torch.nn.Module,
        recipe: Recipe,
        *,
        fp8_backward: bool,
    ) -> None:
        self._linear = linear
        self._recipe = recipe
        self.fp8_backward = fp8_backward

    def train(self, mode: bool) -> TEProjection:
        """Synchronize the unregistered TE module with the owning layer."""
        if self._linear.training != mode:
            self._linear.train(mode)
        return self

    def __call__(
        self,
        x: torch.Tensor,
        w: torch.Tensor,
        y: torch.Tensor | None,
        *,
        num_tokens: int,
        record_backward: bool = False,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None]:
        """Project the valid rows of an activation with an optional zero tail."""
        if num_tokens == 0:
            return x.new_empty((0, w.size(1))), None

        from transformer_engine.pytorch import autocast

        record_backward = record_backward and self.fp8_backward
        x_leaf = x.detach().requires_grad_(record_backward)
        w_leaf = w.detach().requires_grad_(record_backward)
        with torch.set_grad_enabled(record_backward), autocast(recipe=self._recipe):
            parameters = {"weight": w_leaf.t().contiguous()}
            if y is not None and y.ndim == 1:
                parameters["bias"] = y.detach()

            out = torch.func.functional_call(self._linear, parameters, (x_leaf,))[
                :num_tokens
            ]

        value = out.detach()
        if y is not None and y.ndim == 2:
            value = value + y.detach()
        return value, (out, x_leaf, w_leaf) if record_backward else None


def _quantize_fp8_per_row(tensor: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    fp8_dtype = torch.float8_e4m3fn
    fp8_max = torch.finfo(fp8_dtype).max
    tensor = tensor.to(dtype=torch.float32, memory_format=torch.contiguous_format)
    scale = tensor.abs().amax(dim=1, keepdim=True) / fp8_max
    scale = torch.where(scale == 0, 1.0, scale)
    return (tensor / scale).clamp(-fp8_max, fp8_max).to(fp8_dtype), scale


class RowwiseFP8Projection:
    """Apply per-token and per-output-channel FP8 scaling in the forward GEMM."""

    fp8_backward = False

    def train(self, mode: bool) -> RowwiseFP8Projection:
        """Accept the owning layer's mode with no projection state to update."""
        return self

    def allocate_activation(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Allocate FP8 activation data and its FP32 per-row descales."""
        return (
            x.new_empty(x.shape, dtype=torch.float8_e4m3fn),
            x.new_empty((x.size(0), 1), dtype=torch.float32),
        )

    @torch.no_grad()
    def __call__(
        self,
        x: torch.Tensor,
        w: torch.Tensor,
        y: torch.Tensor | None,
        *,
        num_tokens: int,
        record_backward: bool = False,
        quantized_input: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, None]:
        """Project valid rows using prequantized activations when supplied."""
        if num_tokens == 0:
            return x.new_empty((0, w.size(1))), None

        if quantized_input is None:
            x_fp8, x_scale = _quantize_fp8_per_row(x[:num_tokens])
        else:
            x_fp8, x_scale = quantized_input
        w_fp8, w_scale = triton_quantize_fp8_weight(w)
        bias = y.contiguous() if y is not None and y.ndim == 1 else None
        rowwise = F.ScalingType.RowWise
        gemm_args = (x_fp8, w_fp8.t(), x_scale, rowwise, w_scale.t(), rowwise)
        residual = None
        if y is not None and y.ndim == 2:
            residual = y if y.size(0) == num_tokens else y[:num_tokens]
            scaled_addmm = getattr(F, "scaled_addmm", None)
            if (
                scaled_addmm is not None
                and residual.shape == (num_tokens, w.size(1))
                and residual.dtype == x.dtype
                and residual.stride() == (w.size(1), 1)
                and residual.data_ptr() % 16 == 0
                and not residual.is_neg()
            ):
                try:
                    return scaled_addmm(residual, *gemm_args, use_fast_accum=True), None
                except NotImplementedError:
                    # Some builds route row-wise scaled_mm through CUTLASS.
                    pass
        value = F.scaled_mm(
            *gemm_args, bias=bias, output_dtype=x.dtype, use_fast_accum=True
        )
        if residual is not None:
            value = value + residual
        return value, None


@dataclass(frozen=True)
class ProjectionRecipe:
    """Projection scaling recipe and its CUDA Graph support."""

    block_scaling: tuple[int, int] | None = None
    supports_cuda_graph: bool = False
    rowwise: bool = False


_SCALING_RECIPES = {
    # TODO: extend with other cc's and precisions in the future
    ("fp8", 9): {
        "per-tensor": ProjectionRecipe(),
        "rowwise": ProjectionRecipe(rowwise=True),
        "block-1x128-1x128": ProjectionRecipe((1, 1), supports_cuda_graph=True),
        "block-1x128-128x128": ProjectionRecipe((1, 2), supports_cuda_graph=True),
        "block-128x128-1x128": ProjectionRecipe((2, 1)),
    }
}


def get_projection_recipe(
    precision: str, scaling: str, sm_major: int | None = None
) -> ProjectionRecipe:
    """Resolve scaling on the selected CUDA architecture"""
    if not any(dtype == precision for dtype, _ in _SCALING_RECIPES):
        raise ValueError(f"Unsupported HSTU projection precision: {precision!r}")
    if not isinstance(scaling, str):
        raise TypeError(
            f"Unsupported HSTU {precision.upper()} projection scaling: {scaling!r}"
        )
    if sm_major is None and torch.cuda.is_available():
        sm_major = torch.cuda.get_device_capability()[0]

    for (dtype, major), recipes in _SCALING_RECIPES.items():
        if dtype == precision and (major == sm_major):
            recipe = recipes.get(scaling)
            if recipe is not None:
                return recipe

    device = f" on CUDA compute capability {sm_major}.x" if sm_major is not None else ""
    raise ValueError(
        f"Unsupported HSTU {precision.upper()} projection scaling {scaling!r}{device}"
    )


def build_projection(
    precision: str | None,
    scaling: str,
    weight: torch.Tensor,
    *,
    bias: bool,
    fp8_backward: bool = False,
    training: bool = False,
    sm_major: int | None = None,
) -> TEProjection | RowwiseFP8Projection | None:
    """Build an adapter only for a projection configured to use FP8."""
    if precision is None:
        return None
    recipe_config = get_projection_recipe(precision, scaling, sm_major)
    if recipe_config.rowwise:
        if fp8_backward:
            raise ValueError("HSTU rowwise FP8 projections support forward only")
        return RowwiseFP8Projection()

    from transformer_engine.common.recipe import (
        Float8BlockScaling,
        Float8CurrentScaling,
        Format,
    )
    from transformer_engine.pytorch import Linear

    if recipe_config.block_scaling is not None:
        x_block_dim, w_block_dim = recipe_config.block_scaling
        recipe = Float8BlockScaling(
            fp8_format=Format.HYBRID,
            x_block_scaling_dim=x_block_dim,
            w_block_scaling_dim=w_block_dim,
            backward_override=None,
        )
    else:
        recipe = Float8CurrentScaling(fp8_format=Format.HYBRID, backward_override=None)

    # Functional calls supply the real weights. The placeholders allocate no storage.
    linear = Linear(
        in_features=weight.size(0),
        out_features=weight.size(1),
        bias=bias,
        params_dtype=weight.dtype,
        device="meta",
    ).train(training)
    return TEProjection(linear, recipe, fp8_backward=fp8_backward)
