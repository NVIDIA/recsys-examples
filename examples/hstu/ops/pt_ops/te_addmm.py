# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from collections.abc import Iterator
from contextlib import AbstractContextManager, contextmanager, nullcontext
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

import torch
import torch.nn.functional as F

if TYPE_CHECKING:
    from transformer_engine.common.recipe import Recipe


def _delayed_recipe() -> Recipe:
    from transformer_engine.common.recipe import DelayedScaling, Format

    # Some data-parallel ranks can have no packed rows and skip the GEMM.
    # shortcut: History resets on load until HSTU checkpoints TE recipe state.
    return DelayedScaling(
        fp8_format=Format.HYBRID, reduce_amax=False, backward_override=None
    )


@contextmanager
def _autocast(recipe: Recipe) -> Iterator[None]:
    from transformer_engine.pytorch import autocast
    from transformer_engine.pytorch.quantization import FP8GlobalStateManager

    if (
        recipe.delayed()
        and FP8GlobalStateManager.is_fp8_enabled()
        and FP8GlobalStateManager.get_fp8_recipe() == recipe
    ):
        # Re-entering autocast would save and restore TE's first-module flag.
        yield
        return

    grad_enabled = torch.is_grad_enabled()
    # TE updates delayed amax history on scope exit when grad mode is enabled.
    with (
        torch.set_grad_enabled(grad_enabled or recipe.delayed()),
        autocast(enabled=True, recipe=recipe),
        torch.set_grad_enabled(grad_enabled),
    ):
        yield


def delayed_projection_scope(
    scaling: str, precision: str | None
) -> AbstractContextManager[None]:
    """Advance delayed histories once across a stack of HSTU projections."""
    if scaling == "delayed" and precision is not None:
        return _autocast(_delayed_recipe())
    return nullcontext()


class TEProjection:
    """Apply a TE linear module to the existing HSTU projection parameters."""

    def __init__(
        self, linear: torch.nn.Module, recipe: Recipe, *, fp8_backward: bool
    ) -> None:
        self._linear = linear
        self._recipe = recipe
        self.fp8_backward = fp8_backward

    def train(self, mode: bool) -> TEProjection:
        """Synchronize the unregistered TE module with the owning layer."""
        if self._linear.training != mode:
            self._linear.train(mode)
        return self

    def autocast_scope(self) -> AbstractContextManager[None]:
        """Group delayed projections in a standalone fused operation."""
        return _autocast(self._recipe) if self._recipe.delayed() else nullcontext()

    def __call__(
        self,
        x: torch.Tensor,
        w: torch.Tensor,
        y: torch.Tensor | None,
        *,
        record_backward: bool = False,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None]:
        """Return the projection and optional TE autograd state for its GEMM."""
        rows = x.size(0)
        if rows == 0:
            return x.new_empty((0, w.size(1))), None

        record_backward = record_backward and self.fp8_backward
        x_leaf = x.detach().requires_grad_(record_backward)
        w_leaf = w.detach().requires_grad_(record_backward)
        with torch.set_grad_enabled(record_backward), _autocast(self._recipe):
            padding = (-rows) % 16
            padded_x = F.pad(x_leaf, (0, 0, 0, padding)) if padding else x_leaf
            parameters = {"weight": w_leaf.t().contiguous()}
            if y is not None and y.ndim == 1:
                parameters["bias"] = y.detach()

            out = torch.func.functional_call(self._linear, parameters, (padded_x,))[
                :rows
            ]

        value = out.detach()
        if y is not None and y.ndim == 2:
            value = value + y.detach()
        return value, (out, x_leaf, w_leaf) if record_backward else None


@dataclass(frozen=True)
class ProjectionRecipe:
    """Stock TE recipe for a projection and its CUDA Graph support."""

    scaling: Literal["current", "delayed", "block"]
    block_scaling: tuple[int, int] | None = None
    supports_cuda_graph: bool = False


_PROJECTION_RECIPES = {
    ("fp8", 9): {
        "per-tensor": ProjectionRecipe("current"),
        "delayed": ProjectionRecipe("delayed"),
        "block-1x128-1x128": ProjectionRecipe(
            "block", (1, 1), supports_cuda_graph=True
        ),
        "block-1x128-128x128": ProjectionRecipe(
            "block", (1, 2), supports_cuda_graph=True
        ),
        "block-128x128-1x128": ProjectionRecipe("block", (2, 1)),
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


def build_projection(
    precision: str | None,
    scaling: str,
    weight: torch.Tensor,
    *,
    bias: bool,
    fp8_backward: bool = False,
    training: bool = False,
    sm_major: int | None = None,
) -> TEProjection | None:
    """Build an adapter only for a projection configured to use FP8."""
    if precision is None:
        return None
    recipe_config = get_projection_recipe(precision, scaling, sm_major)

    from transformer_engine.common.recipe import (
        Float8BlockScaling,
        Float8CurrentScaling,
        Format,
    )
    from transformer_engine.pytorch import Linear

    if recipe_config.scaling == "block":
        assert recipe_config.block_scaling is not None
        x_block_dim, w_block_dim = recipe_config.block_scaling
        recipe = Float8BlockScaling(
            fp8_format=Format.HYBRID,
            x_block_scaling_dim=x_block_dim,
            w_block_scaling_dim=w_block_dim,
            backward_override=None,
        )
    elif recipe_config.scaling == "delayed":
        recipe = _delayed_recipe()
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
