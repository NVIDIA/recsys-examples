# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#    http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import torch


class _BatchedDotProduct(torch.autograd.Function):
    """Batched dot product with a 64-bit-index-safe backward path."""

    @staticmethod
    @torch.amp.custom_fwd(device_type="cuda")
    def forward(
        ctx,
        item_embeddings: torch.Tensor,
        input_embeddings: torch.Tensor,
    ) -> torch.Tensor:
        ctx.save_for_backward(item_embeddings, input_embeddings)
        return torch.bmm(item_embeddings, input_embeddings.unsqueeze(2)).squeeze(2)

    @staticmethod
    @torch.amp.custom_bwd(device_type="cuda")
    def backward(ctx, grad_output: torch.Tensor):
        item_embeddings, input_embeddings = ctx.saved_tensors
        grad_output = grad_output.unsqueeze(2)
        grad_item_embeddings = (
            grad_output * input_embeddings.unsqueeze(1)
            if ctx.needs_input_grad[0]
            else None
        )
        grad_input_embeddings = (
            torch.bmm(item_embeddings.transpose(1, 2), grad_output).squeeze(2)
            if ctx.needs_input_grad[1]
            else None
        )
        return grad_item_embeddings, grad_input_embeddings


class _IndexedBatchedDotProduct(torch.autograd.Function):
    """Gather sampled items and accumulate their FP32 gradient in feature tiles."""

    @staticmethod
    @torch.amp.custom_fwd(device_type="cuda")
    def forward(ctx, candidates, input_embeddings, indices):
        # Casting before the gather gives bmm the same values as autocast.
        items = candidates.to(torch.get_autocast_dtype("cuda"))[indices]
        ctx.save_for_backward(candidates, input_embeddings, indices, items)
        return torch.bmm(items, input_embeddings.unsqueeze(2)).squeeze(2)

    @staticmethod
    @torch.amp.custom_bwd(device_type="cuda")
    def backward(ctx, grad_output):
        candidates, input_embeddings, indices, items = ctx.saved_tensors
        grad_output = grad_output.unsqueeze(2)
        grad_candidates = grad_input = None
        higher_order = torch.is_grad_enabled()
        if ctx.needs_input_grad[0]:
            grad_candidates = torch.zeros_like(
                candidates, memory_format=torch.contiguous_format
            )
            if higher_order:
                grad_candidates.index_put_(
                    (indices,),
                    grad_output * input_embeddings.unsqueeze(1),
                    accumulate=True,
                )
            else:
                # Each tile reduces every sampled index in the original order.
                for start in range(0, candidates.size(1), 128):
                    cols = slice(start, start + 128)
                    grad_candidates[:, cols].index_put_(
                        (indices,),
                        grad_output * input_embeddings[:, None, cols],
                        accumulate=True,
                    )
        if ctx.needs_input_grad[1]:
            if higher_order:
                items = candidates[indices]
            grad_input = torch.bmm(items.transpose(1, 2), grad_output).squeeze(2)
        return grad_candidates, grad_input, None


class DotProductSimilarity(torch.nn.Module):
    def __init__(self, dtype) -> None:
        super().__init__()
        self._dtype = dtype

    def indexed(
        self,
        input_embeddings: torch.Tensor,
        candidates: torch.Tensor,
        indices: torch.Tensor,
    ) -> torch.Tensor:
        """Score independently sampled item indices against each input."""
        if (
            input_embeddings.is_cuda
            and input_embeddings.dtype == candidates.dtype == torch.float32
            and self._dtype in (torch.bfloat16, torch.float16)
            and input_embeddings.ndim == candidates.ndim == indices.ndim == 2
            and indices.size(0) == input_embeddings.size(0)
            and input_embeddings.size(0) > 1
            and candidates.size(1) > 0
            and candidates.size(1) % 128 == 0
            and indices.numel() > 0
        ):
            with torch.autocast(device_type="cuda", dtype=self._dtype):
                return _IndexedBatchedDotProduct.apply(
                    candidates, input_embeddings, indices
                )
        return self(input_embeddings, candidates[indices])

    def forward(
        self,
        input_embeddings: torch.Tensor,
        item_embeddings: torch.Tensor,
    ) -> torch.Tensor:
        """
        Args:
            input_embeddings: (B, D,) or (B * r, D) x float. (user_embeddings)
            item_embeddings: (1, X, D) or (B, X, D) x float. (pos/neg)

        Returns:
            (B, X) x float (or (B * r, X) x float).
        """
        with torch.autocast(enabled=True, dtype=self._dtype, device_type="cuda"):
            if item_embeddings.size(0) == 1:
                # [B, D] x ([1, X, D] -> [D, X]) => [B, X]
                return (
                    torch.mm(input_embeddings, item_embeddings.squeeze(0).t()),
                    {},
                )  # [B, X]
            elif input_embeddings.size(0) != item_embeddings.size(0):
                # (B * r, D) x (B, X, D).
                B, X, D = item_embeddings.size()
                return torch.bmm(
                    input_embeddings.view(B, -1, D), item_embeddings.permute(0, 2, 1)
                ).view(-1, X)
            else:
                # assert input_embeddings.size(0) == item_embeddings.size(0)
                # PyTorch 26.07 routes bmm's outer-product backward through a
                # Triton kernel with 32-bit indexing. Use an equivalent backward
                # that remains safe when B * X * D exceeds that indexing range.
                return _BatchedDotProduct.apply(item_embeddings, input_embeddings)
