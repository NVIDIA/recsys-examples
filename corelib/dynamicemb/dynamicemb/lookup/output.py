# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0
"""Allocate and gather sequence or pooled outputs from a placed batch."""

from dataclasses import dataclass
from typing import TYPE_CHECKING, Callable, NamedTuple, Optional, Tuple

import torch
from dynamicemb.lookup.embedding_layout import EmbeddingLayout
from dynamicemb.lookup.initialization import initialize_non_admitted
from dynamicemb.types import CopyMode
from dynamicemb_extensions import gather_embedding, gather_embedding_pooled

if TYPE_CHECKING:
    from dynamicemb.lookup.prefetch import PrefetchState
    from dynamicemb.state.mixed_dim_buffers import MixedDimBuffers


# Hierarchical lookup returns a slice of its communication buffer and an
# optional int32 destination row per input occurrence. Outside its lookup
# window the allocator returns None. Taking a slice advances the window.
OutputAlloc = Callable[
    [int, int, torch.dtype], Optional[Tuple[torch.Tensor, Optional[torch.Tensor]]]
]


@dataclass(frozen=True)
class OutputSpec:
    """The actual layout for this forward, including any unpooled override."""

    layout: EmbeddingLayout
    dtype: torch.dtype
    allocator: Optional[OutputAlloc] = None

    def can_gather_directly(
        self, buffer_dtype: torch.dtype, non_admitted_positions: Optional[torch.Tensor]
    ) -> bool:
        return (
            not self.layout.is_pooling
            and self.dtype == buffer_dtype
            and non_admitted_positions is None
        )

    def allocate_sequence(
        self, device: torch.device
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        shape = self.layout.sequence_shape()
        if self.allocator is not None:
            allocated = self.allocator(*shape, self.dtype)
            if allocated is not None:
                return allocated
        return torch.empty(shape, dtype=self.dtype, device=device), None


class PrefetchedEmbeddings(NamedTuple):
    """Exactly one destination is populated. None for pending_slots means complete."""

    output_embs: Optional[torch.Tensor] = None
    unique_embs: Optional[torch.Tensor] = None
    pending_slots: Optional[torch.Tensor] = None

    @property
    def destination(self) -> torch.Tensor:
        if self.output_embs is not None:
            return self.output_embs
        assert self.unique_embs is not None
        return self.unique_embs

    @classmethod
    def allocate(
        cls,
        output_spec: OutputSpec,
        buffers: "MixedDimBuffers",
        non_admitted_positions: Optional[torch.Tensor],
        refill_slots: torch.Tensor,
        num_reads: int,
    ) -> Optional["PrefetchedEmbeddings"]:
        """Choose a destination after placement knows the actual rejected keys."""
        num_unique = refill_slots.numel()
        if num_reads == num_unique:
            return None
        pending_slots = refill_slots if num_reads else None
        if output_spec.can_gather_directly(buffers.dtype, non_admitted_positions):
            # The hierarchical allocator advances a communication window in forward.
            if output_spec.allocator is not None:
                return None
            output_embs, _ = output_spec.allocate_sequence(refill_slots.device)
            return cls(output_embs=output_embs, pending_slots=pending_slots)

        unique_embs = torch.empty(
            (num_unique, buffers.max_emb_dim),
            dtype=buffers.dtype,
            device=refill_slots.device,
        )
        return cls(unique_embs=unique_embs, pending_slots=pending_slots)


def gather_output_from_unique_embs(
    unique_embs: torch.Tensor,
    prefetch_state: "PrefetchState",
    pooling_weights: Optional[torch.Tensor],
    output_spec: OutputSpec,
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    """Pool or expand unique embeddings in input order, converting dtype on output."""
    layout = output_spec.layout
    with torch.cuda.nvtx.range("op:gather_embedding"):
        if layout.is_pooling:
            output = torch.empty(
                layout.pooled_shape(),
                dtype=output_spec.dtype,
                device=unique_embs.device,
            )
            gather_embedding_pooled(
                unique_embs,
                output,
                prefetch_state.reverse_indices,
                prefetch_state.offsets,
                layout.pooling_mode,
                layout.total_D,
                layout.batch_size,
                layout.D_offsets,
                layout.max_D,
                pooling_weights,
                layout.feature_dims_vec4,
            )
            return output, None

        output, output_row_indices = output_spec.allocate_sequence(unique_embs.device)
        gather_embedding(
            unique_embs, output, prefetch_state.reverse_indices, output_row_indices
        )
        return output, output_row_indices


def gather_output_from_placement(
    prefetch_state: "PrefetchState",
    pooling_weights: Optional[torch.Tensor],
    output_spec: OutputSpec,
    initializer,
    admitter,
    *,
    initialization_stream: Optional[torch.cuda.Stream] = None,
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    """Read the current table rows when no embeddings were gathered early."""
    placement = prefetch_state.placement
    assert placement is not None
    buffers = placement.slot_owner._state.buffers
    unique_batch = prefetch_state.unique_batch
    rejected = placement.non_admitted_positions
    # HBM-direct can run out of unpinned slots. Admission rejections, if any,
    # get their configured initializer after the gather.
    zero_missing = prefetch_state.storage_layout.hbm_direct
    if output_spec.can_gather_directly(buffers.dtype, rejected):
        output, output_row_indices = output_spec.allocate_sequence(unique_batch.keys.device)
        with torch.cuda.nvtx.range("op:load_from_flat"):
            buffers.gather_emb_by_entry(
                placement.value_rows,
                unique_batch.tids,
                prefetch_state.reverse_indices,
                output,
                output_row_indices,
                zero_missing=zero_missing,
            )
        return output, output_row_indices

    with torch.cuda.nvtx.range("op:load_from_flat"):
        unique_embs = buffers.load_to_padded(
            placement.value_rows,
            unique_batch.tids,
            copy_mode=CopyMode.EMBEDDING,
            zero_missing=zero_missing,
        )
    if rejected is not None:
        initialize_non_admitted(
            unique_embs,
            unique_batch,
            rejected,
            initializer,
            admitter,
            stream=initialization_stream,
        )
    return gather_output_from_unique_embs(
        unique_embs, prefetch_state, pooling_weights, output_spec
    )
