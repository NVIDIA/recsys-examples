# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0
"""Inputs, placements and output materialization for one embedding lookup."""

from dataclasses import dataclass
from typing import TYPE_CHECKING, Callable, NamedTuple, Optional, Tuple, Union

import torch
from dynamicemb.lookup.embedding_layout import EmbeddingLayout
from dynamicemb.types import CopyMode
from dynamicemb_extensions import gather_embedding, gather_embedding_pooled

if TYPE_CHECKING:
    from dynamicemb.key_value_table import DynamicEmbCache, DynamicEmbStorage
    from dynamicemb.lookup.prefetch_state import PrefetchState
    from dynamicemb.state.mixed_dim_buffers import MixedDimBuffers


@dataclass(frozen=True)
class EmbeddingBatch:
    """Aligned entries. Raw inputs can use table offsets in place of tids.

    Frequencies are batch increments. A device count describes a valid prefix
    of a capacity-sized buffer. Exact-sized inputs leave it unset.
    """

    keys: torch.Tensor
    tids: Optional[torch.Tensor] = None
    frequencies: Optional[torch.Tensor] = None
    customized_scores: Optional[torch.Tensor] = None
    num_valid: Optional[torch.Tensor] = None

    def record_stream(self, stream: torch.cuda.Stream) -> None:
        for tensor in (
            self.keys,
            self.tids,
            self.frequencies,
            self.customized_scores,
            self.num_valid,
        ):
            if tensor is not None:
                tensor.record_stream(stream)


@dataclass
class BatchPlacement:
    """Locations in the table serving forward, one per unique key.

    Pins address hash slots. Values address physical rows, which can survive
    a rehash. A cache uses the same tensor for both.
    """

    unique_batch: EmbeddingBatch
    slot_owner: Union["DynamicEmbCache", "DynamicEmbStorage"]
    slots: torch.Tensor
    value_rows: torch.Tensor
    non_admitted_positions: Optional[torch.Tensor] = None
    key_map_generation: int = 0

    def prepare_for_backward(self) -> "BatchPlacement":
        """Drop forward-only inputs without copying keys, slots or value rows."""
        unique_batch = self.unique_batch
        if (
            unique_batch.frequencies is None
            and unique_batch.customized_scores is None
            and self.non_admitted_positions is None
        ):
            return self
        return BatchPlacement(
            EmbeddingBatch(
                unique_batch.keys, unique_batch.tids, num_valid=unique_batch.num_valid
            ),
            self.slot_owner,
            self.slots,
            self.value_rows,
            key_map_generation=self.key_map_generation,
        )

    def record_stream(self, stream: torch.cuda.Stream) -> None:
        self.unique_batch.record_stream(stream)
        self.slots.record_stream(stream)
        if self.value_rows is not self.slots:
            self.value_rows.record_stream(stream)
        if self.non_admitted_positions is not None:
            self.non_admitted_positions.record_stream(stream)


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
        self, device: torch.device, sequence_output: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        if sequence_output is not None and sequence_output.dtype == self.dtype:
            return sequence_output, None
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


def initialize_non_admitted(
    unique_embs: torch.Tensor,
    unique_batch: EmbeddingBatch,
    positions: torch.Tensor,
    initializer,
    admitter,
    *,
    stream: Optional[torch.cuda.Stream] = None,
) -> None:
    """Initialize each rejected unique key once, without a cache or optimizer row."""
    rejected_initializer = (
        admitter.non_admitted_initializer if admitter is not None else None
    )
    initialize = rejected_initializer or initializer
    with torch.cuda.nvtx.range("op:initializer"):
        if stream is None:
            initialize(unique_embs, unique_batch.keys, unique_batch.tids, positions)
            return

        # A later queued batch can still be consuming this initializer's
        # cuRAND state. Issue both initializations on the cache's same stream.
        consumer = torch.cuda.current_stream(unique_embs.device)
        stream.wait_stream(consumer)
        try:
            with torch.cuda.stream(stream):
                initialize(unique_embs, unique_batch.keys, unique_batch.tids, positions)
        finally:
            consumer.wait_stream(stream)


def output_from_unique(
    unique_embs: torch.Tensor,
    reverse_indices: torch.Tensor,
    output_spec: OutputSpec,
    offsets: torch.Tensor,
    pooling_weights: Optional[torch.Tensor],
    sequence_output: Optional[torch.Tensor] = None,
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
                reverse_indices,
                offsets,
                layout.pooling_mode,
                layout.total_D,
                layout.batch_size,
                layout.D_offsets,
                layout.max_D,
                pooling_weights,
                layout.feature_dims_vec4,
            )
            return output, None

        output, output_row_indices = output_spec.allocate_sequence(
            unique_embs.device, sequence_output
        )
        # The converting gather requires dense output. Explicit buffers can
        # have padding at the end of each row.
        target = (
            output
            if output.is_contiguous()
            else torch.empty_like(output, memory_format=torch.contiguous_format)
        )
        gather_embedding(unique_embs, target, reverse_indices, output_row_indices)
        if target is not output:
            output.copy_(target)
        return output, output_row_indices


def forward_placed_batch(
    prefetch_state: "PrefetchState",
    output_spec: OutputSpec,
    offsets: torch.Tensor,
    pooling_weights: Optional[torch.Tensor],
    initializer,
    admitter,
    *,
    initialization_stream: Optional[torch.cuda.Stream] = None,
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    """Read the current table rows when no embeddings were gathered early."""
    placement = prefetch_state.placement
    assert placement is not None
    reverse_indices = prefetch_state.reverse_indices
    sequence_output = prefetch_state.sequence_output
    buffers = placement.slot_owner._state.buffers
    unique_batch = placement.unique_batch
    rejected = placement.non_admitted_positions
    if output_spec.can_gather_directly(buffers.dtype, rejected):
        output, output_row_indices = output_spec.allocate_sequence(
            unique_batch.keys.device, sequence_output
        )
        with torch.cuda.nvtx.range("op:load_from_flat"):
            buffers.gather_emb_by_entry(
                placement.value_rows,
                unique_batch.tids,
                reverse_indices,
                output,
                output_row_indices,
            )
        return output, output_row_indices

    with torch.cuda.nvtx.range("op:load_from_flat"):
        unique_embs = buffers.load_to_padded(
            placement.value_rows, unique_batch.tids, copy_mode=CopyMode.EMBEDDING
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
    return output_from_unique(
        unique_embs,
        reverse_indices,
        output_spec,
        offsets,
        pooling_weights,
        sequence_output,
    )
