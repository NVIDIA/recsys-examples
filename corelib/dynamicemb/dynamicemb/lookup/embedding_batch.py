# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0
"""Inputs and table locations for one embedding lookup."""

from dataclasses import dataclass
from typing import TYPE_CHECKING, Optional, Union

import torch
from dynamicemb.state.key_index_ops import _find_keys

if TYPE_CHECKING:
    from dynamicemb.key_value_table import DynamicEmbCache, DynamicEmbStorage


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

    def prepare_for_backward(self) -> "EmbeddingBatch":
        """Keep the keys and table IDs without retaining forward-only scores."""
        if self.frequencies is None and self.customized_scores is None:
            return self
        return EmbeddingBatch(self.keys, self.tids, num_valid=self.num_valid)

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

    slot_owner: Union["DynamicEmbCache", "DynamicEmbStorage"]
    slots: torch.Tensor
    value_rows: torch.Tensor
    non_admitted_positions: Optional[torch.Tensor] = None
    key_map_generation: int = 0

    def release_pins(self, unique_batch: EmbeddingBatch) -> None:
        """Release slots on the current stream, under the table gate for direct HBM."""
        state = self.slot_owner._state
        if self.key_map_generation != state.key_map_generation:
            # Rehash moves slots but indirect value rows stay put. A rejected
            # key stays unpinned even if a later batch has since admitted it.
            assert state.key_index_map.use_rows_, "Pinned rehash needs indirect rows"
            slots = _find_keys(
                state,
                unique_batch.keys,
                unique_batch.tids,
                update_scores=False,
                return_slots=True,
                compact_missing=False,
            )[-1]
            self.slots = torch.where(self.slots >= 0, slots, self.slots)
            self.key_map_generation = state.key_map_generation
        self.slot_owner.decrement_counter(self.slots, unique_batch.tids)

    def prepare_for_backward(self) -> "BatchPlacement":
        """Keep slot and row mappings without retaining rejected positions."""
        if self.non_admitted_positions is None:
            return self
        return BatchPlacement(
            self.slot_owner,
            self.slots,
            self.value_rows,
            key_map_generation=self.key_map_generation,
        )

    def record_stream(self, stream: torch.cuda.Stream) -> None:
        self.slots.record_stream(stream)
        if self.value_rows is not self.slots:
            self.value_rows.record_stream(stream)
        if self.non_admitted_positions is not None:
            self.non_admitted_positions.record_stream(stream)
