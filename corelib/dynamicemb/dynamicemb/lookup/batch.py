# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0
"""Per-key data before and after deduplication and placement."""

from dataclasses import dataclass
from typing import TYPE_CHECKING, Optional, Union

import torch

if TYPE_CHECKING:
    from dynamicemb.key_value_table import DynamicEmbCache, DynamicEmbStorage


@dataclass(frozen=True)
class EmbeddingBatch:
    """Aligned entries. Raw inputs can use table offsets in place of tids.

    Frequencies are batch increments. Embeddings are optional, e.g. sequence
    gather can read the table directly. A device count describes a valid prefix
    of a capacity-sized buffer. Exact-sized inputs leave it unset.
    """

    keys: torch.Tensor
    tids: Optional[torch.Tensor] = None
    frequencies: Optional[torch.Tensor] = None
    customized_scores: Optional[torch.Tensor] = None
    embs: Optional[torch.Tensor] = None
    num_valid: Optional[torch.Tensor] = None

    def record_stream(self, stream: torch.cuda.Stream) -> None:
        for tensor in (
            self.keys,
            self.tids,
            self.frequencies,
            self.customized_scores,
            self.embs,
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
            and unique_batch.embs is None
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
