# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0
"""Batch-owned tensors and completion event transferred to forward."""

from dataclasses import dataclass
from typing import Callable, ContextManager, Optional, Union

import torch
from dynamicemb.key_value_table import Cache, Storage
from dynamicemb.state.storage_layout import StorageLayout
from dynamicemb.state.table_execution import TableExecution


@dataclass
class SequencePrefetch:
    """Fill one output row per input key from cache slots during inline prefetch.

    After gathering hits or freshly initialized rows, ``pending_rows`` gives
    forward the remaining slots.
    Negative entries mark completed rows. With ``None``, forward gathers every row.
    """

    output: torch.Tensor
    reverse_indices: Optional[torch.Tensor] = None
    pending_rows: Optional[torch.Tensor] = None


@dataclass
class PrefetchState:
    unique_keys: torch.Tensor
    reverse_indices: torch.Tensor
    unique_table_ids: torch.Tensor
    lfu_accumulated_frequency: torch.Tensor
    table_num: int
    emb_dtype: torch.dtype
    storage_layout: StorageLayout
    # The table whose hash slots ``slot_indices`` are: the cache when HBM caches, else
    # the storage. Its counter pins them and its state is what they address.
    slot_owner: Union[Cache, Storage]
    slot_indices: Optional[torch.Tensor]
    # Value-buffer row per key -- what forward and backward both address values
    # with. It differs from ``slot_indices`` for a table that stores a row per
    # key (a storage): rows are handed out densely while slots come from the
    # key's hash, and the key map of a table that never evicts is deliberately
    # larger than its value buffer, so indexing values by slot would read past the
    # end of it. A cache points this at the slot tensor itself rather than leaving it unset, so a
    # consumer never has to ask which of the two it is holding. Anything indexed
    # by hash slot (the ref counter) uses ``slot_indices``.
    value_row_indices: Optional[torch.Tensor] = None
    non_admitted_positions: Optional[torch.Tensor] = None
    # One int64 per unique key, for tables that take a score per key.
    unique_scores: Optional[torch.Tensor] = None
    # The key_map_generation (rehash count) of the table state the slots were found in: a later
    # prefetch may expand it before this batch's backward runs.
    key_map_generation: int = 0
    table_gate: Optional[Callable[[], ContextManager]] = None
    # Optional output destination. Only inline prefetch can have filled rows.
    # With no pending-row mask, forward reads every value from its current slot.
    sequence_output: Optional[torch.Tensor] = None
    sequence_pending_rows: Optional[torch.Tensor] = None

    # Explicit placement can finish its value transfer on a different stream.
    placement_ready: Optional[torch.cuda.Event] = None

    execution: Optional[TableExecution] = None

    def wait_on(self, stream: torch.cuda.Stream) -> None:
        if self.placement_ready is not None:
            stream.wait_event(self.placement_ready)

    def record_stream(self, stream: torch.cuda.Stream) -> None:
        """Marks the per-batch tensors used on ``stream``: a prefetch pipeline
        makes them on its own stream, and the forward that takes them and its
        backward read them on another, past the point where the caching
        allocator would otherwise hand their blocks to the next prefetch."""
        for tensor in (
            self.unique_keys,
            self.reverse_indices,
            self.unique_table_ids,
            self.lfu_accumulated_frequency,
            self.slot_indices,
            self.value_row_indices,
            self.non_admitted_positions,
            self.unique_scores,
            self.sequence_output,
            self.sequence_pending_rows,
        ):
            if tensor is not None:
                tensor.record_stream(stream)
