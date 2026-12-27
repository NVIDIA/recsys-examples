# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0

"""Place a unique batch in storage and cache under the same table gate."""

from __future__ import annotations

from typing import TYPE_CHECKING, NamedTuple, Optional, Tuple

import torch
from dynamicemb.dynamicemb_config import EvictedItemMode
from dynamicemb.score.args import ScoreArg
from dynamicemb.state.evicted_items import _append_evicted
from dynamicemb.state.table_state import DynamicEmbTableState
from dynamicemb_extensions import (
    CachePlacement,
    ScorePolicy,
    cache_key_placement,
    new_placement_counts,
    storage_key_placement,
)

if TYPE_CHECKING:
    from dynamicemb.embedding_admission import FrequencyAdmission
    from dynamicemb.key_value_table import DynamicEmbCache, DynamicEmbStorage


class StoragePlacement(NamedTuple):
    """Per-key results and GPU counts shared with the cache placement."""

    status: torch.Tensor
    rows: torch.Tensor
    work_counts: torch.Tensor
    victim_buffers: Optional[Tuple[torch.Tensor, torch.Tensor]]

    def record_changes(
        self,
        storage: DynamicEmbTableState,
        key_dtype: torch.dtype,
        *,
        has_new_keys: bool,
        num_eviction_requests: int,
        num_failed_evictions: int,
    ) -> None:
        """Update occupancy and retain only successful storage replacements."""
        if has_new_keys:
            storage.key_index_map.invalidate_occupancy()
        if self.victim_buffers is None or num_eviction_requests <= num_failed_evictions:
            return
        # A cache victim without a writeback row may never have entered storage.
        evicted_keys, evicted_tids = _retained_victims(
            self.victim_buffers, key_dtype, num_eviction_requests, num_failed_evictions
        )
        _append_evicted(storage, evicted_keys, evicted_tids, torch.tensor(evicted_keys.numel()))


def _retained_victims(buffers, key_dtype, num_eviction_requests, num_failed_evictions):
    keys, tids = (buf[:num_eviction_requests] for buf in buffers)
    if num_failed_evictions:
        # Failed evictions have no victim and carry table ID -1.
        victim_positions = torch.nonzero_static(
            tids >= 0, size=num_eviction_requests - num_failed_evictions
        ).flatten()
        keys, tids = keys[victim_positions], tids[victim_positions]
    return keys.view(key_dtype), tids


def place_storage_keys(
    storage: DynamicEmbStorage,
    keys: torch.Tensor,
    tids: torch.Tensor,
    score_arg: ScoreArg,
    *,
    frequency_admission: Optional[FrequencyAdmission],
    frequencies: Optional[torch.Tensor],
    admission_mask: Optional[torch.Tensor],
) -> StoragePlacement:
    """Update scores and admission counters, then publish admitted keys and their rows."""
    score_values, score_policy = storage.key_index_map._parse_score(score_arg)
    counter = None
    if frequency_admission is not None:
        counter = frequency_admission.counter.key_table, frequency_admission.threshold
    # Frequency-based policies share their score input with the counter.
    counter_increments = (
        frequencies
        if counter is not None
        and score_policy not in (ScorePolicy.ACCUMULATE, ScorePolicy.LRU_LFU)
        else None
    )
    retain = EvictedItemMode.RETAIN_KEY in storage._state.evicted_item_mode
    with torch.cuda.nvtx.range("op:storage_key_placement"):
        work_counts = new_placement_counts(tids, retain)
        victim_buffers = (torch.empty_like(tids), torch.empty_like(tids)) if retain else None
        status, _, rows = storage_key_placement(
            storage.key_table,
            keys,
            tids,
            score_values,
            score_policy,
            counter,
            counter_increments,
            admission_mask,
            work_counts,
            retained=victim_buffers,
            allow_eviction=not storage._state.no_eviction,
        )
        if frequency_admission is not None:
            frequency_admission.counter.invalidate_occupancy()
    return StoragePlacement(status, rows, work_counts, victim_buffers)


def place_cache_keys(
    cache: DynamicEmbCache,
    keys: torch.Tensor,
    tids: torch.Tensor,
    storage: StoragePlacement,
) -> CachePlacement:
    """Publish and pin cache slots. The caller waits for counts before compaction."""
    with torch.cuda.nvtx.range("op:cache_key_placement"):
        return cache_key_placement(
            cache.key_table,
            keys,
            tids,
            storage.status,
            storage.rows,
            cache.key_index_map.nearly_full(),
            storage.work_counts,
        )
