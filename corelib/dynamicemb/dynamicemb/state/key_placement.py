# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0

"""Place a unique batch in storage and cache under the same table gate."""

from typing import Callable, NamedTuple, Optional, Tuple

import torch
from dynamicemb.dynamicemb_config import EvictedItemMode
from dynamicemb.score.args import ScoreArg
from dynamicemb.scored_hashtable import LinearBucketTable
from dynamicemb.state.evicted_items import _append_evicted
from dynamicemb.state.table_state import DynamicEmbTableState
from dynamicemb_extensions import (
    CachePlacement,
    EvictionPolicy,
    ScorePolicy,
    cache_key_placement,
    new_placement_counts,
    storage_key_placement,
)


def _table_layout(key_map):
    return (
        key_map.table_storage_,
        key_map.table_bucket_offsets_,
        key_map.bucket_capacity_,
        key_map.num_scores_,
        key_map.table_global_capacities_,
    )


class PlacementTable(NamedTuple):
    """Native placement metadata. Dispatch queries the load factor only if needed."""

    layout: tuple
    bucket_sizes: torch.Tensor
    get_load_factor: Callable[[], float]
    eviction_policy: Optional[EvictionPolicy]

    @classmethod
    def from_table(cls, table: LinearBucketTable):
        return cls(
            _table_layout(table),
            table.bucket_sizes,
            table.cached_load_factor,
            table.eviction_policy_,
        )


class CounterLayout(NamedTuple):
    table: LinearBucketTable
    threshold: int

    def as_native(self):
        return PlacementTable.from_table(self.table), self.threshold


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
    storage: DynamicEmbTableState,
    keys: torch.Tensor,
    tids: torch.Tensor,
    score_arg: ScoreArg,
    *,
    counter: Optional[CounterLayout],
    frequencies: Optional[torch.Tensor],
    admission_mask: Optional[torch.Tensor],
) -> StoragePlacement:
    """Update scores and admission counters, then publish admitted keys and their rows."""
    table = storage.key_index_map
    score_values, score_policy = table._parse_score(score_arg)
    # Frequency-based policies share their score input with the counter.
    counter_increments = (
        frequencies
        if counter is not None
        and score_policy not in (ScorePolicy.ACCUMULATE, ScorePolicy.LRU_LFU)
        else None
    )
    retain = EvictedItemMode.RETAIN_KEY in storage.evicted_item_mode
    with torch.cuda.nvtx.range("op:storage_key_placement"):
        work_counts = new_placement_counts(tids, retain)
        victim_buffers = (torch.empty_like(tids), torch.empty_like(tids)) if retain else None
        status, _, rows = storage_key_placement(
            keys,
            tids,
            PlacementTable.from_table(table),
            table.rows_,
            score_values,
            score_policy,
            counter.as_native() if counter is not None else None,
            counter_increments,
            admission_mask,
            table.row_counters_,
            table.row_limits_,
            work_counts,
            retained=victim_buffers,
            allow_eviction=not storage.no_eviction,
        )
        if counter is not None:
            counter.table.invalidate_occupancy()
    return StoragePlacement(status, rows, work_counts, victim_buffers)


def place_cache_keys(
    table: LinearBucketTable,
    keys: torch.Tensor,
    tids: torch.Tensor,
    storage: StoragePlacement,
) -> CachePlacement:
    """Publish and pin cache slots. The caller waits for counts before compaction."""
    layout = (
        _table_layout(table),
        table.overflow_table_storage_,
        table.overflow_bucket_capacity_,
        table.overflow_output_offsets_,
        table._ref_counter,
    )
    with torch.cuda.nvtx.range("op:cache_key_placement"):
        return cache_key_placement(
            layout,
            table.bucket_sizes,
            table.overflow_bucket_sizes,
            keys,
            tids,
            storage.status,
            storage.rows,
            table.nearly_full(),
            storage.work_counts,
        )
