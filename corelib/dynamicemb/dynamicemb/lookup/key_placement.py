# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0

"""Place a unique batch in storage and cache under the same table gate."""

from __future__ import annotations

from typing import NamedTuple, Optional, Tuple

import torch
from dynamicemb.dynamicemb_config import EvictedItemMode
from dynamicemb.key_value_table import CacheMetrics, DynamicEmbCache, DynamicEmbStorage
from dynamicemb.lookup.admission import AdmissionPlan
from dynamicemb.lookup.embedding_batch import EmbeddingBatch
from dynamicemb.lookup.initialization import InitializationPlan
from dynamicemb.score.args import ScoreArg
from dynamicemb.state.evicted_items import _append_evicted
from dynamicemb.state.exchange import CacheRefill
from dynamicemb_extensions import (
    ScorePolicy,
    cache_key_placement,
    compact_placement_results,
    new_placement_counts,
    storage_key_placement,
)


class CacheVictims(NamedTuple):
    keys: torch.Tensor
    slots: torch.Tensor
    table_ids: torch.Tensor


class PlacementResult(NamedTuple):
    """Compacted work for this batch. Victim slots still contain their old values."""

    cache_slots: torch.Tensor
    non_admitted_positions: Optional[torch.Tensor]
    refill: CacheRefill
    victims: CacheVictims
    initialization: Optional[InitializationPlan]
    ready_slots: torch.Tensor
    refill_slots: torch.Tensor
    has_readmitted_hits: bool
    victim_buffers: Optional[Tuple[torch.Tensor, torch.Tensor]]
    num_eviction_requests: int
    num_failed_evictions: int

    def record_changes(
        self, storage: DynamicEmbStorage, cache: DynamicEmbCache, key_dtype: torch.dtype
    ) -> None:
        """Publish bookkeeping only after value submission succeeds, including all-hit batches."""
        if self.initialization is not None or self.has_readmitted_hits:
            storage.key_index_map.invalidate_occupancy()
        if self.victim_buffers is not None and self.num_eviction_requests > self.num_failed_evictions:
            keys, tids = _retained_victims(
                self.victim_buffers, key_dtype, self.num_eviction_requests, self.num_failed_evictions
            )
            _append_evicted(storage._state, keys, tids, torch.tensor(keys.numel()))
        if cache._record_cache_metrics:
            num_unique = self.cache_slots.numel()
            num_inserted = self.refill.storage_rows.numel()
            rejected = self.non_admitted_positions
            num_rejected = rejected.numel() if rejected is not None else 0
            cache.record_metrics(
                CacheMetrics(
                    num_unique=num_unique,
                    num_hits=num_unique - num_inserted - num_rejected,
                    num_inserted=num_inserted,
                    num_evicted=self.victims.slots.numel(),
                )
            )


def _retained_victims(buffers, key_dtype, num_eviction_requests, num_failed_evictions):
    keys, tids = (buf[:num_eviction_requests] for buf in buffers)
    if num_failed_evictions:
        # Failed evictions have no victim and carry table ID -1.
        victim_positions = torch.nonzero_static(
            tids >= 0, size=num_eviction_requests - num_failed_evictions
        ).flatten()
        keys, tids = keys[victim_positions], tids[victim_positions]
    return keys.view(key_dtype), tids


def place_inclusive_keys(
    unique_batch: EmbeddingBatch,
    cache: DynamicEmbCache,
    storage: DynamicEmbStorage,
    admission_plan: AdmissionPlan,
    score_arg: ScoreArg,
    *,
    has_admitter: bool,
    prepare_gather: bool,
) -> PlacementResult:
    """Publish storage keys, pin cache slots and compact work under the table gate."""
    keys, tids = unique_batch.keys, unique_batch.tids
    assert tids is not None
    frequency_admission = admission_plan.frequency_admission
    score_values, score_policy = storage.key_index_map._parse_score(score_arg)
    # Frequency-based policies share their score input with the counter.
    counter_increments = (
        admission_plan.effective_frequencies
        if frequency_admission is not None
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
            frequency_admission,
            counter_increments,
            admission_plan.mask,
            work_counts,
            retained=victim_buffers,
            allow_eviction=not storage._state.no_eviction,
        )
    with torch.cuda.nvtx.range("op:cache_key_placement"):
        cache_placement = cache_key_placement(
            cache.key_table, keys, tids, status, rows, work_counts
        )
    with torch.cuda.nvtx.range("op:wait_placement_counts"):
        cache_placement.synchronize()
    with torch.cuda.nvtx.range("op:compact_placement_results"):
        (
            cache_slots,
            (miss_read_rows, miss_slots, miss_tids),
            (victim_keys, victim_slots, victim_tids),
            (init_slots, init_keys, init_tids),
            non_admitted_positions,
            (ready_slots, refill_slots),
            has_readmitted_hits,
            num_cache_refusals,
            num_eviction_requests,
            num_failed_evictions,
        ) = compact_placement_results(
            cache_placement,
            has_admitter or cache._record_cache_metrics,
            prepare_gather,
        )
    del cache_placement
    if num_cache_refusals:
        raise RuntimeError(
            f"The cache could not place {num_cache_refusals} keys of this batch. "
            "All candidate slots are pinned or reserved. Training must stop "
            "because storage placement has already run."
        )

    # Fresh inserts have a -1 source row and need no backing read.
    num_fresh = init_slots.numel()
    num_reads = miss_read_rows.numel() - num_fresh
    return PlacementResult(
        cache_slots=cache_slots,
        non_admitted_positions=non_admitted_positions if non_admitted_positions.numel() else None,
        refill=CacheRefill(miss_read_rows, miss_slots, miss_tids, num_reads),
        victims=CacheVictims(victim_keys, victim_slots, victim_tids),
        initialization=InitializationPlan(init_keys, init_tids, init_slots) if num_fresh else None,
        ready_slots=ready_slots,
        refill_slots=refill_slots,
        has_readmitted_hits=has_readmitted_hits,
        victim_buffers=victim_buffers,
        num_eviction_requests=num_eviction_requests,
        num_failed_evictions=num_failed_evictions,
    )
