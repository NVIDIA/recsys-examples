# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

"""Inclusive cache prefetch with a single backing storage tier."""

from functools import partial
from typing import TYPE_CHECKING, NamedTuple, Optional, Tuple

import torch
from dynamicemb.key_value_table import (
    CacheMetrics,
    DynamicEmbCache,
    DynamicEmbStorage,
    _resolve_writeback_rows,
)
from dynamicemb.lookup.admission import prepare_admission
from dynamicemb.lookup.embedding_batch import (
    EmbeddingBatch,
    OutputSpec,
    PrefetchedEmbeddings,
    forward_placed_batch,
    initialize_non_admitted,
    output_from_unique,
)
from dynamicemb.lookup.prefetch_executor import (
    GatherPlan,
    InitializationPlan,
    PrefetchExecutor,
    PrefetchStreams,
)
from dynamicemb.score.args import get_placement_score_arg
from dynamicemb.state.exchange import CacheRefill, CacheWriteback, ExchangePlan
from dynamicemb.state.key_placement import place_cache_keys, place_storage_keys
from dynamicemb.types import CopyMode, MultiTableAdmitter
from dynamicemb_extensions import compact_placement_results

if TYPE_CHECKING:
    from dynamicemb.lookup.prefetch import PrefetchState


class CachePrefetchResult(NamedTuple):
    cache_slots: torch.Tensor
    non_admitted_positions: Optional[torch.Tensor]
    prefetched_embs: Optional[PrefetchedEmbeddings] = None


def prefetch_inclusive_cache_path(
    unique_batch: EmbeddingBatch,
    cache: DynamicEmbCache,
    storage: DynamicEmbStorage,
    admitter: Optional[MultiTableAdmitter],
    executor: PrefetchExecutor,
    *,
    table_score: int,
    output_spec: Optional[OutputSpec] = None,
    reverse_indices: Optional[torch.Tensor] = None,
) -> CachePrefetchResult:
    """Place this unique batch while its caller holds the table access gate.

    Storage lookup protects batch hits and new placements from eviction until
    every admitted miss has had a chance to claim a slot. A cache refusal
    terminates training because storage keys precede their value writes.
    Cache placement publishes and pins the new keys under the same gate. Their
    slots still hold the victim values until exchange. A failure during value
    movement is fatal for this table instance.
    """
    keys, tids = unique_batch.keys, unique_batch.tids
    if unique_batch.num_valid is not None or tids is None:
        raise ValueError("inclusive prefetch expects exact-sized unique keys with tids")
    if keys.numel() == 0:
        return CachePrefetchResult(torch.empty(0, dtype=torch.int64, device=keys.device), None)

    storage_state = storage._state
    admission_plan = prepare_admission(storage_state, unique_batch, admitter)
    score_arg = get_placement_score_arg(
        storage_state,
        keys.numel(),
        keys.device,
        effective_frequencies=admission_plan.effective_frequencies,
        customized_scores=unique_batch.customized_scores,
        table_score=table_score,
    )
    storage_placement = place_storage_keys(
        storage,
        keys,
        tids,
        score_arg,
        frequency_admission=admission_plan.frequency_admission,
        frequencies=admission_plan.effective_frequencies,
        admission_mask=admission_plan.mask,
    )
    cache_placement = place_cache_keys(cache, keys, tids, storage_placement)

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
            admitter is not None or cache._record_cache_metrics,
            output_spec is not None,
        )
    del cache_placement
    if num_cache_refusals:
        raise RuntimeError(
            f"The cache could not place {num_cache_refusals} keys of this batch. "
            "All candidate slots are pinned or reserved. Training must stop "
            "because storage placement has already run."
        )
    num_cache_victims = victim_slots.numel()
    num_cache_inserts = miss_read_rows.numel()
    num_fresh = init_slots.numel()
    num_non_admitted = non_admitted_positions.numel()
    if not num_non_admitted:
        non_admitted_positions = None
    prefetched_embs = None
    if num_cache_inserts:
        # Snapshot old values before either refill or initialization reuses the slots.
        victim_values = cache._state.buffers.load_to_padded(
            victim_slots, victim_tids, copy_mode=CopyMode.VALUE
        )
        _, write_rows = _resolve_writeback_rows(
            storage_state, victim_keys, victim_tids
        )
        exchange = ExchangePlan(
            refill=CacheRefill(
                storage_rows=miss_read_rows,
                cache_slots=miss_slots,
                table_ids=miss_tids,
                # Fresh inserts have a -1 source row and need no backing read.
                num_reads=num_cache_inserts - num_fresh,
            ),
            writeback=CacheWriteback(write_rows, victim_tids, victim_values),
        )
        initialization = (
            InitializationPlan(init_keys, init_tids, init_slots) if num_fresh else None
        )
        if output_spec is not None:
            prefetched_embs = PrefetchedEmbeddings.allocate(
                output_spec, cache._state.buffers, non_admitted_positions,
                refill_slots, exchange.refill.num_reads,
            )
        gather = initialize_rejected = None
        if prefetched_embs is not None:
            assert (
                prefetched_embs.output_embs is None or reverse_indices is not None
            )
            gather = GatherPlan(
                ready_slots,
                tids,
                reverse_indices if prefetched_embs.output_embs is not None else None,
                prefetched_embs.destination,
            )
            if non_admitted_positions is not None:
                initialize_rejected = partial(
                    initialize_non_admitted,
                    prefetched_embs.unique_embs,
                    unique_batch,
                    non_admitted_positions,
                    executor.initializer,
                    admitter,
                )
        executor.submit(
            exchange=exchange,
            initialization=initialization,
            gather=gather,
            initialize_rejected=initialize_rejected,
        )

    # Readmitted hits already have trained values in cache. They still add storage keys.
    storage_placement.record_changes(
        storage_state,
        keys.dtype,
        has_new_keys=num_fresh > 0 or has_readmitted_hits,
        num_eviction_requests=num_eviction_requests,
        num_failed_evictions=num_failed_evictions,
    )
    if cache._record_cache_metrics:
        cache.record_metrics(
            CacheMetrics(
                num_unique=keys.numel(),
                num_hits=keys.numel() - num_cache_inserts - num_non_admitted,
                num_inserted=num_cache_inserts,
                num_evicted=num_cache_victims,
            )
        )
    cache.key_index_map.record_cache_insert(num_cache_inserts, num_cache_victims)
    return CachePrefetchResult(cache_slots, non_admitted_positions, prefetched_embs)


def forward_inclusive_cache_path(
    prefetch_state: "PrefetchState",
    pooling_weights: Optional[torch.Tensor],
    output_spec: OutputSpec,
    initializer,
    admitter,
    streams: PrefetchStreams,
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    """Finish backing reads into the same destination used for ready rows."""
    placement = prefetch_state.placement
    assert placement is not None
    buffers = placement.slot_owner._state.buffers
    prefetched_embs = prefetch_state.prefetched_embs
    if prefetched_embs is None:
        initialization_stream = (
            streams.auxiliary(buffers.device)
            if placement.non_admitted_positions is not None
            else None
        )
        return forward_placed_batch(
            prefetch_state,
            pooling_weights,
            output_spec,
            initializer,
            admitter,
            initialization_stream=initialization_stream,
        )

    output_embs, unique_embs, pending_slots = prefetched_embs
    if pending_slots is not None:
        with torch.cuda.nvtx.range("op:load_from_flat"):
            buffers.gather_emb_by_entry(
                pending_slots,
                prefetch_state.unique_batch.tids,
                prefetch_state.reverse_indices if output_embs is not None else None,
                prefetched_embs.destination,
            )
    if output_embs is not None:
        return output_embs, None
    assert unique_embs is not None
    return output_from_unique(unique_embs, prefetch_state, pooling_weights, output_spec)
