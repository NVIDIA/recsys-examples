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
from dynamicemb.key_value_table import DynamicEmbCache, DynamicEmbStorage
from dynamicemb.lookup.admission import prepare_admission
from dynamicemb.lookup.embedding_batch import EmbeddingBatch
from dynamicemb.lookup.initialization import initialize_non_admitted
from dynamicemb.lookup.key_placement import PlacementResult, place_inclusive_keys
from dynamicemb.lookup.output import (
    OutputSpec,
    PrefetchedEmbeddings,
    gather_output_from_placement,
    gather_output_from_unique_embs,
)
from dynamicemb.lookup.prefetch_executor import GatherPlan, PrefetchExecutor, PrefetchStreams
from dynamicemb.score.args import get_placement_score_arg
from dynamicemb.state.exchange import CacheWriteback, ExchangePlan
from dynamicemb.state.key_index_ops import resolve_writeback_rows
from dynamicemb.types import CopyMode, MultiTableAdmitter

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

    with torch.cuda.nvtx.range("inclusive_key_placement"):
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
        placement = place_inclusive_keys(
            unique_batch, cache, storage, admission_plan, score_arg,
            has_admitter=admitter is not None,
            prepare_gather=output_spec is not None,
        )

    non_admitted_positions = placement.non_admitted_positions
    prefetched_embs = None
    if placement.refill.storage_rows.numel():
        with torch.cuda.nvtx.range("inclusive_value_exchange"):
            exchange = _prepare_exchange(placement, cache, storage)
            if output_spec is not None:
                prefetched_embs = PrefetchedEmbeddings.allocate(
                    output_spec, cache._state.buffers, non_admitted_positions,
                    placement.refill_slots, exchange.refill.num_reads,
                )
            gather = initialize_rejected = None
            if prefetched_embs is not None:
                assert (
                    prefetched_embs.output_embs is None or reverse_indices is not None
                )
                gather = GatherPlan(
                    placement.ready_slots,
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
                initialization=placement.initialization,
                gather=gather,
                initialize_rejected=initialize_rejected,
            )

    placement.record_changes(storage, cache, keys.dtype)
    return CachePrefetchResult(placement.cache_slots, non_admitted_positions, prefetched_embs)


def _prepare_exchange(
    placement: PlacementResult, cache: DynamicEmbCache, storage: DynamicEmbStorage
) -> ExchangePlan:
    """Snapshot victims before either refill or initialization reuses their slots."""
    victims = placement.victims
    values = cache._state.buffers.load_to_padded(
        victims.slots, victims.table_ids, copy_mode=CopyMode.VALUE
    )
    _, write_rows = resolve_writeback_rows(storage._state, victims.keys, victims.table_ids)
    return ExchangePlan(placement.refill, CacheWriteback(write_rows, victims.table_ids, values))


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
            streams.auxiliary_stream
            if placement.non_admitted_positions is not None
            else None
        )
        return gather_output_from_placement(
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
    return gather_output_from_unique_embs(
        unique_embs, prefetch_state, pooling_weights, output_spec
    )
