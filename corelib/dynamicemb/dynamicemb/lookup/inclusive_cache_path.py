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

from typing import NamedTuple, Optional

import torch
from dynamicemb.key_value_table import DynamicEmbCache, DynamicEmbStorage
from dynamicemb.lookup.admission import prepare_admission
from dynamicemb.lookup.embedding_batch import EmbeddingBatch
from dynamicemb.lookup.key_placement import PlacementResult, place_inclusive_keys
from dynamicemb.lookup.prefetch_executor import PrefetchExecutor
from dynamicemb.score.args import get_placement_score_arg
from dynamicemb.state.exchange import CacheWriteback, ExchangePlan
from dynamicemb.state.key_index_ops import resolve_writeback_rows
from dynamicemb.types import CopyMode, MultiTableAdmitter


class CachePrefetchResult(NamedTuple):
    cache_slots: torch.Tensor
    non_admitted_positions: Optional[torch.Tensor]


def prefetch_inclusive_cache_path(
    unique_batch: EmbeddingBatch,
    cache: DynamicEmbCache,
    storage: DynamicEmbStorage,
    admitter: Optional[MultiTableAdmitter],
    executor: PrefetchExecutor,
    *,
    table_score: int,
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
            prepare_gather=False,
        )

    non_admitted_positions = placement.non_admitted_positions
    if placement.refill.storage_rows.numel():
        with torch.cuda.nvtx.range("inclusive_value_exchange"):
            exchange = _prepare_exchange(placement, cache, storage)
            executor.submit(
                exchange=exchange,
                initialization=placement.initialization,
            )

    placement.record_changes(storage, cache, keys.dtype)
    return CachePrefetchResult(placement.cache_slots, non_admitted_positions)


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
