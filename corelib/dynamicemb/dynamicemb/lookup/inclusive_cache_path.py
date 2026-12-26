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

from dataclasses import dataclass
from typing import Callable, NamedTuple, Optional, Tuple

import torch
from dynamicemb.dynamicemb_config import EvictedItemMode
from dynamicemb.embedding_admission import (
    MultiTableFrequencyAdmitter,
    MultiTableKVCounter,
    MultiTableProbabilisticAdmitter,
)
from dynamicemb.initializer import MultiTableInitializer, NormalInitializer
from dynamicemb.key_value_table import (
    CacheMetrics,
    DynamicEmbCache,
    DynamicEmbStorage,
    _resolve_writeback_rows,
    _spill_gone,
)
from dynamicemb.lookup.batch import EmbeddingBatch
from dynamicemb.lookup.initialization import _initialize_rows
from dynamicemb.lookup.prefetch_state import SequencePrefetch
from dynamicemb.optimizer import AdamDynamicEmbeddingOptimizer, SGDDynamicEmbeddingOptimizer
from dynamicemb.scored_hashtable import LinearBucketTable
from dynamicemb.score.args import ScoreArg, get_find_score_arg, score_source
from dynamicemb.state.evicted_items import _append_evicted
from dynamicemb.state.exchange import ExchangeExecutor, ExchangePlan
from dynamicemb.state.key_index_ops import _find_keys, _table_layout
from dynamicemb.types import CopyMode, MultiTableAdmitter
from dynamicemb_extensions import (
    EvictionPolicy,
    EvictStrategy,
    PaddedBufferView,
    ScorePolicy,
    cache_key_placement,
    compact_placement_results,
    flagged_compact,
    new_placement_counts,
    storage_key_placement,
)


def validate_inclusive_prefetch(cache, storage, table_gate) -> None:
    """Check placement requirements before growth or admission changes a table."""
    if getattr(table_gate, "exclusive_unique", False) is not True:
        raise ValueError("Inclusive prefetch requires exclusive access to the unique batch")
    if not cache.training or not storage.training:
        raise ValueError("Inclusive prefetch requires cache and storage in training mode")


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


def _retained_victims(buffers, key_dtype, num_eviction_requests, num_failed_evictions):
    keys, tids = (buf[:num_eviction_requests] for buf in buffers)
    if num_failed_evictions:
        # Failed evictions have no victim and carry table ID -1.
        victim_positions = torch.nonzero_static(
            tids >= 0, size=num_eviction_requests - num_failed_evictions
        ).flatten()
        keys, tids = keys[victim_positions], tids[victim_positions]
    return keys.view(key_dtype), tids


class CounterLayout(NamedTuple):
    table: LinearBucketTable
    threshold: int

    def as_native(self):
        return PlacementTable.from_table(self.table), self.threshold


@dataclass(frozen=True)
class AdmissionPlan:
    """Use either a fused counter or a precomputed mask. With neither, admit all.

    Effective frequencies are batch increments except where a custom counter
    has already computed the initial LFU score for a storage miss.
    """

    counter: Optional[CounterLayout] = None
    mask: Optional[torch.Tensor] = None
    effective_frequencies: Optional[torch.Tensor] = None


def prepare_admission(backing, unique_batch: EmbeddingBatch, admitter) -> AdmissionPlan:
    frequencies = unique_batch.frequencies
    if admitter is None:
        return AdmissionPlan(effective_frequencies=frequencies)
    if (
        type(admitter) is MultiTableFrequencyAdmitter
        and type(admitter._counter) is MultiTableKVCounter
        and isinstance(admitter._counter.table_, LinearBucketTable)
    ):
        counter = CounterLayout(admitter._counter.table_, admitter._threshold)
        return AdmissionPlan(counter=counter, effective_frequencies=frequencies)
    if type(admitter) is MultiTableProbabilisticAdmitter:
        mask = admitter.admit(unique_batch.keys, unique_batch.tids, frequencies)
        return AdmissionPlan(mask=mask, effective_frequencies=frequencies)

    return _custom_admission(backing, unique_batch, admitter)


def _custom_admission(backing, unique_batch: EmbeddingBatch, admitter) -> AdmissionPlan:
    """Run the public admitter once on exactly the storage misses, including cache hits."""
    frequencies = unique_batch.frequencies
    # Only placement updates hit scores. The same gate covers both probes.
    storage_hits = _find_keys(
        backing,
        unique_batch.keys,
        unique_batch.tids,
        const_lookup=True,
        compact_missing=False,
    )[5]
    uses_lfu = backing.evict_strategy == EvictStrategy.KLfu
    if uses_lfu and frequencies is None:
        frequencies = torch.ones_like(unique_batch.tids)
    # A const lookup has no score input to compact. Collect the batch counts
    # alongside the missing keys so the admitter can overwrite its private copy.
    (
        num_misses,
        miss_positions,
        (miss_keys, miss_tids, miss_frequencies),
    ) = flagged_compact(
        ~storage_hits, [unique_batch.keys, unique_batch.tids, frequencies]
    )
    if not num_misses:
        return AdmissionPlan(effective_frequencies=frequencies)

    miss_decisions = admitter.admit(miss_keys, miss_tids, miss_frequencies)
    if num_misses == unique_batch.keys.numel():
        # Stable compaction kept the original order.
        return AdmissionPlan(
            mask=miss_decisions.contiguous(),
            effective_frequencies=miss_frequencies if uses_lfu else frequencies,
        )
    # Reuse the hit mask. Hits bypass admission and keep their true bits.
    admission_mask = storage_hits
    admission_mask[miss_positions] = miss_decisions
    if uses_lfu:
        assert frequencies is not None
        frequencies = frequencies.index_copy(0, miss_positions, miss_frequencies)
    return AdmissionPlan(mask=admission_mask, effective_frequencies=frequencies)


def prepare_placement_score(
    backing, unique_batch: EmbeddingBatch, admission_plan: AdmissionPlan
) -> ScoreArg:
    """Choose how to update hits and obtain the initial score for new keys.

    Placement always assigns the initial score, even for ACCUMULATE. A new
    LFU key starts with its admission total when available, otherwise its
    batch frequency. FLAG preserves hits and sets new slots to one.
    """
    if backing.score_policy.policy == ScorePolicy.FLAG:
        return ScoreArg(name=backing.score_policy.name, policy=ScorePolicy.FLAG)
    score_input = score_source(
        backing.evict_strategy,
        admission_plan.effective_frequencies,
        unique_batch.customized_scores,
    )
    return get_find_score_arg(
        backing, unique_batch.keys.numel(), unique_batch.keys.device, score_input
    )


def prefetch_inclusive_cache_path(
    cache: DynamicEmbCache,
    storage: DynamicEmbStorage,
    unique_batch: EmbeddingBatch,
    padded_view: PaddedBufferView,
    emb_dtype: torch.dtype,
    initializer: MultiTableInitializer,
    admitter: Optional[MultiTableAdmitter],
    sequence: Optional[SequencePrefetch] = None,
    *,
    read_ahead: bool = False,
    refill_stream=None,
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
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
        return torch.empty(0, dtype=torch.int64, device=keys.device), None

    storage_state = storage._state
    storage_map = storage_state.key_index_map
    cache_map = cache._state.key_index_map
    cache_layout = (
        _table_layout(cache_map),
        cache_map.overflow_table_storage_,
        cache_map.overflow_bucket_capacity_,
        cache_map.overflow_output_offsets_,
        cache_map._ref_counter,
    )
    admission_plan = prepare_admission(storage_state, unique_batch, admitter)
    score_arg = prepare_placement_score(storage_state, unique_batch, admission_plan)
    score_values, score_policy = storage_map._parse_score(score_arg)
    counter_layout = admission_plan.counter
    # Both frequency-based policies share the input with the counter.
    counter_increments = (
        admission_plan.effective_frequencies
        if counter_layout is not None
        and score_policy not in (ScorePolicy.ACCUMULATE, ScorePolicy.LRU_LFU)
        else None
    )
    retain_evicted_keys = EvictedItemMode.RETAIN_KEY in storage_state.evicted_item_mode
    with torch.cuda.nvtx.range("op:storage_key_placement"):
        work_counts = new_placement_counts(tids, retain_evicted_keys)
        victim_buffers = (
            (torch.empty_like(tids), torch.empty_like(tids))
            if retain_evicted_keys
            else None
        )
        storage_status, storage_slots, storage_rows = storage_key_placement(
            keys,
            tids,
            PlacementTable.from_table(storage_map),
            storage_map.rows_,
            score_values,
            score_policy,
            counter_layout.as_native() if counter_layout is not None else None,
            counter_increments,
            admission_plan.mask,
            storage_map.row_counters_,
            storage_map.row_limits_,
            work_counts,
            retained=victim_buffers,
            allow_eviction=not storage_state.no_eviction,
        )
        if counter_layout is not None:
            counter_layout.table.invalidate_occupancy()
        del storage_slots

    with torch.cuda.nvtx.range("op:cache_key_placement"):
        cache_placement = cache_key_placement(
            cache_layout,
            cache_map.bucket_sizes,
            cache_map.overflow_bucket_sizes,
            keys,
            tids,
            storage_status,
            storage_rows,
            cache_map.nearly_full(),
            work_counts,
        )

    # Decide how to fill the rows while the placement counts travel to the CPU.
    buffers = cache._state.buffers
    init_in_place = (
        buffers._inplace_fresh
        and buffers.dtype == emb_dtype == torch.float32
        and type(initializer) is NormalInitializer
        and type(cache._state.optimizer) in (SGDDynamicEmbeddingOptimizer, AdamDynamicEmbeddingOptimizer)
    )
    prefill_sequence = (
        sequence is not None
        and admitter is None
        and sequence.output.dtype == buffers.dtype
    )
    with torch.cuda.nvtx.range("op:wait_placement_counts"):
        cache_placement.synchronize()
    with torch.cuda.nvtx.range("op:compact_placement_results"):
        (
            cache_slots,
            (miss_read_rows, miss_slots, miss_tids),
            (victim_keys, victim_slots, victim_tids),
            (init_indices, init_keys, init_tids),
            non_admitted_positions,
            (ready_slots, pending_slots),
            has_readmitted_hits,
            num_cache_refusals,
            num_eviction_requests,
            num_failed_evictions,
        ) = compact_placement_results(
            cache_placement,
            admitter is not None or cache._record_cache_metrics,
            init_in_place,
            prefill_sequence,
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
    num_fresh = init_indices.numel()
    if num_cache_inserts:
        initialize = None
        if num_fresh:

            def initialize_rows(pdl=False):
                with torch.cuda.nvtx.range("op:initialize_cache_rows"):
                    # In-place initialization indexes the unique inputs. Padded
                    # initialization gets their keys, table IDs and cache slots.
                    if init_in_place:
                        init_positions = init_indices
                        initializer.initialize_cache_rows(
                            buffers, init_positions, cache_slots, tids, pdl
                        )
                        return
                    init_slots = init_indices
                    initialized_rows = _initialize_rows(
                        cache._state,
                        initializer,
                        init_keys,
                        init_tids,
                        padded_view,
                        emb_dtype,
                    )
                    buffers.store_from_padded(
                        init_slots, init_tids, initialized_rows.values
                    )

            initialize = initialize_rows

        sequence_args = None
        if prefill_sequence:
            sequence_args = (
                ready_slots,
                tids,
                sequence.reverse_indices,
                sequence.output,
            )
        # Snapshot the old owner before either initialization or refill can
        # reuse its slot. Only the resolved row transfers may leave the gate.
        victim_values = buffers.load_to_padded(
            victim_slots, victim_tids, copy_mode=CopyMode.VALUE
        )
        in_storage, write_rows = _resolve_writeback_rows(
            storage_state, victim_keys, victim_tids
        )
        exchange_plan = ExchangePlan(
            read_rows=miss_read_rows,
            slots=miss_slots,
            tids=miss_tids,
            # Fresh inserts have a -1 source row and need no backing read.
            num_backing_reads=num_cache_inserts - num_fresh,
            write_rows=write_rows,
            write_tids=victim_tids,
            write_values=victim_values,
            initialize=initialize,
            init_in_place=init_in_place,
            sequence=sequence_args,
        )
        ExchangeExecutor(buffers).submit(
            storage_state.buffers,
            exchange_plan,
            read_ahead=read_ahead,
            refill_stream=refill_stream,
        )
        if retain_evicted_keys and num_cache_victims:
            num_present = int(in_storage.sum())
            if num_present < num_cache_victims:
                _spill_gone(
                    storage_state,
                    None,
                    victim_keys,
                    victim_tids,
                    victim_values,
                    in_storage,
                    num_present,
                )
        if sequence_args is not None:
            sequence.pending_slots = pending_slots

    # Cache owns the full value until eviction or flush. A readmitted cache
    # hit already has its trained embedding and optimizer state in its slot.
    if num_fresh or has_readmitted_hits:
        storage_map.invalidate_occupancy()
    if retain_evicted_keys and num_eviction_requests > num_failed_evictions:
        # Cache writeback may report the same victim. pop_evicted_keys
        # deduplicates the retained keys for each table.
        evicted_keys, evicted_tids = _retained_victims(
            victim_buffers, keys.dtype, num_eviction_requests, num_failed_evictions
        )
        _append_evicted(
            storage_state,
            evicted_keys,
            evicted_tids,
            torch.tensor(evicted_keys.numel()),
        )
    if cache._record_cache_metrics:
        num_non_admitted = non_admitted_positions.numel()
        cache.record_metrics(
            CacheMetrics(
                num_unique=keys.numel(),
                num_hits=keys.numel() - num_cache_inserts - num_non_admitted,
                num_inserted=num_cache_inserts,
                num_evicted=num_cache_victims,
            )
        )
    cache_map.record_cache_insert(num_cache_inserts, num_cache_victims)
    if admitter is None or not non_admitted_positions.numel():
        non_admitted_positions = None
    return cache_slots, non_admitted_positions
