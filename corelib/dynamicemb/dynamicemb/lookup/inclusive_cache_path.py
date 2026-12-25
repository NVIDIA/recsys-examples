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
    """Native placement metadata. Dispatch queries the load only if needed."""

    layout: tuple
    bucket_sizes: torch.Tensor
    sample_load: Callable[[], float]
    eviction_policy: Optional[EvictionPolicy]

    @classmethod
    def from_table(cls, table: LinearBucketTable):
        return cls(
            _table_layout(table),
            table.bucket_sizes,
            table.sampled_load_factor,
            table.eviction_policy_,
        )


def _retained_victims(buffers, key_dtype, n_full, n_failed):
    keys, tids = (buf[:n_full] for buf in buffers)
    if n_failed:
        # Failed evictions have no victim and carry table ID -1.
        placed = torch.nonzero_static(tids >= 0, size=n_full - n_failed).flatten()
        keys, tids = keys[placed], tids[placed]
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
    found = _find_keys(
        backing,
        unique_batch.keys,
        unique_batch.tids,
        const_lookup=True,
        compact_missing=False,
    )[5]
    lfu = backing.evict_strategy == EvictStrategy.KLfu
    if lfu and frequencies is None:
        frequencies = torch.ones_like(unique_batch.tids)
    # A const lookup has no score input to compact. Collect the batch counts
    # alongside the missing keys so the admitter can overwrite its private copy.
    count, positions, (keys, tids, counts) = flagged_compact(
        ~found, [unique_batch.keys, unique_batch.tids, frequencies]
    )
    if not count:
        return AdmissionPlan(effective_frequencies=frequencies)

    decisions = admitter.admit(keys, tids, counts)
    if count == unique_batch.keys.numel():
        # Stable compaction kept the original order.
        return AdmissionPlan(
            mask=decisions.contiguous(),
            effective_frequencies=counts if lfu else frequencies,
        )
    # Hits bypass admission, so their true bits can stay in the mask.
    mask = found
    mask[positions] = decisions
    if lfu:
        assert frequencies is not None
        frequencies = frequencies.index_copy(0, positions, counts)
    return AdmissionPlan(mask=mask, effective_frequencies=frequencies)


def prepare_placement_score(
    backing, unique_batch: EmbeddingBatch, admission: AdmissionPlan
) -> ScoreArg:
    """Choose how to update hits and obtain the initial score for new keys.

    Placement always assigns the initial score, even for ACCUMULATE. A new
    LFU key starts with its admission total when available, otherwise its
    batch frequency. FLAG preserves hits and sets new slots to one.
    """
    if backing.score_policy.policy == ScorePolicy.FLAG:
        return ScoreArg(name=backing.score_policy.name, policy=ScorePolicy.FLAG)
    values = score_source(
        backing.evict_strategy,
        admission.effective_frequencies,
        unique_batch.customized_scores,
    )
    return get_find_score_arg(
        backing, unique_batch.keys.numel(), unique_batch.keys.device, values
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

    backing = storage._state
    table = backing.key_index_map
    cmap = cache._state.key_index_map
    cache_layout = (
        _table_layout(cmap),
        cmap.overflow_table_storage_,
        cmap.overflow_bucket_capacity_,
        cmap.overflow_output_offsets_,
        cmap._ref_counter,
    )
    admission = prepare_admission(backing, unique_batch, admitter)
    score = prepare_placement_score(backing, unique_batch, admission)
    scores, policy = table._parse_score(score)
    # Both frequency-based policies share the input with the counter.
    increments = (
        admission.effective_frequencies
        if admission.counter is not None
        and policy not in (ScorePolicy.ACCUMULATE, ScorePolicy.LRU_LFU)
        else None
    )
    retain = EvictedItemMode.RETAIN_KEY in backing.evicted_item_mode
    with torch.cuda.nvtx.range("op:storage_key_placement"):
        work_counts = new_placement_counts(tids, retain)
        retained = (torch.empty_like(tids), torch.empty_like(tids)) if retain else None
        status, slot_indices, rows = storage_key_placement(
            keys,
            tids,
            PlacementTable.from_table(table),
            table.rows_,
            scores,
            policy,
            admission.counter.as_native() if admission.counter is not None else None,
            increments,
            admission.mask,
            table.row_counters_,
            table.row_limits_,
            work_counts,
            retained=retained,
            allow_eviction=not backing.no_eviction,
        )
        if admission.counter is not None:
            admission.counter.table.invalidate_occupancy()
        del slot_indices

    with torch.cuda.nvtx.range("op:cache_key_placement"):
        placement = cache_key_placement(
            cache_layout,
            cmap.bucket_sizes,
            cmap.overflow_bucket_sizes,
            keys,
            tids,
            status,
            rows,
            cmap.nearly_full(),
            work_counts,
        )

    # Decide how to fill the rows while the placement counts travel to the CPU.
    buffers = cache._state.buffers
    inplace = (
        buffers._inplace_fresh
        and buffers.dtype == emb_dtype == torch.float32
        and type(initializer) is NormalInitializer
        and type(cache._state.optimizer) in (SGDDynamicEmbeddingOptimizer, AdamDynamicEmbeddingOptimizer)
    )
    gather_sequence = (
        sequence is not None
        and admitter is None
        and sequence.output.dtype == buffers.dtype
    )
    with torch.cuda.nvtx.range("op:wait_placement_counts"):
        placement.synchronize()
    with torch.cuda.nvtx.range("op:compact_placement_results"):
        (
            slots,
            (read_rows, miss_slots, miss_tids),
            (victims, victim_slots, writeback_tids),
            (init_entries, init_keys, init_tids),
            rejected,
            (ready_slots, pending_slots),
            has_backfill,
            n_refused,
            n_full,
            n_failed,
        ) = compact_placement_results(
            placement,
            admitter is not None or cache._record_cache_metrics,
            inplace,
            gather_sequence,
        )
    del placement
    if n_refused:
        raise RuntimeError(
            f"The cache could not place {n_refused} keys of this batch. All candidate slots "
            "are pinned or reserved. Training must stop because storage placement has already run."
        )
    nv = victim_slots.numel()
    if read_rows.numel():
        initialize = None
        if init_entries.numel():

            def initialize_rows(pdl=False):
                with torch.cuda.nvtx.range("op:initialize_cache_rows"):
                    # In-place initialization indexes the unique inputs. Padded
                    # initialization gets their keys, table IDs and cache slots.
                    if inplace:
                        initializer.initialize_cache_rows(buffers, init_entries, slots, tids, pdl)
                        return
                    fresh = _initialize_rows(
                        cache._state,
                        initializer,
                        init_keys,
                        init_tids,
                        padded_view,
                        emb_dtype,
                    )
                    buffers.store_from_padded(init_entries, init_tids, fresh.values)

            initialize = initialize_rows

        sequence_args = None
        if gather_sequence:
            sequence_args = (
                ready_slots,
                tids,
                sequence.reverse_indices,
                sequence.output,
            )
        # Snapshot the old owner before either initialization or refill can
        # reuse its slot. Only the resolved row transfers may leave the gate.
        write_values = buffers.load_to_padded(
            victim_slots, writeback_tids, copy_mode=CopyMode.VALUE
        )
        in_storage, write_rows = _resolve_writeback_rows(backing, victims, writeback_tids)
        plan = ExchangePlan(
            read_rows=read_rows,
            slots=miss_slots,
            tids=miss_tids,
            # This native op omits rejected entries from the transfer list.
            num_reads=read_rows.numel() - init_entries.numel(),
            write_rows=write_rows,
            write_tids=writeback_tids,
            write_values=write_values,
            initialize=initialize,
            inplace=inplace,
            sequence=sequence_args,
        )
        ExchangeExecutor(buffers).submit(
            backing.buffers, plan,
            read_ahead=read_ahead, refill_stream=refill_stream,
        )
        if retain and nv:
            num_present = int(in_storage.sum())
            if num_present < nv:
                _spill_gone(
                    backing, None, victims, writeback_tids, write_values,
                    in_storage, num_present,
                )
        if sequence_args is not None:
            sequence.pending_rows = pending_slots

    # Cache owns the full value until eviction or flush. A readmitted cache
    # hit already has its trained embedding and optimizer state in its slot.
    if init_entries.numel() or has_backfill:
        table.invalidate_occupancy()
    if retain and n_full > n_failed:
        # Cache writeback may report the same victim. pop_evicted_keys
        # deduplicates the retained keys for each table.
        gone, gone_tids = _retained_victims(retained, keys.dtype, n_full, n_failed)
        _append_evicted(backing, gone, gone_tids, torch.tensor(gone.numel()))
    if cache._record_cache_metrics:
        cache.record_metrics(
            CacheMetrics(
                num_unique=keys.numel(),
                num_hits=keys.numel() - read_rows.numel() - rejected.numel(),
                num_inserted=read_rows.numel(),
                num_evicted=nv,
            )
        )
    cmap.record_cache_insert(read_rows.numel(), nv)
    return slots, rejected if admitter is not None and rejected.numel() else None
