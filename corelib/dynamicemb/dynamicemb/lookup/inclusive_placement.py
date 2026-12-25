# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0
"""Inclusive prefetch with storage lookup, admission, insertion and cache placement."""

import os
from dataclasses import dataclass
from typing import NamedTuple, Optional

import torch
from dynamicemb.lookup.batch import EmbeddingBatch
from dynamicemb.lookup.initialization import _initialize_rows
from dynamicemb.dynamicemb_config import EvictedItemMode
from dynamicemb.embedding_admission import (
    MultiTableFrequencyAdmitter,
    MultiTableKVCounter,
    MultiTableProbabilisticAdmitter,
)
from dynamicemb.initializer import NormalInitializer
from dynamicemb.optimizer import AdamDynamicEmbeddingOptimizer, SGDDynamicEmbeddingOptimizer
from dynamicemb.state.key_index_ops import _find_keys, _table_layout
from dynamicemb.key_value_table import _resolve_writeback_rows, _spill_gone
from dynamicemb.types import CopyMode
from dynamicemb.scored_hashtable import LinearBucketTable
from dynamicemb.score.args import ScoreArg, get_find_score_arg, score_source
from dynamicemb.state.evicted_items import _append_evicted
from dynamicemb.state.exchange import ExchangeExecutor, ExchangePlan
from dynamicemb_extensions import (
    EvictStrategy,
    ScorePolicy,
    flagged_compact,
    cache_place_and_prepare_rows,
    new_placement_counts,
    storage_lookup_admit_insert,
)


# With 128-slot buckets, reservation probes still benefit from one lane on
# hit-heavy batches near 95% occupancy. Four lanes win near saturation.
_FOUR_LANE_PLACEMENT_LOAD = 0.9999


def _placement_lanes(table, counter, num_keys):
    """Return the storage and counter lane counts from completed load samples."""
    if "DEMB_DETERMINISM_MODE" in os.environ:
        return 1, 1  # Ordered placement selects its own lookup.
    if table.bucket_capacity_ != 128:
        return 1, 1
    # H100 sweeps favor the larger grid for short batches at high load
    # on either table. Keep the existing storage cutoff without a counter.
    small = counter is not None and num_keys <= 32768
    storage_cutoff = 0.90 if small else _FOUR_LANE_PLACEMENT_LOAD
    if table._prefer_four_lane_lookup(storage_cutoff):
        return 4, 4
    if counter is None:
        return 1, 1
    if small:
        return (4, 4) if counter._prefer_four_lane_lookup(0.80) else (1, 1)
    # Wide counter buckets have long miss chains before saturation.
    cutoff = 0.875 if counter.bucket_capacity_ >= 512 else 0.95
    return (1, 4) if counter._prefer_four_lane_lookup(cutoff) else (1, 1)


def _retained_victims(buffers, key_dtype, n_full, n_failed):
    keys, tids = (buf[:n_full] for buf in buffers)
    if n_failed:
        # Failed evictions have no victim and carry table ID -1.
        placed = torch.nonzero_static(tids >= 0, size=n_full - n_failed).flatten()
        keys, tids = keys[placed], tids[placed]
    return keys.view(key_dtype), tids


def supports_placement(cache, storage):
    return (
        cache.training
        and storage.training
        and (
            storage._state.key_index_map.num_scores_ == 1
            or storage._state.score_policy.policy == ScorePolicy.LRU_LFU
        )
    )


class CounterLayout(NamedTuple):
    table: tuple
    bucket_sizes: torch.Tensor
    threshold: int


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
        ct = admitter._counter.table_
        counter = CounterLayout(_table_layout(ct), ct.bucket_sizes, admitter._threshold)
        ct._occupied = None
        ct._storage_load_dirty = True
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


def prefetch_with_placement(
    cache,
    storage,
    unique_batch: EmbeddingBatch,
    padded_view,
    emb_dtype,
    initializer,
    admitter,
    sequence,
    *,
    read_ahead=False,
    refill_stream=None,
):
    """Place this unique batch while its caller holds the table access gate.

    Storage lookup protects batch hits and new placements from eviction until
    every admitted miss has had a chance to claim a slot. A cache refusal
    terminates training because storage keys precede their value writes.
    Cache placement publishes and pins the new keys under the same gate. Their
    slots still hold the victim values until exchange. A failure during value
    movement is fatal for this table instance.
    """
    keys, tids = unique_batch.keys, unique_batch.tids
    backing = storage._state
    table = backing.key_index_map
    cmap = cache._state.key_index_map
    storage_layout = _table_layout(table)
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
    with torch.cuda.nvtx.range("op:storage_lookup_admit_insert"):
        work_counts = new_placement_counts(tids, retain)
        retained = (torch.empty_like(tids), torch.empty_like(tids)) if retain else None
        storage_lanes, counter_lanes = _placement_lanes(
            table,
            admitter._counter.table_ if admission.counter is not None else None,
            keys.numel(),
        )
        status, slot_indices, rows = storage_lookup_admit_insert(
            keys,
            tids,
            storage_layout,
            table.rows_,
            scores,
            policy,
            admission.counter,
            increments,
            admission.mask,
            storage_lanes == 4,
            table.bucket_sizes,
            table.row_counters_,
            table.row_limits_,
            work_counts,
            retained=retained,
            allow_eviction=not backing.no_eviction,
            score_fn_key=table.score_fn_key_,
            four_lane_counter=counter_lanes == 4,
        )
        del slot_indices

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
    with torch.cuda.nvtx.range("op:cache_place_and_prepare_rows"):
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
        ) = cache_place_and_prepare_rows(
            cache_layout,
            cmap.bucket_sizes,
            cmap.overflow_bucket_sizes,
            keys,
            tids,
            status,
            rows,
            cmap.nearly_full(),
            work_counts,
            admitter is not None or cache._record_cache_metrics,
            inplace,
            gather_sequence,
        )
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
        table._occupied = None
        table._storage_load_dirty = True
    if retain and n_full > n_failed:
        # Cache writeback may report the same victim. pop_evicted_keys
        # deduplicates the retained keys for each table.
        gone, gone_tids = _retained_victims(retained, keys.dtype, n_full, n_failed)
        _append_evicted(backing, gone, gone_tids, torch.tensor(gone.numel()))
    if cache._record_cache_metrics:
        cache._cache_metrics[0] = keys.numel()
        cache._cache_metrics[1] = keys.numel() - read_rows.numel() - rejected.numel()
        cache._cache_metrics[2] = read_rows.numel()
        cache._cache_metrics[3] = nv
    if cmap._occupied is not None:
        cmap._occupied = min(cmap.capacity_, cmap._occupied + read_rows.numel() - nv)
    return slots, rejected if admitter is not None and rejected.numel() else None
