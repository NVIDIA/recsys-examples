# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0
"""Inclusive prefetch with storage lookup, admission, insertion and cache placement."""

import torch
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
from dynamicemb.score.args import get_find_score_arg, get_insert_score_arg, score_source
from dynamicemb.state.evicted_items import _append_evicted
from dynamicemb.state.exchange import ExchangeExecutor, ExchangePlan
from dynamicemb_extensions import (
    EvictStrategy,
    cache_place_and_prepare_rows,
    new_placement_counts,
    storage_lookup_admit_insert,
)


# With 128-slot buckets, reservation probes still benefit from one lane on
# hit-heavy batches near 95% occupancy. Four lanes win near saturation.
_FOUR_LANE_PLACEMENT_LOAD = 0.9999


def _retained_victims(buffers, key_dtype, n_full, n_failed):
    keys, tids = (buf[:n_full] for buf in buffers)
    if n_failed:
        # Failed evictions have no victim and carry table ID -1.
        placed = torch.nonzero_static(tids >= 0, size=n_full - n_failed).flatten()
        keys, tids = keys[placed], tids[placed]
    return keys.view(key_dtype), tids


def supports_placement(cache, storage):
    return cache.training and storage._state.key_index_map.num_scores_ == 1


def _custom_admission(backing, admitter, keys, tids, frequencies, scores):
    """Call the public admitter once on the exact storage misses, including cache hits."""
    # Both probes run under the same table gate. Only placement updates hit scores.
    count, missing, positions, missing_tids, _, found, _, _ = _find_keys(
        backing, keys, tids, const_lookup=True
    )
    if not count:
        return None, scores

    # The admitter may overwrite its private copy with cumulative frequencies.
    # LFU needs that result even for implicit unit increments.
    lfu = backing.evict_strategy == EvictStrategy.KLfu
    if lfu:
        frequencies = scores
    counts = frequencies[positions] if frequencies is not None else None
    mask = torch.zeros_like(found)
    mask[positions] = admitter.admit(missing, missing_tids, counts)
    if lfu:
        scores = scores.clone()
        scores[positions] = counts
    return mask, scores


def prefetch_with_placement(
    cache,
    storage,
    keys,
    tids,
    padded_view,
    emb_dtype,
    initializer,
    frequencies,
    admitter,
    key_scores,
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
    scores = score_source(backing.evict_strategy, frequencies, key_scores)
    lookup_scores, policy = table._parse_score(
        get_find_score_arg(backing, keys.numel(), keys.device, scores)
    )
    counter = admission_mask = None
    if (
        type(admitter) is MultiTableFrequencyAdmitter
        and type(admitter._counter) is MultiTableKVCounter
    ):
        ct = admitter._counter.table_
        counter = (_table_layout(ct), ct.bucket_sizes, admitter._threshold)
        ct._occupied = None
        ct._storage_load_dirty = True
    elif type(admitter) is MultiTableProbabilisticAdmitter:
        admission_mask = admitter.admit(keys, tids, frequencies)
    elif admitter is not None:
        # Lookup already materialized unit LFU increments when none were supplied.
        # Insert arguments need a valid score vector even for an all-hit batch.
        if backing.evict_strategy == EvictStrategy.KLfu:
            scores = lookup_scores
        admission_mask, scores = _custom_admission(
            backing, admitter, keys, tids, frequencies, scores
        )

    use_totals = counter is not None and backing.evict_strategy == EvictStrategy.KLfu
    insert_scores, insert_policy = table._parse_score(
        get_insert_score_arg(
            backing, keys.numel(), keys.device, lookup_scores if use_totals else scores
        )
    )
    retain = EvictedItemMode.RETAIN_KEY in backing.evicted_item_mode
    with torch.cuda.nvtx.range("op:storage_lookup_admit_insert"):
        work_counts = new_placement_counts(tids, retain)
        retained = (torch.empty_like(tids), torch.empty_like(tids)) if retain else None
        four_lanes = table.bucket_capacity_ == 128 and table._prefer_four_lane_lookup(
            _FOUR_LANE_PLACEMENT_LOAD
        )
        status, slot_indices, rows = storage_lookup_admit_insert(
            keys,
            tids,
            storage_layout,
            table.rows_,
            lookup_scores,
            policy,
            counter,
            frequencies,
            admission_mask,
            four_lanes,
            table.bucket_sizes,
            table.row_counters_,
            table.row_limits_,
            insert_policy,
            insert_scores,
            use_totals,
            work_counts,
            retained=retained,
            allow_eviction=not backing.no_eviction,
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
        if init_entries.numel():

            def initialize(pdl=False):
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

        else:
            initialize = None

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
