# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0
"""Inclusive prefetch with storage lookup, admission, insertion and cache placement."""

from functools import partial

import torch
from dynamicemb.batched_dynamicemb_function import _initialize_rows
from dynamicemb.dynamicemb_config import EvictedItemMode
from dynamicemb.embedding_admission import (
    MultiTableFrequencyAdmitter,
    MultiTableKVCounter,
    MultiTableProbabilisticAdmitter,
)
from dynamicemb.initializer import NormalInitializer
from dynamicemb.optimizer import AdamDynamicEmbeddingOptimizer, SGDDynamicEmbeddingOptimizer
from dynamicemb.lookup.inclusive_cache_path import _table_layout
from dynamicemb.key_value_table import _exchange_with_storage
from dynamicemb.score.args import get_find_score_arg, get_insert_score_arg, score_source
from dynamicemb.state.evicted_items import _append_evicted
from dynamicemb.types import CopyMode
from dynamicemb_extensions import (
    EvictStrategy,
    cache_lookup_insert_evict,
    compact_placement,
    gather_cache_miss_rows,
    new_placement_counts,
    storage_lookup_admit_insert,
)


# With 128-slot buckets, reservation probes still benefit from one lane on
# hit-heavy batches near 95% occupancy. Four lanes win near saturation.
_FOUR_LANE_PLACEMENT_LOAD = 0.9999


def _take(values, positions):
    # CUDA gather supports signed 64-bit words for both index dtypes.
    return values.view(torch.int64).index_select(0, positions).view(values.dtype)


def _retained_victims(buffers, key_dtype, n_full, n_failed):
    keys, tids = (buf[:n_full] for buf in buffers)
    if n_failed:
        # Failed evictions have no victim and carry table ID -1.
        placed = torch.nonzero(tids >= 0).flatten()
        keys, tids = keys[placed], tids[placed]
    return keys.view(key_dtype), tids


def supports_placement(cache, storage, admitter):
    backing = storage._state.key_index_map
    return (
        cache.training
        and backing.use_rows_
        and backing.num_scores_ == 1
        and (
            admitter is None
            or type(admitter) is MultiTableProbabilisticAdmitter
            or (
                type(admitter) is MultiTableFrequencyAdmitter
                and type(admitter._counter) is MultiTableKVCounter
            )
        )
    )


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
    counter = probability = None
    if type(admitter) is MultiTableFrequencyAdmitter:
        ct = admitter._counter.table_
        counter = (_table_layout(ct), ct.bucket_sizes, admitter._threshold)
        ct._occupied = None
        ct._storage_load_dirty = True
    elif type(admitter) is MultiTableProbabilisticAdmitter:
        probability = admitter.admit(keys, tids, frequencies)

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
            probability,
            four_lanes,
            table.bucket_sizes,
            table.row_counters_,
            table.row_limits_,
            insert_policy,
            insert_scores,
            use_totals,
            work_counts,
            retained=retained,
        )
        del slot_indices

    with torch.cuda.nvtx.range("op:cache_lookup_insert_evict"):
        hits, slots, old, refused = cache_lookup_insert_evict(
            cache_layout,
            cmap.bucket_sizes,
            cmap.overflow_bucket_sizes,
            keys,
            tids,
            status,
            cmap.nearly_full(),
        )
    with torch.cuda.nvtx.range("op:compact_placement"):
        (
            (
                miss_pos,
                init_pos,
                backfill,
                rejected,
                victim_pos,
            ),
            n_refused,
            n_full,
            n_failed,
        ) = compact_placement(
            hits,
            status,
            old,
            refused,
            admitter is not None or cache._record_cache_metrics,
            work_counts,
        )
    if n_refused:
        raise RuntimeError(
            f"The cache could not place {n_refused} keys of this batch. All candidate slots "
            "are pinned or reserved. Training must stop because storage placement has already run."
        )
    nv = victim_pos.numel()
    buffers = cache._state.buffers
    if miss_pos.numel():
        miss_slots, miss_tids, read_rows = gather_cache_miss_rows(
            miss_pos, slots, tids, rows, status
        )
        victims, writeback_tids, victim_slots = (
            _take(old, victim_pos),
            tids[victim_pos],
            slots[victim_pos],
        )
        writeback_values = buffers.load_to_padded(
            victim_slots, writeback_tids, copy_mode=CopyMode.VALUE
        )
        initialize = None
        initialize_pdl = None
        if init_pos.numel():
            inplace = (
                buffers._inplace_fresh
                and buffers.dtype == emb_dtype == torch.float32
                and type(initializer) is NormalInitializer
                and type(cache._state.optimizer) in (
                    SGDDynamicEmbeddingOptimizer, AdamDynamicEmbeddingOptimizer
                )
            )

            def initialize(pdl=False):
                with torch.cuda.nvtx.range("op:initialize_cache_rows"):
                    if inplace:
                        initializer.initialize_cache_rows(buffers, init_pos, slots, tids, pdl)
                        return
                    init_tids = tids[init_pos]
                    fresh = _initialize_rows(
                        cache._state,
                        initializer,
                        _take(keys, init_pos),
                        init_tids,
                        padded_view,
                        emb_dtype,
                    )
                    buffers.store_from_padded(slots[init_pos], init_tids, fresh.values)

            if inplace and buffers._combined_wait == "chain":
                initialize_pdl = partial(initialize, True)

        sequence_args = None
        if (
            sequence is not None
            and admitter is None
            and sequence.output.dtype == buffers.dtype
        ):
            ready_rows = hits
            if initialize is not None:
                ready_rows = hits.index_fill(0, init_pos, True)
            sequence_args = (
                slots.masked_fill(~ready_rows, -1),
                tids,
                sequence.reverse_indices,
                sequence.output,
            )
        with buffers.sequence_exchange(
            sequence_args, initialize=initialize, initialize_pdl=initialize_pdl
        ) as exchange:
            if backing.buffers._background_writeback:
                exchange = partial(exchange, background_writeback=True)
            _exchange_with_storage(
                storage,
                None,
                buffers,
                read_rows,
                miss_slots,
                miss_tids,
                victims,
                writeback_tids,
                writeback_values,
                exchange=exchange,
            )
        if sequence_args is not None:
            sequence.pending_rows = slots.masked_fill(ready_rows, -1)

    # Cache owns the full value until eviction or flush. A readmitted cache
    # hit already has its trained embedding and optimizer state in its slot.
    if init_pos.numel() or backfill.numel():
        table._occupied = None
        table._storage_load_dirty = True
    if retain and n_full > n_failed:
        # Cache writeback may report the same victim. pop_evicted_keys
        # deduplicates the retained keys for each table.
        gone, gone_tids = _retained_victims(retained, keys.dtype, n_full, n_failed)
        _append_evicted(backing, gone, gone_tids, torch.tensor(gone.numel()))
    if cache._record_cache_metrics:
        cache._cache_metrics[0] = keys.numel()
        cache._cache_metrics[1] = keys.numel() - miss_pos.numel() - rejected.numel()
        cache._cache_metrics[2] = miss_pos.numel()
        cache._cache_metrics[3] = nv
    if cmap._occupied is not None:
        cmap._occupied = min(cmap.capacity_, cmap._occupied + miss_pos.numel() - nv)
    return slots, rejected if admitter is not None and rejected.numel() else None
