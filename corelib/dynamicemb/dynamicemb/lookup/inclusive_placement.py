# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0
"""Inclusive prefetch with storage lookup, admission, insertion and cache placement."""

import torch
from dynamicemb.async_erase import table_section
from dynamicemb.batched_dynamicemb_function import (
    _initialize_rows,
    _load_storage_values,
)
from dynamicemb.dynamicemb_config import EvictedItemMode
from dynamicemb.embedding_admission import (
    MultiTableFrequencyAdmitter,
    MultiTableKVCounter,
    MultiTableProbabilisticAdmitter,
)
from dynamicemb.lookup.inclusive_cache_path import _table_layout
from dynamicemb.key_value_table import _exchange_with_storage, _write_back_evicted
from dynamicemb.score.args import get_find_score_arg, get_insert_score_arg, score_source
from dynamicemb.state.evicted_items import _append_evicted
from dynamicemb.state.mixed_dim_buffers import can_exchange_rows
from dynamicemb.types import CopyMode
from dynamicemb_extensions import (
    EvictStrategy,
    cache_lookup_and_insert_and_evict,
    compact_placement,
    finish_cache_insert,
    new_placement_counts,
    storage_lookup_admit_insert,
    undo_storage_evictions,
    undo_storage_inserts,
)


# With 128-slot buckets, reservation probes still benefit from one lane on
# hit-heavy batches near 95% occupancy. Four lanes win near saturation.
_FOUR_LANE_PLACEMENT_LOAD = 0.9999


def _take(values, positions):
    # CUDA gather supports signed 64-bit words for both index dtypes.
    return values.view(torch.int64).index_select(0, positions).view(values.dtype)


def _retained_victims(replacements, full_inputs, tids, key_dtype, n_full):
    slots, previous_keys, _ = replacements
    placed = torch.nonzero(slots[:n_full] >= 0).flatten()
    gone = _take(previous_keys.view(key_dtype), placed)
    return gone, tids[full_inputs[placed]]


def _exclude_storage_victims(keys, tids, values, gone, gone_tids):
    """A key evicted by both tiers is retained once, by storage at commit."""
    if not keys.numel() or not gone.numel():
        return keys, tids, values
    pairs = torch.stack(
        (
            torch.cat((gone_tids, tids)),
            torch.cat((gone.view(torch.int64), keys.view(torch.int64))),
        ),
        dim=1,
    )
    unique, inverse = torch.unique(pairs, dim=0, return_inverse=True)
    replaced = torch.zeros(len(unique), dtype=torch.bool, device=keys.device)
    replaced.index_fill_(0, inverse[: len(gone)], True)
    keep = torch.nonzero(~replaced[inverse[len(gone) :]]).flatten()
    if keep.numel() == keys.numel():
        return keys, tids, values
    return _take(keys, keep), tids[keep], values[keep]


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

    Storage lookup installs admitted keys in vacant or evicted slots. A hit's
    read row still holds its old value even when another input inherits it.
    Cache slots can hold dirty victims until exchange, and cache-only hits can
    supply the current embedding and optimizer state for a storage backfill.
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
    cache_args = (
        cache_layout,
        cmap.bucket_sizes,
        cmap.overflow_bucket_sizes,
        keys,
        tids,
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
    with torch.cuda.nvtx.range("op:storage_lookup_admit_insert"):
        work_counts = new_placement_counts(tids)
        four_lanes = table.bucket_capacity_ == 128 and table._prefer_four_lane_lookup(
            _FOUR_LANE_PLACEMENT_LOAD
        )
        (
            stored,
            rows,
            admitted,
            _,
            journal,
            write_rows,
            full_inputs,
            replacements,
        ) = storage_lookup_admit_insert(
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
        )

    cache_plan = None
    evicted_values = None
    publish = False
    backing_written = False
    retain = EvictedItemMode.RETAIN_KEY in backing.evicted_item_mode
    retained_chunks = len(backing.evicted_key_chunks) if retain else 0
    gone = gone_tids = None
    try:
        with torch.cuda.nvtx.range("op:cache_lookup_and_insert_and_evict"):
            cache_plan = cache_lookup_and_insert_and_evict(
                *cache_args, stored, admitted, cmap.nearly_full()
            )
            hits, slots, old, refused = cache_plan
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
            ) = compact_placement(
                hits,
                stored,
                admitted,
                old,
                refused,
                admitter is not None or cache._record_cache_metrics,
                work_counts,
            )
        if n_refused:
            raise RuntimeError(
                f"The cache could not place {n_refused} keys of this batch: all candidate slots are pinned or reserved."
            )
        if n_full and retain:
            gone, gone_tids = _retained_victims(
                replacements, full_inputs, tids, keys.dtype, n_full
            )
        nv = victim_pos.numel()
        buffers = cache._state.buffers
        fresh = cached = None
        if init_pos.numel():
            init_tids = tids[init_pos]
            fresh = _initialize_rows(
                cache._state,
                initializer,
                _take(keys, init_pos),
                init_tids,
                padded_view,
                emb_dtype,
            ).values
        if backfill.numel():
            with table_section(cache.value_gate):
                cached = buffers.load_to_padded(
                    slots[backfill], tids[backfill], copy_mode=CopyMode.VALUE
                )

        if miss_pos.numel():
            miss_slots, miss_tids, read_rows = (
                slots[miss_pos],
                tids[miss_pos],
                rows[miss_pos],
            )
            victims, victim_tids, victim_slots = (
                _take(old, victim_pos),
                tids[victim_pos],
                slots[victim_pos],
            )
            evicted_values = buffers.load_to_padded(
                victim_slots, victim_tids, copy_mode=CopyMode.VALUE
            )
            writeback_tids, writeback_values = victim_tids, evicted_values
            if gone is not None and nv:
                victims, writeback_tids, writeback_values = _exclude_storage_victims(
                    victims, victim_tids, evicted_values, gone, gone_tids
                )
            if can_exchange_rows(backing.buffers, cache._state.buffers):
                sequence_args = None
                if (
                    sequence is not None
                    and admitter is None
                    and sequence.output.dtype == cache._state.buffers.dtype
                ):
                    sequence_args = (
                        slots.masked_fill(~hits, -1),
                        tids,
                        sequence.reverse_indices,
                        sequence.output,
                    )
                _exchange_with_storage(
                    storage,
                    None,
                    cache._state.buffers,
                    read_rows,
                    miss_slots,
                    miss_tids,
                    victims,
                    writeback_tids,
                    writeback_values,
                    sequence=sequence_args,
                )
                if sequence_args is not None:
                    sequence.pending_rows = slots.masked_fill(hits, -1)
            else:
                vals = _load_storage_values(storage, read_rows, miss_tids)
                if victims.numel():
                    _write_back_evicted(
                        storage, None, victims, writeback_tids, writeback_values
                    )
                buffers.store_from_padded(
                    miss_slots.masked_fill(read_rows < 0, -1), miss_tids, vals
                )
            if fresh is not None:
                buffers.store_from_padded(slots[init_pos], init_tids, fresh)

        if fresh is not None or cached is not None:
            if cached is None:
                new_pos, new_values = init_pos, fresh
            elif fresh is None:
                new_pos, new_values = backfill, cached
            else:
                new_pos = torch.cat((init_pos, backfill))
                new_values = torch.cat((fresh, cached))
            new_tids = tids[new_pos]
            table._occupied = None
            table._storage_load_dirty = True

            # Storage has already replaced the keys. Exchange has now consumed
            # their old values, so the new owners may overwrite those rows.
            with torch.cuda.nvtx.range("op:write_storage_values"):
                backing.buffers.store_from_padded(
                    write_rows[new_pos], new_tids, new_values
                )
            backing_written = True
            if gone is not None and gone.numel():
                _append_evicted(backing, gone, gone_tids, torch.tensor(gone.numel()))
        if cache._record_cache_metrics:
            cache._cache_metrics[0] = keys.numel()
            cache._cache_metrics[1] = keys.numel() - miss_pos.numel() - rejected.numel()
            cache._cache_metrics[2] = miss_pos.numel()
            cache._cache_metrics[3] = nv
        if cmap._occupied is not None:
            cmap._occupied = min(cmap.capacity_, cmap._occupied + miss_pos.numel() - nv)
        publish = True
        return slots, rejected if admitter is not None and rejected.numel() else None
    finally:
        try:
            if not publish:
                if not backing_written:
                    if retain:
                        del backing.evicted_key_chunks[retained_chunks:]
                        del backing.evicted_tid_chunks[retained_chunks:]
                    undo_storage_evictions(storage_layout, replacements, work_counts)
                    undo_storage_inserts(
                        storage_layout,
                        table.bucket_sizes,
                        table.rows_,
                        table.row_counters_,
                        tids,
                        journal,
                    )
                # Exchange can already have overwritten the victim rows when a
                # later step raises. Restore their values before their keys.
                if evicted_values is not None and victim_pos.numel():
                    buffers.store_from_padded(victim_slots, victim_tids, evicted_values)
        finally:
            if cache_plan is not None:
                finish_cache_insert(*cache_args, *cache_plan, publish)
