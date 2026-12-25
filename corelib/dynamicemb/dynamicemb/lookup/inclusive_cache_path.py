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

import os
from typing import NamedTuple, Optional, Tuple

import torch
from dynamicemb.state.table_access import table_section
from dynamicemb.lookup.batch import EmbeddingBatch
from dynamicemb.lookup.initialization import _initialize_rows
from dynamicemb.lookup.prefetch_state import SequencePrefetch
from dynamicemb.lookup.row_io import _load_storage_values
from dynamicemb.state.key_index_ops import _table_layout
from dynamicemb.embedding_admission import (
    MultiTableFrequencyAdmitter,
    MultiTableKVCounter,
    MultiTableProbabilisticAdmitter,
)
from dynamicemb.initializer import MultiTableInitializer
from dynamicemb.key_value_table import (
    DynamicEmbCache,
    DynamicEmbStorage,
    _exchange_with_storage,
    _find_keys,
    _select,
    _write_back_evicted,
    get_find_score_arg,
    score_source,
)
from dynamicemb.state.exchange import ExchangeExecutor
from dynamicemb.state.mixed_dim_buffers import can_exchange_rows
from dynamicemb.types import CopyMode, MultiTableAdmitter
from dynamicemb_extensions import (
    EvictStrategy,
    PaddedBufferView,
    compact_cache_lookup,
    flagged_compact,
    inclusive_lookup,
)


def _admit_storage_misses(
    admitter: MultiTableAdmitter,
    eligible: torch.Tensor,
    keys: torch.Tensor,
    table_ids: torch.Tensor,
    frequencies: Optional[torch.Tensor],
    score_input: Optional[torch.Tensor],
    scores_are_frequencies: bool,
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    if type(admitter) is MultiTableProbabilisticAdmitter:
        return (
            admitter._admit_masked(keys, table_ids, eligible, frequencies),
            score_input,
        )
    if (
        type(admitter) is MultiTableFrequencyAdmitter
        and type(admitter._counter) is MultiTableKVCounter
        and keys.dtype in (torch.int64, torch.uint64)
        and "DEMB_DETERMINISM_MODE" not in os.environ
    ):
        admitted, totals = admitter._admit_masked(
            keys, table_ids, eligible, frequencies
        )
        if scores_are_frequencies:
            score_input = torch.where(
                eligible, totals, 1 if frequencies is None else frequencies
            )
        return admitted, score_input

    # A Python admitter takes an exact-length batch. Its frequency argument is
    # a copy, which a counting admitter replaces with the running totals.
    if (
        frequencies is None
        and scores_are_frequencies
        and type(admitter) is MultiTableFrequencyAdmitter
    ):
        frequencies = torch.ones_like(table_ids)
        score_input = frequencies
    with torch.cuda.nvtx.range("op:flagged_compact"):
        count, positions, (miss_keys, miss_tids, counts) = flagged_compact(
            eligible, [keys, table_ids, frequencies]
        )
    admitted = eligible
    if count > 0:
        admitted[positions] = admitter.admit(miss_keys, miss_tids, counts)
        if scores_are_frequencies and score_input is not None and counts is not None:
            score_input = score_input.clone()
            score_input[positions] = counts
    return admitted, score_input


def _lookup_and_pin(
    cache: DynamicEmbCache,
    storage: DynamicEmbStorage,
    keys: torch.Tensor,
    table_ids: torch.Tensor,
    frequencies: Optional[torch.Tensor],
    score_input: Optional[torch.Tensor],
    admitter: Optional[MultiTableAdmitter],
    exclusive_unique: bool = False,
):
    backing = storage._state
    scores_are_frequencies = backing.evict_strategy == EvictStrategy.KLfu
    # Large batches regress with the fused probe. Keep it opt-in for profiling.
    lookup_impl = os.environ.get("DEMB_INCLUSIVE_LOOKUP_IMPL")
    use_fused = lookup_impl in ("fused", "prefetch") and cache.training
    frequency_admission = probability_admission = None
    if use_fused and admitter is not None:
        if (
            type(admitter) is MultiTableFrequencyAdmitter
            and type(admitter._counter) is MultiTableKVCounter
            and "DEMB_DETERMINISM_MODE" not in os.environ
        ):
            counter = admitter._counter.table_
            frequency_admission = (
                _table_layout(counter),
                counter.bucket_sizes,
                admitter._threshold,
            )
            counter._occupied = None
        elif (
            type(admitter) is MultiTableProbabilisticAdmitter
            and torch.get_default_dtype() == torch.float32
        ):
            p = admitter._probability
            draws = (
                torch.rand(keys.numel(), device=keys.device) if 0.0 < p < 1.0 else None
            )
            probability_admission = (p, admitter._log_miss or 0.0, draws)

    if use_fused and (
        admitter is None
        or frequency_admission is not None
        or probability_admission is not None
    ):
        key_map = cache._state.key_index_map
        storage_map = backing.key_index_map
        lookup_score, lookup_policy = storage_map._parse_score(
            get_find_score_arg(backing, keys.numel(), keys.device, score_input)
        )
        with torch.cuda.nvtx.range("op:inclusive_lookup"):
            (
                st_founds,
                st_slots,
                founds,
                cache_slots,
                admitted,
                admitted_scores,
            ) = inclusive_lookup(
                keys,
                table_ids,
                _table_layout(storage_map),
                storage_map.rows_,
                lookup_score,
                lookup_policy,
                (
                    _table_layout(key_map),
                    key_map.overflow_table_storage_,
                    key_map.overflow_bucket_capacity_,
                    key_map.overflow_output_offsets_,
                    key_map._ref_counter,
                ),
                key_map.nearly_full(),
                frequencies,
                frequency_admission,
                probability_admission,
                frequency_admission is not None and scores_are_frequencies,
                lookup_impl == "prefetch",
            )
        cache.record_lookup_metrics(founds)
        return (
            st_founds,
            st_slots,
            founds,
            cache_slots,
            admitted,
            (score_input if admitted_scores is None else admitted_scores),
        )

    with torch.cuda.nvtx.range("op:storage_find"):
        (_, _, _, _, _, st_founds, _, st_slots) = _find_keys(
            backing, keys, table_ids, score_input=score_input,
            compact_missing=False, exclusive_unique=exclusive_unique,
        )
    admitted = None
    if admitter is not None:
        admitted, score_input = _admit_storage_misses(
            admitter,
            ~st_founds,
            keys,
            table_ids,
            frequencies,
            score_input,
            scores_are_frequencies,
        )
    with torch.cuda.nvtx.range("op:cache_lookup"):
        # Force the locked timestamp update for comparisons on the same path.
        unlocked = exclusive_unique and os.environ.get("DYNAMICEMB_CACHE_LOOKUP_LOCKED") != "1"
        _, founds, cache_slots = cache.lookup(
            keys, table_ids, pin=True, exclusive_unique=unlocked
        )
    return st_founds, st_slots, founds, cache_slots, admitted, score_input


class InclusiveRoute(NamedTuple):
    placement: bool
    ordered_refill: bool
    gather_sequence: bool
    fallback_reason: Optional[str]


def select_inclusive_route(
    cache, storage, admitter, exclusive_unique, *, ordered_refill=False,
    inline_sequence=False,
):
    """Decide before acquiring the gate. Never infer access rights from a stream."""
    from dynamicemb.lookup.inclusive_placement import supports_placement

    impl = os.getenv("DEMB_INCLUSIVE_LOOKUP_IMPL")
    # An explicit cache eviction implementation opts out of automatic placement.
    automatic = impl is None and not os.getenv("DYNAMICEMB_CACHE_EVICT_IMPL")
    reason = None
    if not exclusive_unique:
        reason = "shared access"
    elif impl != "reserve" and not automatic:
        reason = "reference selected"
    elif os.getenv("DYNAMICEMB_CACHE_LOOKUP_LOCKED") == "1":
        reason = "locked lookup"
    elif not supports_placement(cache, storage):
        reason = "unsupported table"
    elif (
        "DEMB_DETERMINISM_MODE" in os.environ
        and storage._state.key_index_map.score_fn_key_
    ):
        # Neither backend can rank dual-score victims with a custom function
        # deterministically. Reject before growth or an admission callback.
        raise ValueError(
            "Deterministic inclusive placement does not support a custom score_function"
        )
    return InclusiveRoute(
        reason is None,
        reason is None and ordered_refill,
        inline_sequence and admitter is None,
        reason,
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
    exclusive_unique: bool = False,
    read_ahead: bool = False,
    refill_stream=None,
    route: Optional[InclusiveRoute] = None,
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    """Prefetch into the inclusive cache backed solely by ``storage``.

    ``storage`` owns every key's score. The cache ranks by timestamp and
    holds the freshest value until it writes the key back.

    Storage misses are admitted independently of the cache. An admitted cache
    hit restores its full value to storage from the cache. A key missing from
    both tiers that fails admission gets slot_indices = -1, so forward can
    lazily initialize its embedding.

    Index spaces: ``unique_*`` arrays are indexed by position in the unique
    batch. ``backfill_pos`` refers to its cache hits, and ``miss_pos`` maps a
    cache miss number back to its position in that batch.

    Placement protects batch hits before recycling eligible full-bucket rows.
    The separate path defers storage insertion until its source rows are read.
    Eligible tables default to placement with or without admission. The native
    storage and cache ops select ordered placement under DEMB_DETERMINISM_MODE.
    DEMB_INCLUSIVE_LOOKUP_IMPL=separate selects the independent ops.

    Returns (slot_indices, non_admitted_positions).
    """
    with torch.cuda.nvtx.range("_prefetch_inclusive_cache_path"):
        if unique_batch.num_valid is not None or unique_batch.tids is None:
            raise ValueError("inclusive prefetch expects exact-sized unique keys with tids")
        unique_keys, unique_table_ids = unique_batch.keys, unique_batch.tids
        device = unique_keys.device
        state = cache._state

        if unique_keys.numel() == 0:
            empty = torch.empty(0, dtype=torch.int64, device=device)
            return empty, None

        if route is None:
            route = select_inclusive_route(
                cache, storage, admitter, exclusive_unique,
                inline_sequence=sequence is not None,
            )
        if refill_stream is not None and not route.ordered_refill:
            raise ValueError("Independent refill requires an ordered placement gate")
        if not route.gather_sequence:
            sequence = None
        if route.placement:
            from dynamicemb.lookup.inclusive_placement import prefetch_with_placement

            return prefetch_with_placement(
                cache, storage, unique_batch, padded_view, emb_dtype, initializer,
                admitter, sequence, read_ahead=read_ahead,
                refill_stream=refill_stream,
            )

        accumulated_frequency = unique_batch.frequencies
        key_scores = unique_batch.customized_scores
        # 1. Storage is the only place scores live: a key-only lookup of *every*
        # key -- hits included, and even when nothing missed -- updates its score
        # there without moving a value. The cache only ranks by timestamp.
        # ``score_input`` is what the storage's score is made from, chosen once
        # here and carried with the keys from now on; ``accumulated_frequency``
        # is only for admission below.
        score_input = score_source(
            storage._state.evict_strategy, accumulated_frequency, key_scores
        )
        (
            st_founds,
            st_slots,
            founds,
            cache_indices,
            admitted_by_unique,
            score_input,
        ) = _lookup_and_pin(
            cache,
            storage,
            unique_keys,
            unique_table_ids,
            accumulated_frequency,
            score_input,
            admitter,
            exclusive_unique=exclusive_unique,
        )
        slot_indices = cache_indices.clone()

        fused = can_exchange_rows(storage._state.buffers, state.buffers)
        compact_values = fused and admitter is None

        # 3. The misses, with everything later steps need about them. The
        # compact path reads the miss, new-key and backfill counts together.
        with torch.cuda.nvtx.range("op:flagged_compact"):
            if compact_values:
                (
                    (num_miss, miss_pos, miss_keys, miss_tids, miss_slots),
                    (num_st, into_storage, st_keys, st_tids, st_score_input),
                    backfill_pos,
                ) = compact_cache_lookup(
                    founds, unique_keys, unique_table_ids, st_slots, score_input, True
                )
            else:
                (
                    num_miss,
                    miss_pos,
                    (miss_keys, miss_tids, miss_score_input, miss_slots),
                ) = flagged_compact(
                    ~founds,
                    [
                        unique_keys,
                        unique_table_ids,
                        score_input,
                        st_slots,
                    ],
                )
                to_backfill = (
                    ~st_founds if admitted_by_unique is None else admitted_by_unique
                )
                _, backfill_pos, _ = flagged_compact(founds & to_backfill, [])

        def backfill_storage() -> None:
            if backfill_pos.numel() == 0:
                return
            # Use signed views for gathers on uint64 keys and score words.
            backfill_keys = unique_keys.view(torch.int64)[backfill_pos].view(
                unique_keys.dtype
            )
            backfill_tids = unique_table_ids[backfill_pos]
            backfill_slots = cache_indices[backfill_pos]
            backfill_scores = (
                None
                if score_input is None
                else score_input.view(torch.int64)[backfill_pos].view(score_input.dtype)
            )
            with torch.cuda.nvtx.range("op:backfill_storage"):
                # Pins protect slot ownership. The value gate orders the copy
                # against optimizer kernels that can still write the same row.
                with table_section(cache.value_gate):
                    backfill_values = state.buffers.load_to_padded(
                        backfill_slots, backfill_tids, copy_mode=CopyMode.VALUE
                    )
                storage.insert(
                    backfill_keys, backfill_tids, backfill_values, backfill_scores
                )

        if num_miss == 0:
            backfill_storage()
            return slot_indices, None

        # 4. If the row layouts match, exchange resident rows directly with
        # storage and stage only the values that need initialization. Otherwise
        # load the resident rows into the staging buffer too.
        values = None
        if not fused:
            values = _load_storage_values(storage, miss_slots, miss_tids)
        elif not compact_values:
            values = torch.empty(
                num_miss,
                state.buffers.max_value_dim,
                dtype=state.buffers.dtype,
                device=device,
            )

        # 5. Apply admission to new keys. Without an admitter every miss
        # enters the cache, and new keys go into both storage and cache.
        non_admitted_positions: Optional[torch.Tensor] = None
        if admitter is None:
            num_cache = num_miss
            into_cache = None  # every miss, in order
            cache_keys, cache_tids, cache_pos = miss_keys, miss_tids, miss_pos
            if not compact_values:
                with torch.cuda.nvtx.range("op:flagged_compact"):
                    (
                        num_st,
                        into_storage,
                        (st_keys, st_tids, st_score_input),
                    ) = flagged_compact(
                        miss_slots < 0, [miss_keys, miss_tids, miss_score_input]
                    )
            num_adm, adm_rows, adm_keys, adm_tids = (
                num_st,
                into_storage,
                st_keys,
                st_tids,
            )
        else:
            in_storage = st_founds[miss_pos]
            admitted = admitted_by_unique[miss_pos]
            to_cache = in_storage | admitted
            with torch.cuda.nvtx.range("op:flagged_compact"):
                num_rejected, _, (rejected_pos,) = flagged_compact(
                    ~to_cache, [miss_pos]
                )
                (
                    num_cache,
                    into_cache,
                    (cache_keys, cache_tids, cache_pos),
                ) = flagged_compact(to_cache, [miss_keys, miss_tids, miss_pos])
            if num_rejected > 0:
                non_admitted_positions = rejected_pos
            if num_cache == 0:
                backfill_storage()
                return slot_indices, non_admitted_positions

            with torch.cuda.nvtx.range("op:flagged_compact"):
                num_adm, adm_rows, (adm_keys, adm_tids) = flagged_compact(
                    admitted, [miss_keys, miss_tids]
                )
            with torch.cuda.nvtx.range("op:flagged_compact"):
                (
                    num_st,
                    into_storage,
                    (st_keys, st_tids, st_score_input),
                ) = flagged_compact(
                    to_cache & ~in_storage,
                    [miss_keys, miss_tids, miss_score_input],
                )

        # 6. Initialize the admitted-new rows
        if num_adm > 0:
            initialized = _initialize_rows(
                state,
                initializer,
                adm_keys,
                adm_tids,
                padded_view,
                emb_dtype,
            ).values
            if compact_values:
                # Only new keys need a value buffer. Both tiers take the same
                # compact rows, in the order produced by the compaction.
                values = initialized
            else:
                values[adm_rows] = initialized

        def insert_new_into_storage() -> None:
            if num_st > 0:
                with torch.cuda.nvtx.range("op:storage_insert"):
                    storage.insert(
                        st_keys,
                        st_tids,
                        _select(
                            values, into_storage, compact_values or num_st == num_miss
                        ),
                        st_score_input,
                    )

        # The staged route has read its rows from storage already, so the new keys
        # go in now. The fused exchange reads them later, from the rows found
        # above, and storage may evict a key to make room for a new one and give
        # the new key its row: its keys go in after the exchange (or before the
        # error, below).
        if not fused:
            insert_new_into_storage()

        # 7. Bring the keys into the cache, ranked by timestamp only. The insert
        # also flags the keys it could not place, in pinned host memory that the
        # read of num_evicted waits for.
        with torch.cuda.nvtx.range("op:cache_insert_evict"):
            (
                cache_slots,
                num_evicted,
                evicted_keys,
                evicted_slots,
                _,
                evicted_tids,
                num_refused,
            ) = cache.insert_and_evict(
                cache_keys, cache_tids, None, report_refused=True
            )
        if num_refused > 0:
            if fused:
                insert_new_into_storage()  # storage keeps them, as when staged
            # Every key of a batch must be in the cache when its forward reads
            # it. A refused key (its bucket and its table's overflow area held
            # only keys the insert may not evict: pinned by batches in flight, or
            # placed by this insert) has no slot; it comes back among the evicted
            # ones with a negative one, and nothing is written back.
            raise RuntimeError(
                f"The cache could not place {num_refused} keys of this batch: their "
                "buckets and their tables' overflow areas held only keys it may not "
                "evict (pinned by batches in flight, or placed by this batch). "
                "Increase the cache size, or reduce the prefetch pipeline depth or "
                "the batch size."
            )

        # 8. What it evicted: read before the slots are overwritten, then write back
        with torch.cuda.nvtx.range("op:load_from_flat"):
            evicted_values = state.buffers.load_to_padded(
                evicted_slots, evicted_tids, copy_mode=CopyMode.VALUE
            )
        if fused:
            sequence_args = None
            if (
                sequence is not None
                and admitter is None
                and sequence.output.dtype == state.buffers.dtype
            ):
                # The keys the cache had are pinned, so their rows stay put while
                # the exchange runs.
                sequence_args = (
                    cache_indices,
                    unique_table_ids,
                    sequence.reverse_indices,
                    sequence.output,
                )
            # Everything below is indexed by miss number. The rows storage has go
            # directly into cache slots during victim write-back. Newly admitted
            # rows are staged in ``values``.
            if into_cache is None:
                miss_slot_of = cache_slots
            else:
                miss_slot_of = torch.full(
                    (num_miss,), -1, dtype=torch.int64, device=device
                )
                miss_slot_of[into_cache] = cache_slots
            with ExchangeExecutor(state.buffers).sequence_exchange(sequence_args) as exchange:
                _exchange_with_storage(
                    storage,
                    None,
                    state.buffers,
                    miss_slots,
                    miss_slot_of,
                    miss_tids,
                    evicted_keys[:num_evicted],
                    evicted_tids[:num_evicted],
                    evicted_values[:num_evicted],
                    exchange=exchange,
                )
            insert_new_into_storage()
            if compact_values:
                if num_st > 0:
                    with torch.cuda.nvtx.range("op:store_to_flat"):
                        new_slots = _select(
                            cache_slots, into_storage, num_st == num_miss
                        )
                        state.buffers.store_from_padded(new_slots, st_tids, values)
            else:
                with torch.cuda.nvtx.range("op:store_to_flat"):
                    state.buffers.store_from_padded(
                        miss_slot_of.masked_fill(in_storage, -1), miss_tids, values
                    )
        else:
            if num_evicted > 0:
                _write_back_evicted(
                    storage,
                    None,
                    evicted_keys,
                    evicted_tids,
                    evicted_values,
                )
            with torch.cuda.nvtx.range("op:store_to_flat"):
                state.buffers.store_from_padded(
                    cache_slots,
                    cache_tids,
                    _select(values, into_cache, num_cache == values.size(0)),
                )

        # Backing inserts may recycle source rows, so backfill follows all the
        # exchange reads, including those for rows just brought into the cache.
        backfill_storage()

        # 9. Counter & slot mapping
        cache.increment_counter(cache_slots, cache_tids)
        slot_indices[cache_pos] = cache_slots
        if fused and sequence_args is not None:
            sequence.pending_rows = slot_indices.masked_fill(founds, -1)
        return slot_indices, non_admitted_positions
