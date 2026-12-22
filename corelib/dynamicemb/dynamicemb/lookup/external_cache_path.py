# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

"""Inclusive cache with a local storage tier and an external parameter server."""

from typing import Optional, Tuple

import torch
from dynamicemb.initializer import MultiTableInitializer
from dynamicemb.key_value_table import (
    DynamicEmbCache,
    DynamicEmbStorage,
    Storage,
    _find_keys,
    _insert_and_evict_keys,
    _select,
    _exchange_with_storage,
    _write_back_evicted,
    score_source,
)
from dynamicemb.lookup.initialization import _initialize_rows
from dynamicemb.lookup.row_io import _load_storage_values
from dynamicemb.state.mixed_dim_buffers import can_exchange_rows, padded_values
from dynamicemb.types import CopyMode, MultiTableAdmitter
from dynamicemb_extensions import (
    EvictStrategy,
    PaddedBufferView,
    flagged_compact,
    select_insert_failed_values,
)


def _lookup_next_tier(
    next_tier: Storage,
    miss_keys: torch.Tensor,
    miss_tids: torch.Tensor,
    in_storage: torch.Tensor,
    values: torch.Tensor,
) -> torch.Tensor:
    """Ask ``next_tier`` for the misses storage lacks; fill their ``values``.

    Returns the mask (over the misses) of those it had.
    """
    in_next = torch.zeros_like(in_storage)
    with torch.cuda.nvtx.range("op:flagged_compact"):
        num_asked, asked, (asked_keys, asked_tids) = flagged_compact(
            ~in_storage, [miss_keys, miss_tids]
        )
    if num_asked == 0:
        return in_next
    with torch.cuda.nvtx.range("op:next_tier_find"):
        result = next_tier.find(asked_keys, asked_tids, copy_mode=CopyMode.VALUE)
    found, found_values = result[5], padded_values(result[7])
    in_next[asked[found]] = True
    values[asked[found]] = found_values[found]
    return in_next


def _insert_into_storage(
    storage: DynamicEmbStorage,
    next_tier: Storage,
    keys: torch.Tensor,
    table_ids: torch.Tensor,
    values: torch.Tensor,
    scores: Optional[torch.Tensor],
) -> None:
    """Insert new keys into ``storage``; what it evicts for room moves to ``next_tier``."""
    # NO_EVICTION is deliberately not handled below: its storage never evicts
    # (it expands instead), so there is nothing to spill. The tables module
    # rejects NO_EVICTION together with an ``external_storage``.
    st = storage._state
    (
        slots,
        num_evicted,
        evicted_keys,
        evicted_table_ids,
        evicted_slots,
        _,
    ) = _insert_and_evict_keys(st, keys, table_ids, scores)
    if num_evicted > 0:
        evicted_values = st.buffers.load_to_padded(
            evicted_slots, evicted_table_ids, copy_mode=CopyMode.VALUE
        )
        # A key the storage refused (e.g. its bucket is full and the score does
        # not beat any stored one) comes back as an "evicted" row with a negative
        # slot: load_to_padded left its value unwritten, so take the key's own
        # input value instead, as HybridStorage.insert does.
        select_insert_failed_values(evicted_slots, values, evicted_values)
    st.buffers.store_from_padded(slots, table_ids, values)
    if num_evicted > 0:
        next_tier.insert(evicted_keys, evicted_table_ids, evicted_values)


def _admit_new_cache_keys(
    is_new: torch.Tensor,
    miss_keys: torch.Tensor,
    miss_tids: torch.Tensor,
    miss_freq: Optional[torch.Tensor],
    miss_score_input: Optional[torch.Tensor],
    miss_pos: torch.Tensor,
    slot_indices: torch.Tensor,
    storage_evict_strategy: Optional[EvictStrategy],
    admitter: Optional[MultiTableAdmitter],
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    """Filter new cache misses and return refused positions in the unique batch."""
    non_admitted_positions = None
    admitted = is_new.clone()
    if admitter is not None:
        with torch.cuda.nvtx.range("op:flagged_compact"):
            (
                num_new,
                new_rows,
                (new_keys, new_tids, new_freq, new_pos),
            ) = flagged_compact(is_new, [miss_keys, miss_tids, miss_freq, miss_pos])
        if num_new > 0:
            admit_mask = admitter.admit(new_keys, new_tids, new_freq)
            if (
                miss_score_input is not None
                and new_freq is not None
                and storage_evict_strategy == EvictStrategy.KLfu
            ):
                # An LFU score is a frequency: the admitter hands back each
                # key's running total in the frequencies it was given.
                miss_score_input[new_rows] = new_freq
            admitted[new_rows] = admit_mask
            with torch.cuda.nvtx.range("op:flagged_compact"):
                num_refused, _, (refused_pos,) = flagged_compact(~admit_mask, [new_pos])
            if num_refused > 0:
                non_admitted_positions = refused_pos
                slot_indices[refused_pos] = -1  # a refused key has no slot

    return admitted, non_admitted_positions


def _prefetch_inclusive_cache_path(
    cache: DynamicEmbCache,
    storage: DynamicEmbStorage,
    unique_keys: torch.Tensor,
    unique_table_ids: torch.Tensor,
    padded_view: PaddedBufferView,
    emb_dtype: torch.dtype,
    initializer: MultiTableInitializer,
    accumulated_frequency: Optional[torch.Tensor],
    admitter: Optional[MultiTableAdmitter],
    external_storage: Storage,
    key_scores: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    """Prefetch into the inclusive cache with an external tier below storage.

    ``storage`` owns every key's score, and the cache ranks by timestamp.
    Look up keys missing from both cache and storage in ``external_storage``,
    and spill keys evicted by storage into that external tier.

    Only admitted keys are inserted into the cache.  Non-admitted keys get
    slot_indices = -1 and their positions (in the unique_keys array) are
    returned so the forward pass can lazily initialize their embeddings.

    Index spaces: ``unique_*`` arrays are indexed by position in the unique
    batch; everything after the cache lookup is over the *misses* only, indexed
    by miss number, and ``miss_pos`` maps a miss number back to its position
    in the unique batch.

    Returns (slot_indices, non_admitted_positions).
    """
    with torch.cuda.nvtx.range("_prefetch_inclusive_cache_path"):
        device = unique_keys.device
        state = cache._state

        if unique_keys.numel() == 0:
            empty = torch.empty(0, dtype=torch.int64, device=device)
            return empty, None

        # 1. Lookup and pin hits in the main or overflow table.
        with torch.cuda.nvtx.range("op:cache_lookup"):
            _, founds, cache_indices = cache.lookup(
                unique_keys, unique_table_ids, pin=True
            )
        slot_indices = cache_indices.clone()

        # 2. Storage is the only place scores live: a key-only lookup of *every*
        # key -- hits included, and even when nothing missed -- updates its score
        # there without moving a value. The cache only ranks by timestamp.
        # ``score_input`` is what the storage's score is made from, chosen once
        # here and carried with the keys from now on; ``accumulated_frequency``
        # is only for admission below.
        score_input = score_source(
            storage._state.evict_strategy, accumulated_frequency, key_scores
        )
        with torch.cuda.nvtx.range("op:storage_find"):
            (_, _, _, _, _, st_founds, _, st_slots) = _find_keys(
                storage._state,
                unique_keys,
                unique_table_ids,
                score_input=score_input,
                compact_missing=False,
            )

        fused = can_exchange_rows(storage._state.buffers, state.buffers)

        # 3. Compact cache misses.
        with torch.cuda.nvtx.range("op:flagged_compact"):
            (
                num_miss,
                miss_pos,
                (
                    miss_keys,
                    miss_tids,
                    miss_freq,
                    miss_score_input,
                    miss_slots,
                ),
            ) = flagged_compact(
                ~founds,
                [
                    unique_keys,
                    unique_table_ids,
                    accumulated_frequency,
                    score_input,
                    st_slots,
                ],
            )
        if num_miss == 0:
            return slot_indices, None

        # 4. Where each miss lives: storage, the tier below it, or nowhere (new).
        # Step 8 reads storage rows directly into cache during victim write-back.
        # Rows missing from storage are staged in ``values``. Tables whose rows differ in width or
        # type between the tiers take the staged route for all of them.
        if not fused:
            values = _load_storage_values(storage, miss_slots, miss_tids)
        else:
            values = torch.empty(
                num_miss,
                state.buffers.max_value_dim,
                dtype=state.buffers.dtype,
                device=device,
            )

        # 5. Apply admission only to keys absent from both stores.
        in_storage = st_founds[miss_pos]
        in_next = _lookup_next_tier(
            external_storage, miss_keys, miss_tids, in_storage, values
        )
        is_new = ~(in_storage | in_next)
        admitted, non_admitted_positions = _admit_new_cache_keys(
            is_new,
            miss_keys,
            miss_tids,
            miss_freq,
            miss_score_input,
            miss_pos,
            slot_indices,
            storage._state.evict_strategy,
            admitter,
        )

        to_cache = in_storage | in_next | admitted
        with torch.cuda.nvtx.range("op:flagged_compact"):
            (
                num_cache,
                into_cache,
                (cache_keys, cache_tids, cache_pos),
            ) = flagged_compact(to_cache, [miss_keys, miss_tids, miss_pos])
        if num_cache == 0:
            return slot_indices, non_admitted_positions

        # 6. Collect and initialize the new rows. Storage also needs the rows
        # restored from the external tier.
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
        if num_adm > 0:
            initialized = _initialize_rows(
                state,
                initializer,
                adm_keys,
                adm_tids,
                padded_view,
                emb_dtype,
            ).values
            values[adm_rows] = initialized

        def insert_new_into_storage() -> None:
            if num_st > 0:
                with torch.cuda.nvtx.range("op:storage_insert"):
                    _insert_into_storage(
                        storage,
                        external_storage,
                        st_keys,
                        st_tids,
                        _select(values, into_storage, num_st == num_miss),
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
            # Everything below is indexed by miss number. The rows storage has go
            # directly into cache slots during victim write-back. Other rows
            # (new or from a lower tier) are staged in ``values``.
            miss_slot_of = torch.full((num_miss,), -1, dtype=torch.int64, device=device)
            miss_slot_of[into_cache] = cache_slots
            _exchange_with_storage(
                storage,
                external_storage,
                state.buffers,
                miss_slots,
                miss_slot_of,
                miss_tids,
                evicted_keys[:num_evicted],
                evicted_tids[:num_evicted],
                evicted_values[:num_evicted],
            )
            insert_new_into_storage()
            with torch.cuda.nvtx.range("op:store_to_flat"):
                state.buffers.store_from_padded(
                    miss_slot_of.masked_fill(in_storage, -1), miss_tids, values
                )
        else:
            if num_evicted > 0:
                _write_back_evicted(
                    storage,
                    external_storage,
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

        # 9. Counter & slot mapping
        cache.increment_counter(cache_slots, cache_tids)
        slot_indices[cache_pos] = cache_slots
        return slot_indices, non_admitted_positions
