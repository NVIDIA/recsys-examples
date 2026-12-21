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

from contextlib import nullcontext
from dataclasses import dataclass
from typing import Callable, ContextManager, Optional, Tuple, Union

import torch
from dynamicemb.dynamicemb_config import EvictedItemMode
from dynamicemb.initializer import MultiTableInitializer
from dynamicemb.key_value_table import (
    Cache,
    DynamicEmbCache,
    DynamicEmbStorage,
    DynamicEmbTableState,
    Storage,
    _append_evicted,
    _find_keys,
    _insert_and_evict_keys,
    _select,
    _exchange_with_storage,
    _write_back_evicted,
    eval_lookup,
    get_find_score_arg,
    get_insert_score_arg,
    score_source,
)
from dynamicemb.lookup.embedding_layout import EmbeddingLayout
from dynamicemb.optimizer import BaseDynamicEmbeddingOptimizer
from dynamicemb.state.mixed_dim_buffers import (
    PaddedBuffer,
    can_exchange_rows,
    padded_values,
)
from dynamicemb.state.storage_layout import CachePolicy, StorageLayout
from dynamicemb.state.table_access import table_section
from dynamicemb.state.table_execution import TableExecution
from dynamicemb.types import CopyMode, MultiTableAdmitter
from dynamicemb.utils import decode_table_values, gradient_dtype
from dynamicemb_extensions import (
    EvictStrategy,
    PaddedBufferView,
    expand_table_ids_cuda,
    flagged_compact,
    gather_embedding,
    gather_embedding_pooled,
    get_table_range,
    reduce_grads,
    segmented_unique_cuda,
    select_insert_failed_values,
)

# An output dist's allocator of a sequence lookup's rows (output_alloc): for
# (rows, columns, dtype), None (no buffer: the lookup allocates its own), or a
# buffer of those rows and the row of each key there (int32 [rows]), None when
# key i takes row i. The hierarchical dist places the rows in the order its
# GIN puts read and write them (shard/hier_output_dist.py, lookup_buffer).
OutputAlloc = Callable[
    [int, int, torch.dtype], Optional[Tuple[torch.Tensor, Optional[torch.Tensor]]]
]


def _copy_cuda_tensor_to_pinned_cpu(tensor: torch.Tensor) -> torch.Tensor:
    if not tensor.is_cuda:
        return tensor.detach().cpu()
    cpu = torch.empty(
        tuple(tensor.shape),
        dtype=tensor.dtype,
        device=torch.device("cpu"),
        pin_memory=True,
    )
    cpu.copy_(tensor.detach(), non_blocking=True)
    torch.cuda.current_stream(tensor.device).synchronize()
    return cpu


def _scalar_item(tensor: torch.Tensor):
    if not isinstance(tensor, torch.Tensor):
        return tensor
    if tensor.numel() != 1:
        raise ValueError(f"expected scalar tensor, got shape {tuple(tensor.shape)}")
    return _copy_cuda_tensor_to_pinned_cpu(tensor.reshape(1))[0].item()


def _bool_item(tensor: torch.Tensor) -> bool:
    return bool(_scalar_item(tensor))


def segmented_unique(
    keys: torch.Tensor,
    segment_range: torch.Tensor,
    evict_strategy: Optional[EvictStrategy] = None,
    frequency_counts: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Perform segmented unique operation on keys with segment_range.

    This function deduplicates keys within each table segment, using the
    GPU-accelerated segmented_unique_cuda kernel.

    Args:
        keys: Input key tensor (int64 or uint64)
        segment_range: Table boundary offsets where segment_range[i] is the
                       start index for table i (int64)
        evict_strategy: Optional eviction strategy (for LFU mode)
        frequency_counts: Optional input frequency counts per key

    Returns:
        Tuple of (unique_keys, reverse_indices, unique_keys_table_range,
                  output_scores, unique_size_per_table).
        unique_size_per_table is a CPU tensor of shape (num_tables,) with
        per-table unique counts; total unique count is its sum or
        unique_keys_table_range[-1].
    """
    with torch.cuda.nvtx.range("op:segmented_unique"):
        num_keys = keys.size(0)
        num_tables = segment_range.size(0) - 1
        device = keys.device

        if num_keys == 0:
            empty_keys = torch.empty(0, dtype=keys.dtype, device=device)
            empty_reverse_indices = torch.empty(0, dtype=torch.int64, device=device)
            d_table_range = torch.zeros(
                num_tables + 1, dtype=torch.int64, device=device
            )
            unique_size_per_table = torch.zeros(
                num_tables, dtype=torch.int64, device="cpu"
            )
            return (
                empty_keys,
                empty_reverse_indices,
                d_table_range,
                None,
                unique_size_per_table,
            )

        is_lfu_enabled = (
            evict_strategy == EvictStrategy.KLfu if evict_strategy else False
        )
        need_frequency_output = is_lfu_enabled or frequency_counts is not None

        input_frequencies = None
        if frequency_counts is not None:
            input_frequencies = frequency_counts
        elif need_frequency_output:
            input_frequencies = torch.empty(0, dtype=torch.int64, device=device)

        (
            _num_uniques,
            unique_keys,
            reverse_indices,
            table_offsets,
            freq_counters,
        ) = segmented_unique_cuda(keys, segment_range, num_tables, input_frequencies)

        table_offsets_cpu = _copy_cuda_tensor_to_pinned_cpu(table_offsets)
        total_unique = table_offsets_cpu[num_tables].item()
        unique_size_per_table = (
            table_offsets_cpu[1 : num_tables + 1] - table_offsets_cpu[0:num_tables]
        )

        unique_keys_out = unique_keys[:total_unique]

        output_scores = None
        if need_frequency_output and total_unique > 0:
            output_scores = freq_counters[:total_unique]

        return (
            unique_keys_out,
            reverse_indices,
            table_offsets,
            output_scores,
            unique_size_per_table,
        )


def largest_score_per_unique_key(
    scores: torch.Tensor, reverse_indices: torch.Tensor, num_unique: int
) -> torch.Tensor:
    """The score of each unique key: the largest of those its occurrences had.

    ``reverse_indices[i]`` is the unique key that input key ``i`` was merged
    into; a key that was not repeated keeps its own score.
    """
    unique_scores = torch.zeros(num_unique, dtype=torch.int64, device=scores.device)
    return unique_scores.scatter_reduce_(
        0, reverse_indices, scores, reduce="amax", include_self=False
    )


@dataclass
class SequencePrefetch:
    """Fill one output row per input key from cache slots during inline prefetch.

    After gathering hits or freshly initialized rows, ``pending_rows`` gives
    forward the remaining slots.
    Negative entries mark completed rows. With ``None``, forward gathers every row.
    """

    output: torch.Tensor
    reverse_indices: Optional[torch.Tensor] = None
    pending_rows: Optional[torch.Tensor] = None


@dataclass
class PrefetchState:
    unique_keys: torch.Tensor
    reverse_indices: torch.Tensor
    unique_table_ids: torch.Tensor
    lfu_accumulated_frequency: torch.Tensor
    table_num: int
    emb_dtype: torch.dtype
    storage_layout: StorageLayout
    # The table whose hash slots ``slot_indices`` are: the cache when HBM caches, else
    # the storage. Its counter pins them and its state is what they address.
    slot_owner: Union[Cache, Storage]
    slot_indices: Optional[torch.Tensor]
    # Value-buffer row per key -- what forward and backward both address values
    # with. It differs from ``slot_indices`` for a table that stores a row per
    # key (a storage): rows are handed out densely while slots come from the
    # key's hash, and the key map of a table that never evicts is deliberately
    # larger than its value buffer, so indexing values by slot would read past the
    # end of it. A cache points this at the slot tensor itself rather than leaving it unset, so a
    # consumer never has to ask which of the two it is holding. Anything indexed
    # by hash slot (the ref counter) uses ``slot_indices``.
    value_row_indices: Optional[torch.Tensor] = None
    non_admitted_positions: Optional[torch.Tensor] = None
    # One int64 per unique key, for tables that take a score per key.
    unique_scores: Optional[torch.Tensor] = None
    # The key_map_generation (rehash count) of the table state the slots were found in: a later
    # prefetch may expand it before this batch's backward runs.
    key_map_generation: int = 0
    table_gate: Optional[Callable[[], ContextManager]] = None
    # Optional output destination. Only inline prefetch can have filled rows.
    # With no pending-row mask, forward reads every value from its current slot.
    sequence_output: Optional[torch.Tensor] = None
    sequence_pending_rows: Optional[torch.Tensor] = None

    # Explicit placement can finish its value transfer on a different stream.
    placement_ready: Optional[torch.cuda.Event] = None

    execution: Optional[TableExecution] = None

    def wait_on(self, stream: torch.cuda.Stream) -> None:
        if self.placement_ready is not None:
            stream.wait_event(self.placement_ready)

    def record_stream(self, stream: torch.cuda.Stream) -> None:
        """Marks the per-batch tensors used on ``stream``: a prefetch pipeline
        makes them on its own stream, and the forward that takes them and its
        backward read them on another, past the point where the caching
        allocator would otherwise hand their blocks to the next prefetch."""
        for tensor in (
            self.unique_keys,
            self.reverse_indices,
            self.unique_table_ids,
            self.lfu_accumulated_frequency,
            self.slot_indices,
            self.value_row_indices,
            self.non_admitted_positions,
            self.unique_scores,
            self.sequence_output,
            self.sequence_pending_rows,
        ):
            if tensor is not None:
                tensor.record_stream(stream)


def refresh_slots_after_rehash(state: DynamicEmbTableState, batch) -> None:
    """Bring a batch's slots up to date if a rehash moved its keys.

    ``batch`` is anything that holds what a prefetch found: a ``PrefetchState``,
    or the ``ctx`` of ``DynamicEmbeddingFunction`` that took it over (``unique_keys``,
    ``unique_table_ids``, ``slot_indices``, ``key_map_generation``). If ``state`` has
    rehashed since (a later batch's prefetch may have, before this one's backward or
    its no-grad forward), the keys are looked up again, read only (their ref counts
    kept them in the table), and ``batch.slot_indices`` and
    ``batch.key_map_generation`` are replaced. A key the prefetch did not admit stays
    without a slot. Value rows do not move: a storage keeps each key's row through a
    rehash, and a cache does not rehash.
    """
    if batch.key_map_generation == state.key_map_generation:
        return
    # Only a table that stores a row per key keeps its value rows through a
    # rehash (``use_rows_``). Without it the row is the slot and the value moves
    # with the key, so ``value_row_indices`` would go stale too: not handled here.
    assert state.key_index_map.use_rows_, (
        "a rehash since the prefetch is only handled for a table that stores a "
        "value row per key (DynamicEmbStorage); a cache does not rehash"
    )
    slots = _find_keys(
        state,
        batch.unique_keys,
        batch.unique_table_ids,
        const_lookup=True,
        return_slots=True,
    )[-1]
    batch.slot_indices = torch.where(batch.slot_indices >= 0, slots, batch.slot_indices)
    batch.key_map_generation = state.key_map_generation


def _padded_buffer_view(storage: Storage) -> PaddedBufferView:
    """The dims of the padded rows ``storage`` hands out, for the whole batch.

    Per-table embedding dims (on the CUDA device) let the padded-buffer kernels place each
    row's optimizer state at the max_emb_dim offset using the row's own width.
    ``all_dims_vec4`` must reflect per-table dims, not just max_emb_dim: a vec4 store on a
    row whose edim % 4 != 0 would run past its m region into v. ``storage.all_dims_vec4()``
    is the per-table-correct flag used by load/store too.
    """
    return PaddedBufferView(
        storage.embedding_dims(on_device=True),
        storage.max_embedding_dim(),
        storage.max_value_dim(),
        storage.all_dims_vec4(),
    )


def _apply_admission(
    missing_keys: torch.Tensor,
    missing_indices: torch.Tensor,
    missing_table_ids: torch.Tensor,
    missing_scores: Optional[torch.Tensor],
    values: PaddedBuffer,
    unique_keys: torch.Tensor,
    unique_table_ids: torch.Tensor,
    freq_for_admission: Optional[torch.Tensor],
    admitter: Optional[MultiTableAdmitter],
    scores_are_frequencies: bool = False,
) -> Tuple[
    torch.Tensor, Optional[torch.Tensor], torch.Tensor, torch.Tensor, torch.Tensor
]:
    """Apply admission filtering for missing keys.

    If an admission strategy is active, runs ``non_admitted_initializer`` over
    the rows it rejects when the strategy asked for one, then filters
    keys/scores/table_ids/indices to only the admitted subset.

    Returns (keys_to_insert, scores_to_insert, table_ids_to_insert,
             positions_in_unique, indices_to_init) where indices_to_init are
    the positions in values that the caller should initialize with its
    embeddings initializer. Every missing row is covered exactly once: the
    non-admitted ones drop out of indices_to_init exactly when this function
    has already run the strategy's own initializer over them.
    """
    with torch.cuda.nvtx.range("_apply_admission"):
        if admitter is None or missing_keys.numel() == 0:
            return (
                missing_keys,
                missing_scores,
                missing_table_ids,
                missing_indices,
                missing_indices,
            )

        admit_mask = admitter.admit(missing_keys, missing_table_ids, freq_for_admission)
        if (
            scores_are_frequencies
            and freq_for_admission is not None
            and missing_scores is not None
        ):
            # An LFU score is a frequency, and the admitter hands back each key's
            # running total in the frequencies it was given.
            missing_scores = freq_for_admission
        non_admitted_initializer = admitter.non_admitted_initializer

        non_admitted_mask = ~admit_mask
        with torch.cuda.nvtx.range("op:flagged_compact"):
            _, _, (non_admitted_indices,) = flagged_compact(
                non_admitted_mask, [missing_indices]
            )
        if non_admitted_initializer is not None and non_admitted_indices.numel() > 0:
            with torch.cuda.nvtx.range("op:initializer"):
                non_admitted_initializer(
                    values.emb(),
                    # Alongside ``values``, which is why these are the whole
                    # unique vectors and not the missing slice; the rows to
                    # write come last.
                    unique_keys,
                    unique_table_ids,
                    non_admitted_indices,
                )

        with torch.cuda.nvtx.range("op:flagged_compact"):
            (
                _,
                _,
                (
                    keys_to_insert,
                    positions_in_unique,
                    table_ids_to_insert,
                    scores_to_insert,
                ),
            ) = flagged_compact(
                admit_mask,
                [missing_keys, missing_indices, missing_table_ids, missing_scores],
            )
        # Whoever owns the non-admitted rows was settled at construction. When
        # the strategy asked for its own initializer the table's only has to
        # cover the admitted rows; otherwise it has to cover every miss, or the
        # non-admitted rows reach the forward holding whatever
        # ``storage.find`` left in its ``torch.empty`` value buffer.
        indices_to_init = (
            positions_in_unique
            if non_admitted_initializer is not None
            else missing_indices
        )

        return (
            keys_to_insert,
            scores_to_insert,
            table_ids_to_insert,
            positions_in_unique,
            indices_to_init,
        )


def _load_storage_values(
    storage: DynamicEmbStorage,
    slots: torch.Tensor,
    miss_tids: torch.Tensor,
) -> torch.Tensor:
    """Values of the misses, from the rows a key-only storage lookup found.

    A miss storage lacks has a -1 row, which the load skips: its row is left
    unwritten.
    """
    st = storage._state
    rows = slots
    return st.buffers.load_to_padded(rows, miss_tids, copy_mode=CopyMode.VALUE)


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


def _initialize_rows(
    state,
    initializer: MultiTableInitializer,
    keys: torch.Tensor,
    table_ids: torch.Tensor,
    padded_view: PaddedBufferView,
    emb_dtype: torch.dtype,
) -> PaddedBuffer:
    """Fresh ``[len(keys), max_value_dim]`` rows: initialized embedding, reset optimizer state."""
    n = keys.numel()
    rows = PaddedBuffer.empty(padded_view, n, emb_dtype, keys.device)
    with torch.cuda.nvtx.range("op:initializer"):
        initializer(
            rows.emb(),
            keys,
            table_ids,
            torch.arange(n, dtype=torch.int64, device=keys.device),
        )
    if rows.has_state:
        state.optimizer.reset_optimizer_states(
            rows.state(), emb_dims=padded_view.emb_dims[table_ids]
        )
    return rows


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


def _prefetch_hbm_direct_path(
    storage: DynamicEmbStorage,
    unique_keys: torch.Tensor,
    unique_table_ids: torch.Tensor,
    padded_view: PaddedBufferView,
    initializer: MultiTableInitializer,
    evict_strategy: Optional[EvictStrategy],
    accumulated_frequency: Optional[torch.Tensor],
    admitter: Optional[MultiTableAdmitter],
    key_scores: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]:
    """HBM-direct prefetch with counter protection.

    Only admitted keys are inserted.  Non-admitted keys get slot_indices = -1
    and their positions are returned for lazy initialization at forward time.

    Returns ``(slot_indices, non_admitted_positions, value_row_indices)``. The
    two index spaces are kept apart because they can differ:
    ``slot_indices`` addresses the hash table (and the ref counter beside it),
    ``value_row_indices`` addresses the flat value buffer. Growable storage stores a
    row per key, so they differ: rows are handed out densely while slots come
    from the key's hash, and the key map of a table that never evicts is sized
    ``1 / load factor`` times the value buffer, so a slot can point past the end
    of it. A table whose row is its slot returns the slot tensor itself as the
    rows, so the caller always gets something it can address values with.
    """
    with torch.cuda.nvtx.range("_prefetch_hbm_direct_path"):
        state = storage._state
        device = unique_keys.device
        h_num_total = unique_keys.numel()

        if h_num_total == 0:
            empty = torch.empty(0, dtype=torch.int64, device=device)
            return empty, None, empty

        with torch.cuda.nvtx.range("op:storage_find"):
            (
                h_num_missing,
                missing_keys,
                missing_indices,
                missing_table_ids,
                missing_scores,
                _,
                _,
                indices,
                slot_indices,
            ) = _find_keys(
                state,
                unique_keys,
                unique_table_ids,
                score_input=score_source(
                    state.evict_strategy, accumulated_frequency, key_scores
                ),
                return_slots=True,
            )

        # ``indices`` are rows for a table that stores them, hash slots otherwise,
        # and ``slot_indices`` the hash slots either way (the same tensor when the
        # row is the slot). The ref counter is keyed by slot. Its kernel skips
        # the missing keys' slots (-1), so the found ones need no compaction
        # (nor its sync).
        storage.increment_counter(slot_indices, unique_table_ids)

        # Values are addressed by row, the counter by slot: a storage stores a row
        # per key, so these are different tensors and both are kept up to date.
        rows = indices

        if h_num_missing == 0:
            return slot_indices, None, rows

        # Determine admission for missing keys
        non_admitted_positions: Optional[torch.Tensor] = None

        if admitter is not None:
            freq_for_admission = (
                accumulated_frequency[missing_indices]
                if accumulated_frequency is not None
                else None
            )
            admit_mask = admitter.admit(
                missing_keys, missing_table_ids, freq_for_admission
            )
            if (
                freq_for_admission is not None
                and missing_scores is not None
                and state.evict_strategy == EvictStrategy.KLfu
            ):
                # An LFU score is a frequency: the admitter hands back each key's
                # running total in the frequencies it was given.
                missing_scores = freq_for_admission

            admitted_keys = missing_keys[admit_mask]
            admitted_tids = missing_table_ids[admit_mask]
            admitted_scores = (
                missing_scores[admit_mask] if missing_scores is not None else None
            )
            admitted_unique_positions = missing_indices[admit_mask]

            non_admit = ~admit_mask
            if non_admit.any():
                non_admitted_positions = missing_indices[non_admit]
        else:
            admitted_keys = missing_keys
            admitted_tids = missing_table_ids
            admitted_scores = missing_scores
            admitted_unique_positions = missing_indices

        # Initialize and insert admitted keys
        if admitted_keys.numel() > 0:
            n_admitted = admitted_keys.numel()
            init_buffer = PaddedBuffer.empty(
                padded_view, n_admitted, state.buffers.dtype, device
            )
            init_values = init_buffer.values
            init_idx = torch.arange(n_admitted, dtype=torch.int64, device=device)
            with torch.cuda.nvtx.range("op:initializer"):
                initializer(
                    init_buffer.emb(),
                    admitted_keys,
                    admitted_tids,
                    init_idx,
                )

            if init_buffer.has_state:
                state.optimizer.reset_optimizer_states(
                    init_buffer.state(),
                    emb_dims=padded_view.emb_dims[admitted_tids],
                )

            score_arg = get_insert_score_arg(state, n_admitted, device, admitted_scores)
            with torch.cuda.nvtx.range("op:storage_insert"):
                # HBM-direct is a last tier: this insert may evict, and the
                # victims are dropped here (unlike the cache path, which spills
                # to storage). Retain them when configured -- this is the
                # forward-path analogue of the _insert_key_values collection.
                if EvictedItemMode.RETAIN_KEY in state.evicted_item_mode:
                    (
                        new_indices,
                        num_evicted,
                        evicted_keys,
                        evicted_table_ids,
                        new_slots,
                    ) = state.key_index_map.insert(
                        admitted_keys,
                        admitted_tids,
                        score_arg,
                        collect_evicted=True,
                        return_slots=True,
                    )
                    _append_evicted(state, evicted_keys, evicted_table_ids, num_evicted)
                else:
                    new_indices, new_slots = state.key_index_map.insert(
                        admitted_keys,
                        admitted_tids,
                        score_arg,
                        return_slots=True,
                    )
            # The insert returns rows, and the slots as well. Keep both: the
            # counter is indexed by slot, the value buffer by row.
            new_rows = new_indices
            with torch.cuda.nvtx.range("op:store_to_flat"):
                state.buffers.store_from_padded(new_rows, admitted_tids, init_values)

            # Keys the insert could not place (-1) are skipped by the kernel.
            storage.increment_counter(new_slots, admitted_tids)

            slot_indices[admitted_unique_positions] = new_slots
            rows[admitted_unique_positions] = new_rows

        # Non-admitted keys: ensure slot_indices = -1
        if non_admitted_positions is not None:
            slot_indices[non_admitted_positions] = -1
            rows[non_admitted_positions] = -1

        return slot_indices, non_admitted_positions, rows


def dynamicemb_prefetch(
    indices: torch.Tensor,
    offsets: torch.Tensor,
    cache: Optional[Cache],
    storage: Storage,
    storage_layout: StorageLayout,
    feature_offsets: torch.Tensor,
    initializer: MultiTableInitializer,
    forward_stream: Optional[torch.cuda.Stream] = None,
    evict_strategy=None,
    frequency_counters: Optional[torch.Tensor] = None,
    admitter: Optional[MultiTableAdmitter] = None,
    external_storage: Optional[Storage] = None,
    scores: Optional[torch.Tensor] = None,
    table_gate: Optional[Callable[[], ContextManager]] = None,
    sequence_output: Optional[torch.Tensor] = None,
    *,
    prefill_sequence_hits: bool = False,
    pending_prefetches: int = 0,
    execution: Optional[TableExecution] = None,
) -> PrefetchState:
    """Unified prefetch for all storage types (cache, HBM-direct, generic).

    ``storage_layout`` says where the values are (see :class:`StorageLayout`); its
    ``cache_policy`` says what a cache sits on: under NINE, ``storage`` is the
    external store itself and ``external_storage`` is unused.

    Returns a PrefetchState containing unique embeddings + optimizer states
    and the metadata needed by forward/backward.

    ``scores`` are one int64 per key, for tables that take a score per key. They
    follow the keys through the dedup on a channel of their own, beside the
    frequency counters: where a key repeats in the batch, the largest of its
    scores is the one the table gets.

    ``table_gate`` is what an erase running beside the training takes too (see
    ``async_erase.TableAccessGate``). Prefetch holds it while it reads or changes the
    tables -- from the expansion through the find and the counter increment -- so
    that a key it found is pinned before an erase can look at it. The generic
    (DEFAULT) path finds and inserts its keys in forward and writes them back in
    backward instead, so the gate goes with the returned state and those take it too.
    """
    with torch.cuda.nvtx.range("dynamicemb_prefetch"):
        table_num = feature_offsets.numel() - 1
        assert table_num != 0
        emb_dtype = storage.embedding_dtype()
        padded_view = _padded_buffer_view(storage)

        evict_strat = EvictStrategy(evict_strategy.value) if evict_strategy else None
        # todo: double check
        frequency_counts_int64 = None
        if frequency_counters is not None:
            frequency_counts_int64 = frequency_counters.long()

        exclusive = getattr(table_gate, "exclusive_unique", False) is True
        refill_stream = None
        if (
            forward_stream is not None
            and exclusive
            and getattr(table_gate, "ordered_refill", False) is True
            and isinstance(storage, DynamicEmbStorage)
            and storage._state.buffers._separate_refill
            and isinstance(cache, DynamicEmbCache)
            and external_storage is None
            and storage_layout.cache_policy == CachePolicy.INCLUSIVE
        ):
            from dynamicemb.lookup.inclusive_cache_path import placement_enabled

            if placement_enabled(cache, storage, admitter, True):
                refill_stream = storage._state.buffers.refill_stream()
        if refill_stream is None and hasattr(storage, "collect_table_sizes"):
            storage.collect_table_sizes(non_blocking=True)

        indices_table_range = get_table_range(offsets, feature_offsets)
        (
            unique_keys,
            reverse_indices,
            unique_indices_table_range,
            lfu_accumulated_frequency,
            unique_size_per_table,
        ) = segmented_unique(
            indices,
            indices_table_range,
            evict_strat,
            frequency_counts_int64,
        )
        unique_scores = (
            None
            if scores is None
            else largest_score_per_unique_key(
                scores, reverse_indices, unique_keys.numel()
            )
        )

        unique_table_ids = expand_table_ids_cuda(
            unique_indices_table_range,
            unique_keys.numel(),
        )

        slot_indices = None
        non_admitted_positions = None
        value_row_indices = None
        key_map_generation = 0
        sequence = (
            SequencePrefetch(sequence_output, reverse_indices)
            if prefill_sequence_hits and sequence_output is not None
            else None
        )

        section = (
            table_gate(refill_stream=refill_stream)
            if refill_stream is not None
            else table_section(table_gate)
        )
        # Validation and unique preprocessing have not changed table contents.
        # Growth and placement can mutate rows even if the batch never queues.
        guard = execution.submission() if execution is not None else nullcontext()
        with guard, section as placement_ready:
            if refill_stream is not None:
                # A growth estimate read by the CPU must reflect previous table metadata.
                storage.collect_table_sizes(non_blocking=False)
            if hasattr(storage, "expand_if_need"):
                storage.expand_if_need(unique_size_per_table)

            if storage_layout.caching:
                if storage_layout.cache_policy == CachePolicy.NINE:
                    # Imported here: the path module imports helpers from this one.
                    from dynamicemb.lookup.nine_cache_path import (
                        prefetch_nine_cache_path,
                    )

                    (
                        slot_indices,
                        non_admitted_positions,
                    ) = prefetch_nine_cache_path(
                        cache,
                        storage,
                        unique_keys,
                        unique_table_ids,
                        padded_view,
                        emb_dtype,
                        initializer,
                        evict_strat,
                        lfu_accumulated_frequency,
                        admitter,
                        key_scores=unique_scores,
                    )
                elif external_storage is None:
                    # Imported here because the path uses shared helpers from this module.
                    from dynamicemb.lookup.inclusive_cache_path import (
                        prefetch_inclusive_cache_path,
                    )

                    (
                        slot_indices,
                        non_admitted_positions,
                    ) = prefetch_inclusive_cache_path(
                        cache,
                        storage,
                        unique_keys,
                        unique_table_ids,
                        padded_view,
                        emb_dtype,
                        initializer,
                        lfu_accumulated_frequency,
                        admitter,
                        key_scores=unique_scores,
                        sequence=sequence,
                        exclusive_unique=exclusive,
                        # Four batches already queued gives the depth-five schedule.
                        read_ahead=forward_stream is not None and pending_prefetches >= 4,
                        refill_stream=refill_stream,
                    )
                else:
                    (
                        slot_indices,
                        non_admitted_positions,
                    ) = _prefetch_inclusive_cache_path(
                        cache,
                        storage,
                        unique_keys,
                        unique_table_ids,
                        padded_view,
                        emb_dtype,
                        initializer,
                        lfu_accumulated_frequency,
                        admitter,
                        external_storage,
                        key_scores=unique_scores,
                    )
                # The cache addresses its own value buffer by cache slot: a cache is
                # never NO_EVICTION (it enables overflow, which NO_EVICTION rejects
                # at construction), so the two index spaces coincide here.
                value_row_indices = slot_indices
            elif storage_layout.hbm_direct:
                (
                    slot_indices,
                    non_admitted_positions,
                    value_row_indices,
                ) = _prefetch_hbm_direct_path(
                    storage,
                    unique_keys,
                    unique_table_ids,
                    padded_view,
                    initializer,
                    evict_strat,
                    lfu_accumulated_frequency,
                    admitter,
                    key_scores=unique_scores,
                )
                key_map_generation = storage._state.key_map_generation

        # A custom guard may provide exclusion without publishing a CUDA
        # event. Record this batch after its guard has released the stream.
        if not isinstance(placement_ready, torch.cuda.Event):
            placement_ready = torch.cuda.current_stream(indices.device).record_event()

        return PrefetchState(
            unique_keys=unique_keys,
            reverse_indices=reverse_indices,
            unique_table_ids=unique_table_ids,
            lfu_accumulated_frequency=lfu_accumulated_frequency,
            table_num=table_num,
            emb_dtype=emb_dtype,
            slot_indices=slot_indices,
            storage_layout=storage_layout,
            slot_owner=cache if storage_layout.caching else storage,
            non_admitted_positions=non_admitted_positions,
            unique_scores=unique_scores,
            value_row_indices=value_row_indices,
            key_map_generation=key_map_generation,
            table_gate=table_gate,
            placement_ready=placement_ready,
            execution=execution,
            sequence_output=sequence_output,
            sequence_pending_rows=sequence.pending_rows if sequence else None,
        )


def dynamicemb_eval_forward(
    indices: torch.Tensor,
    offsets: torch.Tensor,
    cache: Optional[Cache],
    storage: Storage,
    feature_offsets: torch.Tensor,
    output_dtype: torch.dtype,
    initializer: MultiTableInitializer,
    layout: EmbeddingLayout,
    evict_strategy=None,
    frequency_counters: Optional[torch.Tensor] = None,
    pooling_weights: Optional[torch.Tensor] = None,
    output_alloc: Optional[OutputAlloc] = None,
) -> torch.Tensor:
    """Eval-only forward for all storage configurations (no autograd).

    A sequence lookup's rows go where ``output_alloc`` says, if it has a
    buffer for them (a call on the hierarchical dist whose lookup a pipeline
    runs in eval mode), converted to ``output_dtype`` on the way.
    """
    with torch.cuda.nvtx.range("dynamicemb_eval_forward"):
        table_num = feature_offsets.numel() - 1
        assert table_num != 0

        is_pooling = layout.is_pooling

        evict_strat = EvictStrategy(evict_strategy.value) if evict_strategy else None

        indices_table_range = get_table_range(offsets, feature_offsets)

        if not is_pooling:
            table_ids = expand_table_ids_cuda(
                indices_table_range,
                indices.numel(),
            )
            frequency_counts_int64 = (
                frequency_counters.long() if frequency_counters is not None else None
            )
            output_embs = eval_lookup(
                storage,
                indices,
                table_ids,
                initializer,
                cache=cache,
            )
            # Decode first: the allocator's copies below only convert dtypes, so
            # an fp8 table's stored codes (256x the weights) would be copied out.
            # Always: for any other table this is a ``.to`` that returns the
            # tensor itself when the dtype already matches.
            output_embs = decode_table_values(output_embs, output_dtype)
            alloc = (
                output_alloc(*layout.sequence_shape(), output_dtype)
                if output_alloc is not None
                else None
            )
            if alloc is not None:
                out, out_rows = alloc
                if out_rows is None:
                    return out.copy_(output_embs)
                return out.index_copy_(0, out_rows.long(), output_embs.to(out.dtype))
            return output_embs

        frequency_counts_int64 = (
            frequency_counters.long() if frequency_counters is not None else None
        )

        (
            unique_indices,
            reverse_indices,
            unique_indices_table_range,
            lfu_accumulated_frequency,
            unique_size_per_table,
        ) = segmented_unique(
            indices,
            indices_table_range,
            evict_strat,
            frequency_counts_int64,
        )

        unique_table_ids = expand_table_ids_cuda(
            unique_indices_table_range,
            unique_indices.numel(),
        )

        unique_embs = eval_lookup(
            storage,
            unique_indices,
            unique_table_ids,
            initializer,
            cache=cache,
        )

        output_embs = torch.empty(
            *layout.pooled_shape(),
            dtype=output_dtype,
            device=indices.device,
        )
        gather_embedding_pooled(
            unique_embs,
            output_embs,
            reverse_indices,
            offsets,
            layout.pooling_mode,
            layout.total_D,
            layout.batch_size,
            layout.D_offsets,
            layout.max_D,
            pooling_weights,
            layout.feature_dims_vec4,
        )
        return output_embs


def _generic_forward_path(
    storage: Storage,
    optimizer: BaseDynamicEmbeddingOptimizer,
    unique_keys: torch.Tensor,
    unique_table_ids: torch.Tensor,
    padded_view: PaddedBufferView,
    emb_dtype: torch.dtype,
    initializer: MultiTableInitializer,
    evict_strategy: Optional[EvictStrategy],
    accumulated_frequency: Optional[torch.Tensor],
    admitter: Optional[MultiTableAdmitter],
    key_scores: Optional[torch.Tensor] = None,
) -> Tuple[PaddedBuffer, torch.Tensor]:
    """Standalone forward for generic (DEFAULT) storage mode.

    Does storage.find + admission + init + insert
    in a single pass with no PrefetchState.

    Returns (unique_values, persisted_unique_indices). The latter is an int64
    vector of row indices into the unique-key tensors for keys that are stored
    in ``storage`` after this forward (lookup hit or admitted insert). Used in
    backward to ``storage.insert(..., preserve_existing=True)`` only for those
    rows, without compacting via a boolean mask again.
    """
    with torch.cuda.nvtx.range("_generic_forward_path"):
        device = unique_keys.device
        unique_keys.numel()

        with torch.cuda.nvtx.range("op:storage_find"):
            (
                h_num_missing,
                missing_keys,
                missing_indices,
                missing_table_ids,
                missing_scores,
                founds,
                _,
                found_values,
            ) = storage.find(
                unique_keys,
                unique_table_ids,
                CopyMode.VALUE,
                # The one input the table's score is made from, positionally: an
                # external store keeps its own name for the parameter.
                score_source(evict_strategy, accumulated_frequency, key_scores),
            )

        # Ours return the rows as a PaddedBuffer, an external storage a tensor.
        unique_values = (
            found_values
            if isinstance(found_values, PaddedBuffer)
            else PaddedBuffer(found_values, padded_view)
        )
        key_persisted = founds.clone()

        if h_num_missing == 0:
            n = unique_keys.numel()
            if n == 0:
                persisted_unique_indices = torch.empty(
                    0, dtype=torch.int64, device=device
                )
            else:
                persisted_unique_indices = torch.arange(
                    n, device=device, dtype=torch.int64
                )
            return unique_values, persisted_unique_indices

        freq_for_admission = (
            accumulated_frequency[missing_indices]
            if admitter is not None and accumulated_frequency is not None
            else None
        )
        (
            keys_to_insert,
            scores_to_insert,
            table_ids_to_insert,
            positions_in_unique,
            indices_to_init,
        ) = _apply_admission(
            missing_keys,
            missing_indices,
            missing_table_ids,
            missing_scores,
            unique_values,
            unique_keys,
            unique_table_ids,
            freq_for_admission,
            admitter,
            scores_are_frequencies=evict_strategy == EvictStrategy.KLfu,
        )

        if indices_to_init.numel() > 0:
            with torch.cuda.nvtx.range("op:initializer"):
                initializer(
                    unique_values.emb(),
                    unique_keys,
                    unique_table_ids,
                    indices_to_init,
                )

        if unique_values.has_state:
            optimizer.reset_optimizer_states(
                unique_values.state(),
                indices=missing_indices,
                emb_dims=padded_view.emb_dims[missing_table_ids],
            )

        values_to_insert = unique_values.values[positions_in_unique]

        with torch.cuda.nvtx.range("op:storage_insert"):
            storage.insert(
                keys_to_insert,
                table_ids_to_insert,
                values_to_insert,
                scores_to_insert,
            )
        key_persisted[positions_in_unique] = True
        with torch.cuda.nvtx.range("op:flagged_compact"):
            _, persisted_unique_indices, _ = flagged_compact(
                key_persisted, [unique_keys]
            )
        return unique_values, persisted_unique_indices


def release_slot_pins(
    slot_owner: Union[Cache, Storage],
    slot_indices: torch.Tensor,
    unique_table_ids: torch.Tensor,
) -> None:
    """Undo the ref-counter pins that prefetch took on ``slot_indices``.

    The counter sits beside the hash table of ``slot_owner`` (the cache or the
    storage that served the batch), and is indexed by hash slot (not by value row). Called by
    backward, or by a forward that has no backward (no autograd graph).
    """
    slot_owner.decrement_counter(slot_indices, unique_table_ids)


def release_batch_pins(batch):
    # Only HBM-direct storage can migrate pinned slots. Its physical value
    # rows stay put. Protect the relookup and decrement as one map operation.
    owner = batch.slot_owner
    with table_section(batch.table_gate if isinstance(owner, DynamicEmbStorage) else None):
        refresh_slots_after_rehash(owner._state, batch)
        release_slot_pins(owner, batch.slot_indices, batch.unique_table_ids)


def write_back_generic(
    storage: Storage,
    keys: torch.Tensor,
    table_ids: torch.Tensor,
    values: torch.Tensor,
) -> None:
    """Backward's write-back on the generic path: the updated rows of the keys forward
    found or inserted, scores left as they are.

    A ``DynamicEmbStorage`` pins no slot here, so between forward and backward an erase
    may have taken a key: its update is dropped rather than inserted again, since a
    ``CONST`` insert would give it a score of 0 and evict a live key to make room.
    Other storages keep their own ``insert(preserve_existing=True)``.

    No host sync: a missing key's row is set to -1, which the store skips."""
    if not isinstance(storage, DynamicEmbStorage):
        storage.insert(keys, table_ids, values, preserve_existing=True)
        return
    if keys.numel() == 0:
        return
    state = storage._state
    km = state.key_index_map
    if keys.dtype != km.key_type:
        keys = keys.to(km.key_type)
    score_arg = get_find_score_arg(state, keys.numel(), keys.device, const_lookup=True)
    if getattr(km, "enable_overflow_", False):
        _, founds, rows = km.lookup_with_overflow(keys, table_ids, score_arg)
    else:
        _, founds, rows = km.lookup(keys, table_ids, score_arg)
    state.buffers.store_from_padded(torch.where(founds, rows, -1), table_ids, values)


class DynamicEmbeddingFunction(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        prefetch_state: PrefetchState,
        offsets: torch.Tensor,
        cache: Optional[Cache],
        storage: Storage,
        output_dtype: torch.dtype,
        initializer: MultiTableInitializer,
        optimizer: BaseDynamicEmbeddingOptimizer,
        layout: EmbeddingLayout,
        admitter=None,
        evict_strategy=None,
        pooling_weights: Optional[torch.Tensor] = None,
        # Not read: a parameter that requires grad, so that autograd records the
        # op and runs its backward.
        empty_tensor: Optional[torch.Tensor] = None,
        # Allocates the sequence output; an output dist may provide it (the
        # hierarchical dist puts it in a window its node peers read in place,
        # each key's row where its row map says).
        output_alloc: Optional[OutputAlloc] = None,
    ):
        with torch.cuda.nvtx.range("DynamicEmbeddingFunction.forward"):
            padded_view = _padded_buffer_view(storage)
            emb_dtype = storage.embedding_dtype()

            # pooling_weights is validated by the sole caller,
            # BatchedDynamicEmbeddingTablesV2.forward (pooling mode, dtype,
            # numel, and exclusivity with frequency_counters), and again by
            # TORCH_CHECK in gather_embedding_pooled / reduce_grads.
            is_pooling = layout.is_pooling

            use_counter = prefetch_state.slot_indices is not None
            # A sequence lookup whose rows all come from the table, at its own
            # dtype, loads each key's row straight into the output: no unique
            # rows to write and read back in between.
            direct = False
            if use_counter:
                state = prefetch_state.slot_owner._state
                direct = (
                    not is_pooling
                    and prefetch_state.non_admitted_positions is None
                    and output_dtype == state.buffers.dtype
                )
                if not direct:
                    with torch.cuda.nvtx.range("op:load_from_flat"):
                        # Value buffer: address by row (the slot, for a cache).
                        unique_embs = state.buffers.load_to_padded(
                            prefetch_state.value_row_indices,
                            prefetch_state.unique_table_ids,
                            copy_mode=CopyMode.EMBEDDING,
                        )
                if prefetch_state.non_admitted_positions is not None:
                    na = prefetch_state.non_admitted_positions
                    non_admitted_initializer = (
                        admitter.non_admitted_initializer
                        if admitter is not None
                        else None
                    )
                    with torch.cuda.nvtx.range("op:initializer"):
                        # Whichever initializer owns rejected rows was settled
                        # at construction, so this is one call either way.
                        (non_admitted_initializer or initializer)(
                            unique_embs[:, : padded_view.max_emb_dim],
                            prefetch_state.unique_keys,
                            prefetch_state.unique_table_ids,
                            na,
                        )
                unique_values = None
                persisted_unique_indices = None
            else:
                assert not prefetch_state.storage_layout.caching
                evict_strat = (
                    EvictStrategy(evict_strategy.value) if evict_strategy else None
                )
                with table_section(prefetch_state.table_gate):
                    unique_values, persisted_unique_indices = _generic_forward_path(
                        storage,
                        optimizer,
                        prefetch_state.unique_keys,
                        prefetch_state.unique_table_ids,
                        padded_view,
                        emb_dtype,
                        initializer,
                        evict_strat,
                        prefetch_state.lfu_accumulated_frequency,
                        admitter,
                        key_scores=prefetch_state.unique_scores,
                    )
                # find() was asked for CopyMode.VALUE, so a row here is
                # embedding ++ optimizer state; keep only the embedding.
                unique_embs = unique_values.emb()

            device = prefetch_state.unique_keys.device
            out_rows = None  # each key's output row, None: key i's is row i
            if is_pooling:
                output_embs = torch.empty(
                    *layout.pooled_shape(),
                    dtype=output_dtype,
                    device=device,
                )
                with torch.cuda.nvtx.range("op:gather_embedding"):
                    gather_embedding_pooled(
                        unique_embs,
                        output_embs,
                        prefetch_state.reverse_indices,
                        offsets,
                        layout.pooling_mode,
                        layout.total_D,
                        layout.batch_size,
                        layout.D_offsets,
                        layout.max_D,
                        pooling_weights,
                        layout.feature_dims_vec4,
                    )
            else:
                alloc = (
                    output_alloc(*layout.sequence_shape(), output_dtype)
                    if output_alloc is not None
                    else None
                )
                sequence_output = prefetch_state.sequence_output
                rows_to_gather = prefetch_state.value_row_indices
                if (
                    sequence_output is not None
                    and sequence_output.dtype == output_dtype
                ):
                    output_embs = sequence_output
                    if prefetch_state.sequence_pending_rows is not None:
                        rows_to_gather = prefetch_state.sequence_pending_rows
                elif alloc is not None:
                    output_embs, out_rows = alloc
                else:
                    output_embs = torch.empty(
                        *layout.sequence_shape(),
                        dtype=output_dtype,
                        device=device,
                    )
                if direct:
                    with torch.cuda.nvtx.range("op:load_from_flat"):
                        state.buffers.gather_emb_by_entry(
                            rows_to_gather,
                            prefetch_state.unique_table_ids,
                            prefetch_state.reverse_indices,
                            output_embs,
                            out_rows,
                        )
                else:
                    with torch.cuda.nvtx.range("op:gather_embedding"):
                        # The generic gather expects a dense output. A caller
                        # can supply padded rows via explicit sequence_output.
                        padded = (
                            sequence_output is not None and not output_embs.is_contiguous()
                        )
                        target = (
                            torch.empty_like(output_embs, memory_format=torch.contiguous_format)
                            if padded else output_embs
                        )
                        gather_embedding(
                            unique_embs,
                            target,
                            prefetch_state.reverse_indices,
                            out_rows,
                        )
                        if padded:
                            output_embs.copy_(target)

            ctx.execution = prefetch_state.execution
            ctx.backward_started = False
            ctx.unique_keys = prefetch_state.unique_keys
            ctx.reverse_indices = prefetch_state.reverse_indices
            # The backward reads key i's gradient from the row its output took.
            ctx.out_rows = out_rows
            ctx.unique_table_ids = prefetch_state.unique_table_ids
            ctx.storage = storage
            ctx.slot_indices = prefetch_state.slot_indices
            # Same split as the forward: the fused optimizer writes into the
            # value buffer (rows), the ref counter is indexed by hash slot.
            ctx.update_value_rows = prefetch_state.value_row_indices
            ctx.key_map_generation = prefetch_state.key_map_generation
            ctx.slot_owner = prefetch_state.slot_owner
            ctx.table_gate = prefetch_state.table_gate
            ctx.cache_value_gate = (
                cache.value_gate if isinstance(cache, DynamicEmbCache) else None
            )
            ctx.optimizer = optimizer
            ctx.layout = layout
            ctx.offsets = offsets
            ctx.padded_view = padded_view
            ctx.emb_dtype = emb_dtype
            ctx.pooling_weights = pooling_weights
            ctx.use_counter = use_counter
            ctx.unique_values = unique_values
            ctx.persisted_unique_indices = persisted_unique_indices

            return output_embs

    @staticmethod
    def backward(ctx, grads):
        execution = ctx.execution
        if execution is not None:
            execution.check()
        if ctx.backward_started:
            raise RuntimeError(
                "DynamicEmb supports only one backward per table forward. "
                "Combine losses before calling backward."
            )
        ctx.backward_started = True
        with execution.submission() if execution is not None else nullcontext():
            result = DynamicEmbeddingFunction._update(ctx, grads)
            if execution is not None:
                execution.active -= 1
            return result

    @staticmethod
    def _update(ctx, grads):
        with torch.cuda.nvtx.range("DynamicEmbeddingFunction.backward"):
            storage = ctx.storage
            optimizer = ctx.optimizer
            grads = grads.contiguous()

            if optimizer.need_gradient_clipping():
                optimizer.clip_gradient(grads)

            layout = ctx.layout
            if layout.is_pooling:
                with torch.cuda.nvtx.range("op:reduce_grads"):
                    unique_grads = reduce_grads(
                        ctx.reverse_indices,
                        grads,
                        ctx.unique_keys.numel(),
                        layout.batch_size,
                        ctx.padded_view.max_emb_dim,
                        ctx.offsets,
                        layout.D_offsets,
                        layout.pooling_mode,
                        layout.total_D,
                        ctx.pooling_weights,
                        layout.feature_dims_vec4,
                    )
            else:
                with torch.cuda.nvtx.range("op:reduce_grads"):
                    unique_grads = reduce_grads(
                        ctx.reverse_indices,
                        grads,
                        ctx.unique_keys.numel(),
                        layout.batch_size,
                        ctx.padded_view.max_emb_dim,
                        grad_rows=ctx.out_rows,
                    )

            optimizer.step()

            unique_table_ids = ctx.unique_table_ids

            with torch.cuda.nvtx.range("DynamicEmbeddingFunction.update"):
                if ctx.use_counter:
                    state = ctx.slot_owner._state
                    # A later batch's prefetch may have rehashed the table
                    # since this one's prefetch (prefetch pipelines, several
                    # forwards before their backwards).
                    with torch.cuda.nvtx.range(
                        "op:optimizer_update_fused"
                    ), table_section(ctx.cache_value_gate):
                        optimizer.fused_update_for_flat_table(
                            state.buffers.flat_tables_view(),
                            unique_grads.to(
                                gradient_dtype(ctx.emb_dtype, unique_grads.dtype)
                            ),
                            # Writes into the value buffer -> rows.
                            ctx.update_value_rows,
                            unique_table_ids,
                        )

                    release_batch_pins(ctx)

                if not ctx.use_counter and ctx.unique_values is not None:
                    unique_values = ctx.unique_values
                    with torch.cuda.nvtx.range("op:optimizer_update_padded"):
                        optimizer.update_for_padded_buffer(
                            unique_values.view,
                            unique_grads.to(
                                gradient_dtype(ctx.emb_dtype, unique_grads.dtype)
                            ),
                            unique_values.values,
                            unique_table_ids,
                        )
                    pui = ctx.persisted_unique_indices
                    assert pui is not None
                    if pui.numel() > 0:
                        keys_c = ctx.unique_keys[pui]
                        tids_c = unique_table_ids[pui]
                        vals_c = ctx.unique_values.values[pui]
                        with torch.cuda.nvtx.range("op:storage_insert"), table_section(
                            ctx.table_gate
                        ):
                            write_back_generic(storage, keys_c, tids_c, vals_c)

            return (None,) * 18
