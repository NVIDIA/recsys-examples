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
from typing import Callable, Optional, Tuple, Union

import torch
from dynamicemb.initializer import MultiTableInitializer
from dynamicemb.key_value_table import (
    Cache,
    DynamicEmbCache,
    DynamicEmbStorage,
    DynamicEmbTableState,
    Storage,
    _find_keys,
    eval_lookup,
    get_find_score_arg,
    score_source,
)
from dynamicemb.lookup.embedding_layout import EmbeddingLayout
from dynamicemb.lookup.prefetch import dynamicemb_prefetch  # noqa: F401 - legacy import
from dynamicemb.lookup.prefetch_state import PrefetchState, SequencePrefetch  # noqa: F401
from dynamicemb.lookup.row_io import _padded_buffer_view
from dynamicemb.lookup.unique import segmented_unique
from dynamicemb.optimizer import BaseDynamicEmbeddingOptimizer
from dynamicemb.state.mixed_dim_buffers import PaddedBuffer
from dynamicemb.state.table_access import table_section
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
)

# An output dist's allocator of a sequence lookup's rows (output_alloc): for
# (rows, columns, dtype), None (no buffer: the lookup allocates its own), or a
# buffer of those rows and the row of each key there (int32 [rows]), None when
# key i takes row i. The hierarchical dist places the rows in the order its
# GIN puts read and write them (shard/hier_output_dist.py, lookup_buffer).
OutputAlloc = Callable[
    [int, int, torch.dtype], Optional[Tuple[torch.Tensor, Optional[torch.Tensor]]]
]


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
