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

"""Prepare one training batch and publish its placement under the table gate."""

from contextlib import nullcontext
from typing import Callable, ContextManager, Optional

import torch
from dynamicemb.initializer import MultiTableInitializer
from dynamicemb.key_value_table import (
    Cache,
    DynamicEmbCache,
    DynamicEmbStorage,
    Storage,
)
from dynamicemb.lookup.prefetch_state import PrefetchState, SequencePrefetch
from dynamicemb.lookup.row_io import _padded_buffer_view
from dynamicemb.lookup.unique import largest_score_per_unique_key, segmented_unique
from dynamicemb.state.storage_layout import CachePolicy, StorageLayout
from dynamicemb.state.table_access import table_section
from dynamicemb.state.table_execution import TableExecution
from dynamicemb.types import MultiTableAdmitter
from dynamicemb_extensions import EvictStrategy, expand_table_ids_cuda, get_table_range
from dynamicemb.lookup.inclusive_cache_path import (
    prefetch_inclusive_cache_path,
    select_inclusive_route,
)
from dynamicemb.lookup.nine_cache_path import prefetch_nine_cache_path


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

    Return the deduplicated inputs, row mappings and readiness information
    needed by forward and backward. Values stay in the table buffers.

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
        frequency_counts_int64 = None
        if frequency_counters is not None:
            frequency_counts_int64 = frequency_counters.long()

        exclusive = getattr(table_gate, "exclusive_unique", False) is True
        route = None
        refill_stream = None
        if (
            storage_layout.cache_policy == CachePolicy.INCLUSIVE
            and external_storage is None
            and isinstance(cache, DynamicEmbCache)
            and isinstance(storage, DynamicEmbStorage)
        ):
            route = select_inclusive_route(
                cache,
                storage,
                admitter,
                exclusive,
                ordered_refill=(
                    forward_stream is not None
                    and getattr(table_gate, "ordered_refill", False) is True
                    and storage._state.buffers._separate_refill
                ),
                inline_sequence=(
                    prefill_sequence_hits
                    and forward_stream is None
                    and sequence_output is not None
                    and sequence_output.dtype == cache._state.buffers.dtype
                ),
            )
            if route.ordered_refill:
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
                        read_ahead=forward_stream is not None
                        and pending_prefetches >= 4,
                        refill_stream=refill_stream,
                        route=route,
                    )
                else:
                    from dynamicemb.batched_dynamicemb_function import (
                        _prefetch_inclusive_cache_path,
                    )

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
                        evict_strat,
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
                from dynamicemb.batched_dynamicemb_function import _prefetch_hbm_direct_path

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
