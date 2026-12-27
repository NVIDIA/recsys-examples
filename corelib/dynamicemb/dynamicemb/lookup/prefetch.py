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

from dataclasses import dataclass
from typing import Optional, cast

import torch
from dynamicemb.initializer import MultiTableInitializer
from dynamicemb.key_value_table import (
    Cache,
    DynamicEmbCache,
    DynamicEmbStorage,
    Storage,
)
from dynamicemb.lookup.embedding_batch import BatchPlacement, EmbeddingBatch
from dynamicemb.lookup.output import OutputSpec, PrefetchedEmbeddings
from dynamicemb.lookup.inclusive_cache_path import prefetch_inclusive_cache_path
from dynamicemb.lookup.nine_cache_path import prefetch_nine_cache_path
from dynamicemb.lookup.prefetch_executor import PrefetchExecutor
from dynamicemb.lookup.unique import deduplicate_batch
from dynamicemb.optimizer import BaseDynamicEmbeddingOptimizer
from dynamicemb.state.expansion import prepare_expansion
from dynamicemb.state.mixed_dim_buffers import padded_view_for_storage
from dynamicemb.state.storage_layout import CachePolicy, StorageLayout
from dynamicemb.state.table_runtime import TableRuntime
from dynamicemb.types import MultiTableAdmitter
from dynamicemb_extensions import EvictStrategy, get_table_range


@dataclass
class PrefetchState:
    """Batch-owned tensors and completion event transferred to forward."""

    unique_batch: EmbeddingBatch
    offsets: torch.Tensor
    reverse_indices: torch.Tensor
    storage_layout: StorageLayout
    # Captured before STEP advances. Generic lookup consumes it in forward.
    table_score: int

    # Generic storage defers placement until forward.
    placement: Optional[BatchPlacement] = None
    prefetched_embs: Optional[PrefetchedEmbeddings] = None

    batch_ready: Optional[torch.cuda.Event] = None

    def wait_on(self, stream: torch.cuda.Stream) -> None:
        if self.batch_ready is not None:
            stream.wait_event(self.batch_ready)

    def record_stream(self, stream: torch.cuda.Stream) -> None:
        """Marks the per-batch tensors used on ``stream``: a prefetch pipeline
        makes them on its own stream, and the forward that takes them and its
        backward read them on another, past the point where the caching
        allocator would otherwise hand their blocks to the next prefetch."""
        self.unique_batch.record_stream(stream)
        self.offsets.record_stream(stream)
        self.reverse_indices.record_stream(stream)
        if self.placement is not None:
            self.placement.record_stream(stream)
        if self.prefetched_embs is not None:
            for tensor in self.prefetched_embs:
                if tensor is not None:
                    tensor.record_stream(stream)


def dynamicemb_prefetch(
    input_batch: EmbeddingBatch,
    offsets: torch.Tensor,
    feature_offsets: torch.Tensor,
    *,
    output_spec: Optional[OutputSpec] = None,
    storage_layout: StorageLayout,
    cache: Optional[Cache],
    storage: Storage,
    external_storage: Optional[Storage] = None,
    initializer: MultiTableInitializer,
    optimizer: BaseDynamicEmbeddingOptimizer,
    admitter: Optional[MultiTableAdmitter] = None,
    evict_strategy=None,
    table_score: int,
    runtime: TableRuntime,
    forward_stream: Optional[torch.cuda.Stream] = None,
) -> PrefetchState:
    """Unified prefetch for all storage types (cache, HBM-direct, generic).

    ``storage_layout`` says where the values are (see :class:`StorageLayout`); its
    ``cache_policy`` says what a cache sits on: under NINE, ``storage`` is the
    external store itself and ``external_storage`` is unused.

    Return the deduplicated inputs, row mappings and readiness information
    needed by forward and backward. Only an inline forward passes output_spec
    to allow gathering ready embeddings while backing reads are in flight.

    ``input_batch`` carries the keys and optional per-key frequencies and
    customized scores. Deduplication sums frequencies and keeps the largest
    customized score for each repeated key.

    Training and async erase share the gate owned by the table runtime.
    Prefetch holds it from expansion through lookup and the counter increment
    so that every hit is pinned before an erase can inspect it. The generic
    (DEFAULT) path finds and inserts its keys in forward and writes them back in
    backward under the same gate.
    """
    with torch.cuda.nvtx.range("dynamicemb_prefetch"):
        num_tables = feature_offsets.numel() - 1
        assert num_tables != 0
        native_evict_strategy = (
            EvictStrategy(evict_strategy.value) if evict_strategy else None
        )
        table_gate = runtime.table_gate
        executor = None
        if storage_layout.local_inclusive:
            executor = PrefetchExecutor.for_inclusive(
                cache,
                storage,
                initializer,
                optimizer,
                table_gate=table_gate,
                streams=runtime.prefetch_streams,
                forward_stream=forward_stream,
                pending_prefetches=runtime.num_queued_batches,
            )
        expand_if_needed = prepare_expansion(
            storage, table_gate, num_keys=input_batch.keys.numel()
        )

        indices_table_range = get_table_range(offsets, feature_offsets)
        unique_batch, reverse_indices, unique_size_per_table = deduplicate_batch(
            input_batch, indices_table_range, native_evict_strategy
        )
        placement = None
        prefetched_embs = None
        # Only growth and placement can strand a batch or mutate the table.
        section = runtime.table_access(
            refill_stream=executor.refill_stream if executor is not None else None,
        )
        with runtime.guard_submission(deferred=True) as submission:
            with section as batch_ready:
                submission.begin()
                expand_if_needed(unique_size_per_table)

                if storage_layout.caching:
                    cache_owner = cast(DynamicEmbCache, cache)
                    if storage_layout.cache_policy == CachePolicy.NINE:
                        (
                            slot_indices,
                            non_admitted_positions,
                        ) = prefetch_nine_cache_path(
                            cache_owner,
                            storage,
                            unique_batch.keys,
                            unique_batch.tids,
                            initializer,
                            optimizer,
                            native_evict_strategy,
                            unique_batch.frequencies,
                            admitter,
                            key_scores=unique_batch.customized_scores,
                            table_score=table_score,
                        )
                    elif executor is not None:
                        with torch.cuda.nvtx.range("_prefetch_inclusive_cache_path"):
                            result = prefetch_inclusive_cache_path(
                                unique_batch, cache_owner, storage, admitter, executor,
                                table_score=table_score,
                                output_spec=output_spec if forward_stream is None else None,
                                reverse_indices=reverse_indices,
                            )
                        slot_indices = result.cache_slots
                        non_admitted_positions = result.non_admitted_positions
                        prefetched_embs = result.prefetched_embs
                    else:
                        from dynamicemb.batched_dynamicemb_function import (
                            _prefetch_inclusive_cache_path,
                        )

                        (
                            slot_indices,
                            non_admitted_positions,
                        ) = _prefetch_inclusive_cache_path(
                            cache_owner,
                            storage,
                            unique_batch.keys,
                            unique_batch.tids,
                            initializer,
                            optimizer,
                            native_evict_strategy,
                            unique_batch.frequencies,
                            admitter,
                            external_storage,
                            key_scores=unique_batch.customized_scores,
                            table_score=table_score,
                        )
                    placement = BatchPlacement(
                        cache_owner,
                        slots=slot_indices,
                        value_rows=slot_indices,
                        non_admitted_positions=non_admitted_positions,
                    )
                elif storage_layout.hbm_direct:
                    from dynamicemb.batched_dynamicemb_function import _prefetch_hbm_direct_path

                    hbm = cast(DynamicEmbStorage, storage)

                    (
                        slot_indices,
                        non_admitted_positions,
                        value_row_indices,
                    ) = _prefetch_hbm_direct_path(
                        hbm,
                        unique_batch.keys,
                        unique_batch.tids,
                        padded_view_for_storage(hbm),
                        initializer,
                        native_evict_strategy,
                        unique_batch.frequencies,
                        admitter,
                        key_scores=unique_batch.customized_scores,
                        table_score=table_score,
                    )
                    placement = BatchPlacement(
                        hbm,
                        slots=slot_indices,
                        value_rows=value_row_indices,
                        non_admitted_positions=non_admitted_positions,
                        key_map_generation=hbm._state.key_map_generation,
                    )

            # A custom guard may provide exclusion without publishing a CUDA
            # event. Record this batch after its guard has released the stream.
            if not isinstance(batch_ready, torch.cuda.Event):
                batch_ready = torch.cuda.current_stream(input_batch.keys.device).record_event()

            return PrefetchState(
                unique_batch=unique_batch,
                offsets=offsets,
                reverse_indices=reverse_indices,
                storage_layout=storage_layout,
                table_score=table_score,
                placement=placement,
                prefetched_embs=prefetched_embs,
                batch_ready=batch_ready,
            )
