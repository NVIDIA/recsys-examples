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

"""Prefetch and pin storage rows when the table fits in HBM."""

from typing import Optional, Tuple

import torch
from dynamicemb.dynamicemb_config import EvictedItemMode
from dynamicemb.initializer import MultiTableInitializer
from dynamicemb.key_value_table import (
    DynamicEmbStorage,
    _append_evicted,
    _find_keys,
    get_insert_score_arg,
    score_source,
)
from dynamicemb.state.mixed_dim_buffers import PaddedBuffer
from dynamicemb.types import MultiTableAdmitter
from dynamicemb_extensions import EvictStrategy, PaddedBufferView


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
                else:
                    new_indices, new_slots = state.key_index_map.insert(
                        admitted_keys,
                        admitted_tids,
                        score_arg,
                        return_slots=True,
                    )
                # Every admitted key needs a slot for its value and backward.
                # The row kernels skip negative indices. Publishing such a batch
                # would leave the corresponding forward output unwritten.
                if new_slots.amin().item() < 0:
                    raise RuntimeError(
                        "HBM-direct could not place all admitted keys. Check the "
                        "bucket capacity, batch size and outstanding prefetches."
                    )
                if EvictedItemMode.RETAIN_KEY in state.evicted_item_mode:
                    _append_evicted(state, evicted_keys, evicted_table_ids, num_evicted)
            # The insert returns rows, and the slots as well. Keep both: the
            # counter is indexed by slot, the value buffer by row.
            new_rows = new_indices
            with torch.cuda.nvtx.range("op:store_to_flat"):
                state.buffers.store_from_padded(new_rows, admitted_tids, init_values)

            storage.increment_counter(new_slots, admitted_tids)

            slot_indices[admitted_unique_positions] = new_slots
            rows[admitted_unique_positions] = new_rows

        # Non-admitted keys: ensure slot_indices = -1
        if non_admitted_positions is not None:
            slot_indices[non_admitted_positions] = -1
            rows[non_admitted_positions] = -1

        return slot_indices, non_admitted_positions, rows
