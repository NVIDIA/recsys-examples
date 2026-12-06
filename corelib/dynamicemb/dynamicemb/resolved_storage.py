# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Live resolved rows for stores whose interface is find/insert (including PS)."""

from typing import TYPE_CHECKING
from weakref import WeakValueDictionary

import torch
from dynamicemb.state.mixed_dim_buffers import PaddedBuffer, padded_values
from dynamicemb_extensions import copy_matching_storage_rows

if TYPE_CHECKING:
    from .batched_dynamicemb_function import PrefetchState


def matching_rows(
    source_keys, source_tids, target_keys, target_tids, table_num, *, only_tables=None
):
    """Positions of matching (table, key) pairs, without narrowing 64-bit keys."""
    source, target = [], []
    source_keys = source_keys.to(torch.int64)
    target_keys = target_keys.to(torch.int64)
    for tid in range(table_num) if only_tables is None else only_tables:
        si = (source_tids == tid).nonzero().flatten()
        ti = (target_tids == tid).nonzero().flatten()
        if si.numel() == 0 or ti.numel() == 0:
            continue
        keys, order = source_keys[si].sort()
        targets = target_keys[ti].contiguous()
        positions = torch.searchsorted(keys, targets)
        bounded = positions.clamp(max=keys.numel() - 1)
        hit = (positions < keys.numel()) & (keys[bounded] == targets)
        source.append(si[order[bounded[hit]]])
        target.append(ti[hit])
    empty = source_tids.new_empty(0, dtype=torch.int64)
    return (torch.cat(source), torch.cat(target)) if source else (empty, empty)


class StorageRowIndex:
    def __init__(self, batch):
        self.keys = batch.unique_keys.to(torch.int64)
        self.sorted_keys = self.sorted_rows = None
        self.persisted = None
        if batch.persisted_unique_indices.numel() != self.keys.numel():
            self.persisted = torch.zeros_like(self.keys, dtype=torch.bool)
            self.persisted[batch.persisted_unique_indices] = True

    def prepare_source(self, sizes):
        if self.sorted_keys is not None:
            return
        keys, rows = [], []
        start = 0
        for size in sizes:
            sorted_keys, order = self.keys[start : start + size].sort()
            keys.append(sorted_keys)
            rows.append(order + start if start else order)
            start += size
        self.sorted_keys = torch.cat(keys) if len(keys) > 1 else keys[0]
        self.sorted_rows = torch.cat(rows) if len(rows) > 1 else rows[0]

    def record_stream(self, stream):
        for tensor in (self.keys, self.sorted_keys, self.sorted_rows, self.persisted):
            if tensor is not None:
                tensor.record_stream(stream)


def _copy_matching_rows(source, target, stream):
    for batch in (source, target):
        if batch.storage_row_index is None:
            batch.storage_row_index = StorageRowIndex(batch)
    source_index, target_index = source.storage_row_index, target.storage_row_index
    source_index.prepare_source(source.unique_sizes)
    source_index.record_stream(stream)
    target_index.record_stream(stream)
    copy_matching_storage_rows(
        source_index.sorted_keys,
        source_index.sorted_rows,
        source.unique_table_offsets,
        padded_values(source.unique_values),
        target_index.keys,
        target.unique_table_ids,
        padded_values(target.unique_values),
        source_index.persisted,
        target_index.persisted,
    )


class ActiveStorageRows:
    def __init__(self):
        self._states: WeakValueDictionary[int, "PrefetchState"] = WeakValueDictionary()
        self._erase_epochs: dict[int, int] = {}

    @property
    def states(self):
        return list(self._states.values())

    def overlay(self, storage):
        return _StorageWithActiveRows(storage, self)

    def add(self, batch):
        batch.storage_restore_epochs = tuple(
            self._erase_epochs.get(tid, 0) for tid in range(batch.table_num)
        )
        self._states[id(batch)] = batch

    def begin_erase_chunk(self, table_ids):
        for tid in table_ids:
            self._erase_epochs[tid] = self._erase_epochs.get(tid, 0) + 1

    def restorable_tables(self, batch):
        if not self._erase_epochs:
            return None
        return [
            tid
            for tid, epoch in enumerate(batch.storage_restore_epochs)
            if epoch == self._erase_epochs.get(tid, 0)
        ]

    def release(self, batch):
        self._states.pop(id(batch), None)

    def publish(self, batch):
        stream = torch.cuda.current_stream(batch.unique_keys.device.index)
        batch.record_stream(stream)
        if batch.persisted_unique_indices.numel() == 0:
            return
        for other in self.states:
            if other is batch or other.persisted_unique_indices.numel() == 0:
                continue
            other.record_stream(stream)
            _copy_matching_rows(batch, other, stream)


class _StorageWithActiveRows:
    def __init__(self, storage, active):
        self._storage = storage
        self._active = active

    def __getattr__(self, name):
        return getattr(self._storage, name)

    def find(self, keys, table_ids, copy_mode, score_input=None):
        result = self._storage.find(keys, table_ids, copy_mode, score_input)
        if result[0] == 0:
            return result
        states = self._active.states
        if not states:
            return result
        (
            n,
            missing_keys,
            missing_pos,
            missing_tids,
            missing_scores,
            found,
            scores,
            raw_values,
        ) = result
        values = padded_values(raw_values)
        restore = torch.zeros(missing_pos.numel(), dtype=torch.bool, device=keys.device)
        stream = torch.cuda.current_stream(keys.device.index)
        for batch in states:
            batch.record_stream(stream)
            persisted = batch.persisted_unique_indices
            si, mi = matching_rows(
                batch.unique_keys.to(torch.int64)[persisted],
                batch.unique_table_ids[persisted],
                missing_keys,
                missing_tids,
                batch.table_num,
                only_tables=self._active.restorable_tables(batch),
            )
            if mi.numel() > 0:
                values[missing_pos[mi]] = padded_values(batch.unique_values)[persisted[si]]
                restore[mi] = True
        if not bool(restore.any()):
            return result
        restored_pos = missing_pos[restore]
        score_rows = (
            missing_scores
            if missing_scores is not None
            and missing_scores.numel() == missing_pos.numel()
            else None
        )
        self._storage.insert(
            keys[restored_pos],
            table_ids[restored_pos],
            values[restored_pos],
            score_rows[restore] if score_rows is not None else None,
        )
        found = found.clone()
        found[restored_pos] = True
        keep = ~restore
        missing_pos = missing_pos[keep]
        wrapped_values = (
            PaddedBuffer(values, raw_values.view)
            if isinstance(raw_values, PaddedBuffer)
            else values
        )
        return (
            missing_pos.numel(),
            missing_keys[keep],
            missing_pos,
            missing_tids[keep],
            score_rows[keep] if score_rows is not None else missing_scores,
            found,
            scores,
            wrapped_values,
        )
