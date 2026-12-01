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

"""Unit tests for read-only eval GPU cache dynamic backfill and clean eviction.

Covers:
1. Standalone read-only instances (all table options have ``training=False``):
   - Cold miss hits storage.find() and backfills GPU cache; repeated lookups hit
     GPU cache without calling storage.find() and return bit-identical values.
   - Cache full triggers clean eviction (victims discarded, storage.insert() is
     never called, flush() is a no-op); re-querying evicted keys falls back to
     storage.find() and re-fills the cache.
   - Keys absent from storage use eval_initializer and are never cached.
   - Both pooling (SUM/MEAN/weighted, multi-table mixed dims) and non-pooling
     (sequence with intra-batch duplicates) paths deduplicate and cache cleanly.
   - Score strategies STEP, TIMESTAMP, LFU, NO_EVICTION, CUSTOMIZED, and
     (TIMESTAMP, LFU), including hot-key score refresh and non-degenerate eviction.
   - load() reloading a new checkpoint resets the read-only GPU cache so stale
     weights are never served.
   - Overflow bucket hits, oversized single-batch refusals, ref-counter invariants,
     cache_metrics accuracy, and value_dim == emb_dim / value_dim > emb_dim / FP8
     layout compatibility.
2. Training instances switched to ``model.eval()`` (``options.training=True``,
   ``module.training=False``):
   - Zero side effects on GPU cache keys, slots, and eviction scores.

Run (from ``corelib/dynamicemb``)::
  python -m pytest test/unit_tests/test_eval_readonly_cache.py -q
"""

from __future__ import annotations

import json
import os
from typing import Dict, Iterator, List, Optional, Sequence, Tuple
from unittest.mock import patch

import numpy as np
import pytest
import torch
from dynamicemb import (
    DynamicEmbInitializerArgs,
    DynamicEmbInitializerMode,
    DynamicEmbPoolingMode,
    DynamicEmbScoreStrategy,
    DynamicEmbTableOptions,
    EmbOptimType,
)
from dynamicemb.batched_dynamicemb_tables import BatchedDynamicEmbeddingTablesV2
from dynamicemb.key_value_table import DynamicEmbStorage
from dynamicemb.optimizer import BaseDynamicEmbeddingOptimizer
from dynamicemb.score.args import get_find_score_arg
from dynamicemb.state.storage_layout import CachePolicy
from dynamicemb.types import CopyMode, Storage
from dynamicemb.utils import FP8_STORAGE_DTYPE, decode_table_values, encode_table_values

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


# ---------------------------------------------------------------------------
# Helpers & mock read-only external Storage
# ---------------------------------------------------------------------------


def _deterministic_row(
    table_id: int, key: int, dim: int, scale: float = 1.0
) -> torch.Tensor:
    """Deterministic float32 embedding vector uniquely identifying (table_id, key, scale)."""
    base = float((table_id + 1) * 10000 + (key % 9973)) * 1e-3 * scale
    cols = torch.arange(dim, dtype=torch.float32) * 1e-2
    return base + cols


class TrackingExternalStorage(
    Storage[DynamicEmbTableOptions, BaseDynamicEmbeddingOptimizer]
):
    """In-memory external Storage that records find()/insert() calls.

    When ``forbid_insert`` is True (simulating a read-only external store such as
    RocksDB opened for eval), any call to ``insert()`` raises AssertionError.
    """

    def __init__(
        self,
        options: List[DynamicEmbTableOptions],
        optimizer: BaseDynamicEmbeddingOptimizer,
    ):
        self.options = options
        self.optimizer = optimizer
        self._emb_dims = [o.dim for o in options]
        self._emb_dtype = options[0].embedding_dtype
        self._value_dims = [o.dim + optimizer.get_state_dim(o.dim) for o in options]
        self._max_emb_dim = max(self._emb_dims)
        self._max_value_dim = max(self._value_dims)
        self.device = torch.device(f"cuda:{torch.cuda.current_device()}")
        self._emb_dims_dev = torch.tensor(
            self._emb_dims, dtype=torch.int64, device=self.device
        )
        self._emb_dims_host = torch.tensor(self._emb_dims, dtype=torch.int64)

        self.data: Dict[Tuple[int, int], torch.Tensor] = {}
        self.forbid_insert: bool = False
        self.find_calls: List[List[Tuple[int, int]]] = []
        self.find_copy_modes: List[CopyMode] = []
        self.find_score_inputs: List[Optional[torch.Tensor]] = []
        self.insert_calls: List[int] = []

    def reset_tracking(self) -> None:
        self.find_calls.clear()
        self.find_copy_modes.clear()
        self.find_score_inputs.clear()
        self.insert_calls.clear()

    def seed_rows(
        self,
        table_id: int,
        keys: Sequence[int],
        embeddings: torch.Tensor,
    ) -> None:
        """Directly populate backing rows without triggering insert() tracking."""
        dim = self._emb_dims[table_id]
        vdim = self._value_dims[table_id]
        embs_encoded = encode_table_values(embeddings.to(self.device), self._emb_dtype)
        for i, k in enumerate(keys):
            row = torch.zeros(
                self._max_value_dim, dtype=self._emb_dtype, device=self.device
            )
            row[:dim] = embs_encoded[i, :dim]
            self.data[(table_id, int(k))] = row[:vdim].clone()

    def find(
        self,
        unique_keys: torch.Tensor,
        table_ids: torch.Tensor,
        copy_mode: CopyMode,
        score_input: Optional[torch.Tensor] = None,
    ):
        h_keys = unique_keys.detach().cpu().tolist()
        h_tids = table_ids.detach().cpu().tolist()
        pairs = [(int(t), int(k)) for t, k in zip(h_tids, h_keys)]
        self.find_calls.append(pairs)
        self.find_copy_modes.append(copy_mode)
        self.find_score_inputs.append(score_input)

        n = len(pairs)
        out_dim = (
            self._max_emb_dim
            if copy_mode == CopyMode.EMBEDDING
            else self._max_value_dim
        )
        out_vals = torch.zeros(n, out_dim, dtype=self._emb_dtype, device=self.device)
        founds_list: List[bool] = []
        missing_keys_list: List[int] = []
        missing_idx_list: List[int] = []
        missing_tids_list: List[int] = []

        for i, (tid, key) in enumerate(pairs):
            row = self.data.get((tid, key))
            if row is not None:
                edim = self._emb_dims[tid]
                out_vals[i, :edim] = row[:edim]
                if copy_mode == CopyMode.VALUE and self._value_dims[tid] > edim:
                    opt_dim = self._value_dims[tid] - edim
                    out_vals[i, self._max_emb_dim : self._max_emb_dim + opt_dim] = row[
                        edim : edim + opt_dim
                    ]
                founds_list.append(True)
            else:
                founds_list.append(False)
                missing_keys_list.append(key)
                missing_idx_list.append(i)
                missing_tids_list.append(tid)

        founds = torch.tensor(founds_list, dtype=torch.bool, device=self.device)
        missing_keys = torch.tensor(
            missing_keys_list, dtype=unique_keys.dtype, device=self.device
        )
        missing_indices = torch.tensor(
            missing_idx_list, dtype=torch.int64, device=self.device
        )
        missing_tids = torch.tensor(
            missing_tids_list, dtype=torch.int64, device=self.device
        )
        output_scores = torch.zeros(n, dtype=torch.int64, device=self.device)
        return (
            len(missing_keys_list),
            missing_keys,
            missing_indices,
            missing_tids,
            None,
            founds,
            output_scores,
            out_vals,
        )

    def insert(
        self,
        keys: torch.Tensor,
        table_ids: torch.Tensor,
        values: torch.Tensor,
        scores: Optional[torch.Tensor] = None,
        preserve_existing: bool = False,
    ) -> None:
        self.insert_calls.append(int(keys.numel()))
        if self.forbid_insert:
            raise AssertionError(
                f"Read-only external storage must never receive insert() (got {keys.numel()} keys)"
            )
        h_keys = keys.detach().cpu().tolist()
        h_tids = table_ids.detach().cpu().tolist()
        vals = encode_table_values(values.to(self.device), self._emb_dtype)
        for i, (tid, key) in enumerate(zip(h_tids, h_keys)):
            edim = self._emb_dims[tid]
            vdim = self._value_dims[tid]
            row = torch.zeros(vdim, dtype=self._emb_dtype, device=self.device)
            row[:edim] = vals[i, :edim]
            if vdim > edim and vals.size(1) >= self._max_emb_dim + (vdim - edim):
                row[edim:] = vals[
                    i, self._max_emb_dim : self._max_emb_dim + (vdim - edim)
                ]
            self.data[(int(tid), int(key))] = row

    def dump(
        self,
        table_id: int,
        meta_file_path: str,
        emb_key_path: str,
        embedding_file_path: str,
        score_file_path: Optional[str],
        opt_file_path: Optional[str],
        include_optim: bool = True,
        include_meta: bool = True,
        current_score: Optional[int] = None,
        timestamp: int = 0,
    ) -> None:
        dim = self._emb_dims[table_id]
        items = [(k, v[:dim]) for (t, k), v in self.data.items() if t == table_id]
        if include_meta:
            meta = {
                "embedding_dim": dim,
                "embedding_dtype": "float32",
                "opt_type": "sgd",
                "evict_strategy": "KLru",
                "dist_type": "roundrobin",
            }
            with open(meta_file_path, "w") as f:
                json.dump(meta, f)
        keys_np = np.array([k for k, _ in items], dtype=np.int64)
        if items:
            vals_np = (
                torch.stack([v.float().cpu() for _, v in items], dim=0)
                .numpy()
                .astype(np.float32)
            )
        else:
            vals_np = np.zeros((0, dim), dtype=np.float32)
        keys_np.tofile(emb_key_path)
        vals_np.tofile(embedding_file_path)

    def load(
        self,
        table_id: int,
        meta_file_path: str,
        emb_file_path: str,
        embedding_file_path: str,
        score_file_path: Optional[str],
        opt_file_path: Optional[str],
        include_optim: bool,
        timestamp: int,
        shard_index: Optional[int] = None,
        num_shards: Optional[int] = None,
    ) -> Optional[int]:
        dim = self._emb_dims[table_id]
        # Replace this table's contents with the newly loaded checkpoint.
        self.data = {k: v for k, v in self.data.items() if k[0] != table_id}
        keys_np = np.fromfile(emb_file_path, dtype=np.int64)
        vals_np = np.fromfile(embedding_file_path, dtype=np.float32).reshape(-1, dim)
        if len(keys_np) > 0:
            self.seed_rows(table_id, keys_np.tolist(), torch.from_numpy(vals_np))
        return None

    def embedding_dtype(self) -> torch.dtype:
        return self._emb_dtype

    def embedding_dim(self, table_id: int) -> int:
        return self._emb_dims[table_id]

    def value_dim(self, table_id: int) -> int:
        return self._value_dims[table_id]

    def max_embedding_dim(self) -> int:
        return self._max_emb_dim

    def max_value_dim(self) -> int:
        return self._max_value_dim

    def embedding_dims(self, on_device: bool = False) -> torch.Tensor:
        return self._emb_dims_dev if on_device else self._emb_dims_host

    def all_dims_vec4(self) -> bool:
        return all(d % 4 == 0 for d in self._emb_dims) and all(
            v % 4 == 0 for v in self._value_dims
        )

    def init_optimizer_state(self) -> float:
        return 0.0

    def export_keys_values(
        self,
        device: torch.device,
        batch_size: int = 65536,
        table_id: int = 0,
    ) -> Iterator[
        Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor], torch.Tensor]
    ]:
        dim = self._emb_dims[table_id]
        items = [(k, v[:dim]) for (t, k), v in self.data.items() if t == table_id]
        if not items:
            return
        keys = torch.tensor([k for k, _ in items], dtype=torch.int64, device=device)
        vals = torch.stack([v.to(device) for _, v in items], dim=0)
        scores = torch.zeros(len(items), dtype=torch.int64, device=device)
        yield (keys, vals, None, scores)


def _seed_model_storage(
    model: BatchedDynamicEmbeddingTablesV2,
    table_keys_embs: Dict[int, Tuple[Sequence[int], torch.Tensor]],
) -> None:
    """Populate model._storage directly (bypassing cache) for both storage backends."""
    storage = model._storage
    device = torch.device(f"cuda:{model.device_id}")
    if isinstance(storage, TrackingExternalStorage):
        for tid, (keys, embs) in table_keys_embs.items():
            storage.seed_rows(tid, keys, embs)
        return

    assert isinstance(storage, DynamicEmbStorage)
    storage.training = True
    storage.set_score(1)
    max_val = storage.max_value_dim()
    dtype = storage.embedding_dtype()
    for tid, (keys, embs) in table_keys_embs.items():
        if len(keys) == 0:
            continue
        k_t = torch.tensor(keys, dtype=torch.int64, device=device)
        t_t = torch.full((len(keys),), tid, dtype=torch.int64, device=device)
        dim = storage.embedding_dim(tid)
        padded = torch.zeros(len(keys), max_val, dtype=dtype, device=device)
        padded[:, :dim] = encode_table_values(embs.to(device), dtype)[:, :dim]
        storage.insert(k_t, t_t, padded)
    storage.training = False


def _build_caching_model(
    *,
    training: bool = False,
    external: bool = False,
    dims: Sequence[int] = (8,),
    max_capacity: int = 8192,
    cache_rows: int = 1024,
    score_strategy=DynamicEmbScoreStrategy.TIMESTAMP,
    pooling_mode: DynamicEmbPoolingMode = DynamicEmbPoolingMode.NONE,
    optimizer=EmbOptimType.NONE,
    embedding_dtype: torch.dtype = torch.float32,
    output_dtype: torch.dtype = torch.float32,
    eval_init_value: float = 0.0,
) -> BatchedDynamicEmbeddingTablesV2:
    device_id = torch.cuda.current_device()
    elem_bytes = torch.tensor([], dtype=embedding_dtype).element_size()
    # Size HBM per table so cache gets ``cache_rows`` main slots (< max_capacity).
    opt_mult = (
        3
        if optimizer == EmbOptimType.ADAM
        else 2
        if optimizer == EmbOptimType.EXACT_ADAGRAD
        else 1
    )
    options = [
        DynamicEmbTableOptions(
            dim=d,
            max_capacity=max_capacity,
            init_capacity=max_capacity,
            bucket_capacity=128,
            device_id=device_id,
            index_type=torch.int64,
            embedding_dtype=embedding_dtype,
            training=training,
            caching=True,
            local_hbm_for_values=cache_rows
            * (
                d * opt_mult
                + (
                    16 // elem_bytes
                    if optimizer == EmbOptimType.EXACT_ROWWISE_ADAGRAD
                    else 0
                )
            )
            * elem_bytes,
            score_strategy=score_strategy,
            external_storage=TrackingExternalStorage if external else None,
            initializer_args=DynamicEmbInitializerArgs(
                mode=DynamicEmbInitializerMode.DEBUG
            ),
            eval_initializer_args=DynamicEmbInitializerArgs(
                mode=DynamicEmbInitializerMode.CONSTANT,
                value=eval_init_value,
            ),
        )
        for d in dims
    ]
    model = BatchedDynamicEmbeddingTablesV2(
        table_options=options,
        table_names=[f"t{i}" for i in range(len(dims))],
        feature_table_map=list(range(len(dims))),
        pooling_mode=pooling_mode,
        output_dtype=output_dtype,
        optimizer=optimizer,
        learning_rate=0.1,
    )
    assert model.cache is not None
    if external:
        assert model._storage_layout.cache_policy == CachePolicy.NINE
        assert isinstance(model._storage, TrackingExternalStorage)
    else:
        assert model._storage_layout.cache_policy == CachePolicy.INCLUSIVE
        assert isinstance(model._storage, DynamicEmbStorage)
    return model


def _single_table_offsets(num_keys: int, device: torch.device) -> torch.Tensor:
    return torch.tensor([0, num_keys], dtype=torch.int64, device=device)


def _snapshot_cache_state(cache) -> Dict[Tuple[int, int], Tuple[int, int]]:
    """Return {(table_id, key): (slot, score)} for every key in cache via CONST lookup."""
    state = cache._state
    km = state.key_index_map
    snapshot: Dict[Tuple[int, int], Tuple[int, int]] = {}
    for tid in range(state.num_tables):
        for keys, named_scores, indices in km._batched_export_keys_scores(
            [state.score_policy.name],
            state.device,
            batch_size=65536,
            return_index=True,
            table_id=tid,
        ):
            scores = named_scores[state.score_policy.name]
            for k, slot, sc in zip(
                keys.cpu().tolist(), indices.cpu().tolist(), scores.cpu().tolist()
            ):
                snapshot[(tid, int(k))] = (int(slot), int(sc))
    return snapshot


# ---------------------------------------------------------------------------
# 1. Standalone read-only instance: cold miss -> backfill -> warm hit
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("external", [False, True], ids=["builtin", "external"])
def test_readonly_eval_backfill_and_cache_hit(external: bool):
    """First forward populates GPU cache via storage.find(); second forward hits
    GPU cache with zero storage.find() calls, exact output, and no storage.insert()."""
    dim = 8
    model = _build_caching_model(training=False, external=external, dims=(dim,))
    model.eval()
    model.set_record_cache_metrics(True)

    device = torch.device(f"cuda:{model.device_id}")
    all_keys = list(range(1, 65))
    all_embs = torch.stack([_deterministic_row(0, k, dim) for k in all_keys], dim=0)
    _seed_model_storage(model, {0: (all_keys, all_embs)})

    if external:
        model._storage.forbid_insert = True
        model._storage.reset_tracking()

    first_keys = torch.tensor(all_keys[:32], dtype=torch.int64, device=device)
    first_offsets = _single_table_offsets(first_keys.numel(), device)
    expected_first = all_embs[:32].to(device)

    with (
        patch.object(model._storage, "find", wraps=model._storage.find) as spy_find,
        patch.object(
            model._storage, "insert", wraps=model._storage.insert
        ) as spy_insert,
    ):
        # 1) Cold miss: storage.find called with all 32 keys, backfilled into cache.
        out1 = model(first_keys, first_offsets)
        torch.cuda.synchronize()
        torch.testing.assert_close(out1, expected_first, rtol=0, atol=0)
        assert spy_find.call_count == 1
        assert spy_find.call_args.kwargs.get("copy_mode") == CopyMode.EMBEDDING
        assert spy_insert.call_count == 0
        metrics = model.cache.cache_metrics
        assert metrics[0].item() == 32
        assert metrics[1].item() == 0
        assert metrics[2].item() == 32
        assert metrics[3].item() == 0
        assert int(model.cache.size()) == 32

        # 2) Warm hit: same 32 keys served purely from GPU cache.
        spy_find.reset_mock()
        out2 = model(first_keys, first_offsets)
        torch.cuda.synchronize()
        torch.testing.assert_close(out2, expected_first, rtol=0, atol=0)
        assert spy_find.call_count == 0
        assert spy_insert.call_count == 0
        assert metrics[0].item() == 32
        assert metrics[1].item() == 32
        assert metrics[2].item() == 0
        assert metrics[3].item() == 0

        # 3) Partial hit: 16 cached + 16 uncached -> storage.find only gets 16 uncached.
        spy_find.reset_mock()
        mix_keys = torch.tensor(all_keys[16:48], dtype=torch.int64, device=device)
        mix_offsets = _single_table_offsets(mix_keys.numel(), device)
        out3 = model(mix_keys, mix_offsets)
        torch.cuda.synchronize()
        torch.testing.assert_close(out3, all_embs[16:48].to(device), rtol=0, atol=0)
        assert spy_find.call_count == 1
        found_arg_keys = sorted(spy_find.call_args.args[0].cpu().tolist())
        assert found_arg_keys == all_keys[32:48]
        assert metrics[0].item() == 32
        assert metrics[1].item() == 16
        assert metrics[2].item() == 16
        assert metrics[3].item() == 0
        assert int(model.cache.size()) == 48

        # 4) flush() in read-only mode must NOT write clean cache rows back to storage.
        model.flush()
        assert spy_insert.call_count == 0

    # Ref-counter stays strictly zero in eval.
    counter = model.cache._state.key_index_map._ref_counter
    assert torch.count_nonzero(counter).item() == 0


# ---------------------------------------------------------------------------
# 2. Clean eviction without storage.insert() and fallback re-fill
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("external", [False, True], ids=["builtin", "external"])
def test_readonly_eval_clean_eviction_discards_without_storage_insert(external: bool):
    """When GPU cache fills and evicts, victims are discarded cleanly (storage.insert()
    is never called), and re-querying evicted keys falls back to storage.find() and
    re-populates the cache."""
    dim = 8
    cache_rows = 1024  # 1 main bucket
    total_keys = 2560
    model = _build_caching_model(
        training=False,
        external=external,
        dims=(dim,),
        max_capacity=8192,
        cache_rows=cache_rows,
    )
    model.eval()
    model.set_record_cache_metrics(True)

    device = torch.device(f"cuda:{model.device_id}")
    all_keys = list(range(1, total_keys + 1))
    all_embs = torch.stack([_deterministic_row(0, k, dim) for k in all_keys], dim=0)
    _seed_model_storage(model, {0: (all_keys, all_embs)})

    if external:
        model._storage.forbid_insert = True

    with (
        patch.object(model._storage, "find", wraps=model._storage.find) as spy_find,
        patch.object(
            model._storage, "insert", wraps=model._storage.insert
        ) as spy_insert,
    ):
        # Fill cache in batches of 512 so evictions happen in the single 1024-slot bucket.
        total_evicted = 0
        for start in range(0, total_keys, 512):
            batch_keys = torch.tensor(
                all_keys[start : start + 512], dtype=torch.int64, device=device
            )
            out = model(batch_keys, _single_table_offsets(batch_keys.numel(), device))
            torch.cuda.synchronize()
            torch.testing.assert_close(
                out, all_embs[start : start + 512].to(device), rtol=0, atol=0
            )
            total_evicted += model.cache.cache_metrics[3].item()

        assert total_evicted > 0, "Expected cache evictions once >1024 keys were loaded"
        assert spy_insert.call_count == 0

        # Batch 0 keys were the oldest and should have been evicted from the 1-bucket cache.
        batch0_keys = torch.tensor(all_keys[:512], dtype=torch.int64, device=device)
        batch0_tids = torch.zeros_like(batch0_keys)
        _, in_cache_before, _ = model.cache.lookup(batch0_keys, batch0_tids)
        num_evicted_from_batch0 = int((~in_cache_before).sum().item())
        assert num_evicted_from_batch0 > 0

        # Re-querying batch 0 must fetch evicted keys from storage, match values, and re-cache.
        spy_find.reset_mock()
        out_refetch = model(
            batch0_keys, _single_table_offsets(batch0_keys.numel(), device)
        )
        torch.cuda.synchronize()
        torch.testing.assert_close(
            out_refetch, all_embs[:512].to(device), rtol=0, atol=0
        )
        assert spy_find.call_count == 1
        assert spy_find.call_args.args[0].numel() == num_evicted_from_batch0
        assert spy_insert.call_count == 0

        # Querying batch 0 immediately again hits GPU cache 100%.
        spy_find.reset_mock()
        out_cached = model(
            batch0_keys, _single_table_offsets(batch0_keys.numel(), device)
        )
        torch.cuda.synchronize()
        torch.testing.assert_close(
            out_cached, all_embs[:512].to(device), rtol=0, atol=0
        )
        assert spy_find.call_count == 0
        assert model.cache.cache_metrics[1].item() == 512
        assert spy_insert.call_count == 0


# ---------------------------------------------------------------------------
# 3. Missing keys from storage are never written to GPU cache
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("external", [False, True], ids=["builtin", "external"])
def test_readonly_eval_missing_keys_not_cached(external: bool):
    """Keys absent from storage always fall back to eval_initializer and are never
    inserted into GPU cache."""
    dim = 8
    eval_init = 7.5
    model = _build_caching_model(
        training=False,
        external=external,
        dims=(dim,),
        eval_init_value=eval_init,
    )
    model.eval()
    model.set_record_cache_metrics(True)

    device = torch.device(f"cuda:{model.device_id}")
    present_keys = list(range(1, 17))
    missing_keys = list(range(1001, 1017))
    present_embs = torch.stack(
        [_deterministic_row(0, k, dim) for k in present_keys], dim=0
    )
    _seed_model_storage(model, {0: (present_keys, present_embs)})
    if external:
        model._storage.forbid_insert = True

    mixed = torch.tensor(present_keys + missing_keys, dtype=torch.int64, device=device)
    offsets = _single_table_offsets(mixed.numel(), device)
    expected = torch.cat(
        [
            present_embs.to(device),
            torch.full((len(missing_keys), dim), eval_init, device=device),
        ],
        dim=0,
    )

    with (
        patch.object(model._storage, "find", wraps=model._storage.find) as spy_find,
        patch.object(
            model._storage, "insert", wraps=model._storage.insert
        ) as spy_insert,
    ):
        # First call: 16 found -> cached; 16 missing -> eval_initializer only.
        out1 = model(mixed, offsets)
        torch.cuda.synchronize()
        torch.testing.assert_close(out1, expected, rtol=0, atol=0)
        assert int(model.cache.size()) == len(present_keys)
        metrics = model.cache.cache_metrics
        assert metrics[0].item() == 32
        assert metrics[1].item() == 0
        assert metrics[2].item() == 16
        assert metrics[3].item() == 0

        # Second call: only the 16 missing keys go to storage.find(); 16 present hit cache.
        spy_find.reset_mock()
        out2 = model(mixed, offsets)
        torch.cuda.synchronize()
        torch.testing.assert_close(out2, expected, rtol=0, atol=0)
        assert spy_find.call_count == 1
        assert sorted(spy_find.call_args.args[0].cpu().tolist()) == missing_keys
        assert int(model.cache.size()) == len(present_keys)
        assert metrics[0].item() == 32
        assert metrics[1].item() == 16
        assert metrics[2].item() == 0
        assert metrics[3].item() == 0

        # Batch of strictly missing keys: nothing inserted into cache.
        only_missing = torch.tensor(
            list(range(2001, 2009)), dtype=torch.int64, device=device
        )
        out3 = model(only_missing, _single_table_offsets(only_missing.numel(), device))
        torch.cuda.synchronize()
        torch.testing.assert_close(
            out3, torch.full((8, dim), eval_init, device=device), rtol=0, atol=0
        )
        assert int(model.cache.size()) == len(present_keys)
        assert metrics[0].item() == 8
        assert metrics[1].item() == 0
        assert metrics[2].item() == 0
        assert metrics[3].item() == 0
        assert spy_insert.call_count == 0


# ---------------------------------------------------------------------------
# 4. Pooling & non-pooling paths (with intra-batch duplicates & mixed dims)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("external", [False, True], ids=["builtin", "external"])
def test_readonly_eval_non_pooling_dedup_with_duplicates(external: bool):
    """Non-pooling (sequence) eval deduplicates intra-batch keys per table so
    cache.insert_and_evict receives unique (table_id, key) pairs and storage.find()
    avoids duplicate lookups."""
    dim = 8
    eval_init = -2.25
    model = _build_caching_model(
        training=False,
        external=external,
        dims=(dim, dim),
        pooling_mode=DynamicEmbPoolingMode.NONE,
        eval_init_value=eval_init,
    )
    model.eval()
    model.set_record_cache_metrics(True)

    device = torch.device(f"cuda:{model.device_id}")
    t0_keys = [10, 20, 30]
    t1_keys = [10, 40]  # key 10 exists in both tables with distinct values
    t0_embs = torch.stack([_deterministic_row(0, k, dim) for k in t0_keys], dim=0)
    t1_embs = torch.stack([_deterministic_row(1, k, dim) for k in t1_keys], dim=0)
    _seed_model_storage(model, {0: (t0_keys, t0_embs), 1: (t1_keys, t1_embs)})
    if external:
        model._storage.forbid_insert = True

    # 2 features (table 0, table 1), batch_size = 2 -> 4 bags with heavy duplicates + missing key 999.
    bag_keys = [
        [10, 20, 10, 999],  # f0, b0 (t0)
        [20, 30, 10, 999],  # f0, b1 (t0)
        [10, 40, 10],  # f1, b0 (t1)
        [40, 888, 10],  # f1, b1 (t1)
    ]
    flat_keys = [k for bag in bag_keys for k in bag]
    offsets_list = [0]
    for bag in bag_keys:
        offsets_list.append(offsets_list[-1] + len(bag))

    indices = torch.tensor(flat_keys, dtype=torch.int64, device=device)
    offsets = torch.tensor(offsets_list, dtype=torch.int64, device=device)

    ref_rows = []
    for bag_idx, bag in enumerate(bag_keys):
        tid = 0 if bag_idx < 2 else 1
        present = set(t0_keys if tid == 0 else t1_keys)
        for k in bag:
            if k in present:
                ref_rows.append(_deterministic_row(tid, k, dim))
            else:
                ref_rows.append(torch.full((dim,), eval_init, dtype=torch.float32))
    expected = torch.stack(ref_rows, dim=0).to(device)

    with patch.object(model._storage, "find", wraps=model._storage.find) as spy_find:
        out1 = model(indices, offsets)
        torch.cuda.synchronize()
        torch.testing.assert_close(out1, expected, rtol=0, atol=0)
        assert spy_find.call_count == 1
        queried_pairs = list(
            zip(
                spy_find.call_args.args[1].cpu().tolist(),
                spy_find.call_args.args[0].cpu().tolist(),
            )
        )
        # Strictly unique (table_id, key): 4 in t0 (10,20,30,999) + 3 in t1 (10,40,888) = 7.
        assert len(queried_pairs) == len(set(queried_pairs)) == 7
        assert (
            int(model.cache.size()) == 5
        )  # 3 in t0 + 2 in t1 (999 and 888 not cached)

        # Second call: only the 2 missing keys (t0:999, t1:888) hit storage.find().
        spy_find.reset_mock()
        out2 = model(indices, offsets)
        torch.cuda.synchronize()
        torch.testing.assert_close(out2, expected, rtol=0, atol=0)
        assert spy_find.call_count == 1
        miss_pairs = sorted(
            zip(
                spy_find.call_args.args[1].cpu().tolist(),
                spy_find.call_args.args[0].cpu().tolist(),
            )
        )
        assert miss_pairs == [(0, 999), (1, 888)]


@pytest.mark.parametrize("external", [False, True], ids=["builtin", "external"])
@pytest.mark.parametrize(
    "pooling_mode,weighted,dims",
    [
        (DynamicEmbPoolingMode.SUM, False, (8, 16)),
        (DynamicEmbPoolingMode.MEAN, False, (6, 10)),  # non-vec4 mixed dims
        (DynamicEmbPoolingMode.SUM, True, (8, 12)),
    ],
    ids=["sum_mixed_vec4", "mean_mixed_scalar", "weighted_sum_mixed"],
)
def test_readonly_eval_pooling_mixed_dims_with_duplicates(
    external: bool,
    pooling_mode: DynamicEmbPoolingMode,
    weighted: bool,
    dims: Tuple[int, int],
):
    """Pooling (SUM/MEAN/weighted) with multi-table mixed dims (vec4 & scalar) and
    duplicate keys returns exact pooled results on cold miss and warm cache hit."""
    model = _build_caching_model(
        training=False,
        external=external,
        dims=dims,
        pooling_mode=pooling_mode,
    )
    model.eval()
    model.set_record_cache_metrics(True)

    device = torch.device(f"cuda:{model.device_id}")
    t0_keys = [1, 2, 3]
    t1_keys = [1, 5, 6]
    t0_embs = torch.stack([_deterministic_row(0, k, dims[0]) for k in t0_keys], dim=0)
    t1_embs = torch.stack([_deterministic_row(1, k, dims[1]) for k in t1_keys], dim=0)
    _seed_model_storage(model, {0: (t0_keys, t0_embs), 1: (t1_keys, t1_embs)})
    if external:
        model._storage.forbid_insert = True

    # 2 tables, batch_size=2 -> 4 bags with duplicates.
    bags = [
        [1, 2, 1],  # t0, b0
        [3, 2],  # t0, b1
        [1, 5, 5],  # t1, b0
        [6, 1],  # t1, b1
    ]
    flat_keys = [k for b in bags for k in b]
    offsets_list = [0]
    for b in bags:
        offsets_list.append(offsets_list[-1] + len(b))

    indices = torch.tensor(flat_keys, dtype=torch.int64, device=device)
    offsets = torch.tensor(offsets_list, dtype=torch.int64, device=device)
    weights = (
        torch.linspace(0.5, 2.0, len(flat_keys), dtype=torch.float32, device=device)
        if weighted
        else None
    )

    # Reference pooled output: shape [B, dims[0] + dims[1]].
    ref = torch.zeros(2, sum(dims), dtype=torch.float32)
    w_cpu = weights.cpu().tolist() if weights is not None else [1.0] * len(flat_keys)
    pos = 0
    for bag_idx, bag in enumerate(bags):
        tid = 0 if bag_idx < 2 else 1
        b = bag_idx % 2
        col_start = 0 if tid == 0 else dims[0]
        acc = torch.zeros(dims[tid], dtype=torch.float32)
        for k in bag:
            acc += _deterministic_row(tid, k, dims[tid]) * w_cpu[pos]
            pos += 1
        if pooling_mode == DynamicEmbPoolingMode.MEAN and len(bag) > 0:
            acc /= len(bag)
        ref[b, col_start : col_start + dims[tid]] = acc
    expected = ref.to(device)

    with patch.object(model._storage, "find", wraps=model._storage.find) as spy_find:
        out1 = model(indices, offsets, pooling_weights=weights)
        torch.cuda.synchronize()
        torch.testing.assert_close(out1, expected, rtol=1e-5, atol=1e-5)
        assert spy_find.call_count == 1
        assert int(model.cache.size()) == 6

        spy_find.reset_mock()
        out2 = model(indices, offsets, pooling_weights=weights)
        torch.cuda.synchronize()
        torch.testing.assert_close(out2, expected, rtol=1e-5, atol=1e-5)
        assert spy_find.call_count == 0
        assert model.cache.cache_metrics[1].item() == 6


# ---------------------------------------------------------------------------
# 5. Score strategies (STEP / TIMESTAMP / LFU / NO_EVICTION / CUSTOMIZED / LRU_LFU)
#    + hot-key score refresh & non-degenerate eviction
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("external", [False, True], ids=["builtin", "external"])
@pytest.mark.parametrize(
    "score_strategy",
    [
        DynamicEmbScoreStrategy.TIMESTAMP,
        DynamicEmbScoreStrategy.STEP,
        DynamicEmbScoreStrategy.LFU,
        DynamicEmbScoreStrategy.NO_EVICTION,
        DynamicEmbScoreStrategy.CUSTOMIZED,
        (DynamicEmbScoreStrategy.TIMESTAMP, DynamicEmbScoreStrategy.LFU),
    ],
    ids=["TIMESTAMP", "STEP", "LFU", "NO_EVICTION", "CUSTOMIZED", "LRU_LFU"],
)
def test_readonly_eval_score_strategies_hot_key_retention_and_eviction(
    external: bool,
    score_strategy,
):
    """All score strategies work under read-only eval cache backfill, refresh hit
    hotness (preventing thrashing), and never degenerate to slot-0 thrashing."""
    dim = 8
    cache_rows = 1024  # 1 main bucket
    model = _build_caching_model(
        training=False,
        external=external,
        dims=(dim,),
        max_capacity=4096,
        cache_rows=cache_rows,
        score_strategy=score_strategy,
    )
    model.eval()
    model.set_record_cache_metrics(True)

    device = torch.device(f"cuda:{model.device_id}")
    # Seed 2560 keys in storage.
    all_keys = list(range(1, 2561))
    all_embs = torch.stack([_deterministic_row(0, k, dim) for k in all_keys], dim=0)
    _seed_model_storage(model, {0: (all_keys, all_embs)})
    if external:
        model._storage.forbid_insert = True

    hot_keys = all_keys[:16]
    cold_keys = all_keys[16:1024]  # together hot + cold == 1024 (fills the bucket)
    stream_keys = all_keys[1024:1536]  # 512 brand-new keys triggering 512 evictions

    hot_t = torch.tensor(hot_keys, dtype=torch.int64, device=device)
    cold_t = torch.tensor(cold_keys, dtype=torch.int64, device=device)
    stream_t = torch.tensor(stream_keys, dtype=torch.int64, device=device)

    with (
        patch.object(model._storage, "find", wraps=model._storage.find) as spy_find,
        patch.object(
            model._storage, "insert", wraps=model._storage.insert
        ) as spy_insert,
    ):
        # 1) Insert hot keys first (oldest initially), then fill rest of bucket with cold keys.
        out_hot1 = model(hot_t, _single_table_offsets(hot_t.numel(), device))
        out_cold = model(cold_t, _single_table_offsets(cold_t.numel(), device))
        torch.cuda.synchronize()
        torch.testing.assert_close(out_hot1, all_embs[:16].to(device), rtol=0, atol=0)
        torch.testing.assert_close(
            out_cold, all_embs[16:1024].to(device), rtol=0, atol=0
        )

        # 2) Hit the 16 hot keys repeatedly so their cache recency (LRU) and frequency (LFU)
        #    both strictly exceed the 1008 cold keys.
        for _ in range(3):
            out_hot_hit = model(hot_t, _single_table_offsets(hot_t.numel(), device))
            torch.cuda.synchronize()
            torch.testing.assert_close(
                out_hot_hit, all_embs[:16].to(device), rtol=0, atol=0
            )
            assert model.cache.cache_metrics[1].item() == len(hot_keys)

        # 3) Stream 512 new keys -> forces 512 evictions from the 1024-slot bucket.
        #    Because hit scores were refreshed, ALL 16 hot keys must survive.
        out_stream = model(stream_t, _single_table_offsets(stream_t.numel(), device))
        torch.cuda.synchronize()
        torch.testing.assert_close(
            out_stream, all_embs[1024:1536].to(device), rtol=0, atol=0
        )
        assert model.cache.cache_metrics[3].item() == 512

        spy_find.reset_mock()
        out_hot_after = model(hot_t, _single_table_offsets(hot_t.numel(), device))
        torch.cuda.synchronize()
        torch.testing.assert_close(
            out_hot_after, all_embs[:16].to(device), rtol=0, atol=0
        )
        assert spy_find.call_count == 0, (
            f"Hot keys were unexpectedly evicted under score_strategy={score_strategy}"
        )
        assert model.cache.cache_metrics[1].item() == len(hot_keys)

        # 4) For non-LFU strategies (LRU-based cache), streaming 1024 distinct new keys
        #    in smaller waves must retain all 1024 of them (proving no slot-0 thrashing).
        if score_strategy != DynamicEmbScoreStrategy.LFU or not external:
            wave1 = torch.tensor(all_keys[1536:2048], dtype=torch.int64, device=device)
            wave2 = torch.tensor(all_keys[2048:2560], dtype=torch.int64, device=device)
            model(wave1, _single_table_offsets(wave1.numel(), device))
            model(wave2, _single_table_offsets(wave2.numel(), device))
            torch.cuda.synchronize()

            both_waves = torch.cat([wave1, wave2])
            spy_find.reset_mock()
            out_both = model(
                both_waves, _single_table_offsets(both_waves.numel(), device)
            )
            torch.cuda.synchronize()
            torch.testing.assert_close(
                out_both, all_embs[1536:2560].to(device), rtol=0, atol=0
            )
            assert spy_find.call_count == 0
            assert model.cache.cache_metrics[1].item() == 1024

        assert spy_insert.call_count == 0


# ---------------------------------------------------------------------------
# 6. load() reloading a new checkpoint resets GPU cache
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("external", [False, True], ids=["builtin", "external"])
def test_readonly_eval_load_resets_cache_on_checkpoint_reload(tmp_path, external: bool):
    """Reloading a new checkpoint via load() clears stale entries from GPU cache."""
    dim = 8
    device = torch.device(f"cuda:{torch.cuda.current_device()}")
    keys = list(range(1, 33))
    keys_t = torch.tensor(keys, dtype=torch.int64, device=device)
    offsets = _single_table_offsets(keys_t.numel(), device)

    embs_v1 = torch.stack(
        [_deterministic_row(0, k, dim, scale=1.0) for k in keys], dim=0
    )
    embs_v2 = torch.stack(
        [_deterministic_row(0, k, dim, scale=5.0) for k in keys], dim=0
    )

    ckpt1_dir = str(tmp_path / "ckpt1")
    ckpt2_dir = str(tmp_path / "ckpt2")
    os.makedirs(ckpt1_dir, exist_ok=True)
    os.makedirs(ckpt2_dir, exist_ok=True)

    # Dump two checkpoints with distinct values for the exact same keys.
    src1 = _build_caching_model(training=False, external=external, dims=(dim,))
    _seed_model_storage(src1, {0: (keys, embs_v1)})
    src1.dump(ckpt1_dir)

    src2 = _build_caching_model(training=False, external=external, dims=(dim,))
    _seed_model_storage(src2, {0: (keys, embs_v2)})
    src2.dump(ckpt2_dir)

    # Standalone read-only eval instance loads ckpt1, warms GPU cache, then reloads ckpt2.
    eval_model = _build_caching_model(training=False, external=external, dims=(dim,))
    eval_model.eval()
    eval_model.set_record_cache_metrics(True)

    eval_model.load(ckpt1_dir)
    if external:
        eval_model._storage.forbid_insert = True

    out_v1_cold = eval_model(keys_t, offsets)
    torch.cuda.synchronize()
    torch.testing.assert_close(out_v1_cold, embs_v1.to(device), rtol=0, atol=0)
    assert int(eval_model.cache.size()) == len(keys)

    # Confirm cache hit on ckpt1.
    out_v1_warm = eval_model(keys_t, offsets)
    torch.cuda.synchronize()
    torch.testing.assert_close(out_v1_warm, embs_v1.to(device), rtol=0, atol=0)
    assert eval_model.cache.cache_metrics[1].item() == len(keys)

    # Reload ckpt2 -> cache MUST be reset, no stale ckpt1 hit.
    eval_model.load(ckpt2_dir)
    assert int(eval_model.cache.size()) == 0

    with patch.object(
        eval_model._storage, "find", wraps=eval_model._storage.find
    ) as spy_find:
        out_v2_cold = eval_model(keys_t, offsets)
        torch.cuda.synchronize()
        torch.testing.assert_close(out_v2_cold, embs_v2.to(device), rtol=0, atol=0)
        assert spy_find.call_count == 1
        assert eval_model.cache.cache_metrics[1].item() == 0
        assert eval_model.cache.cache_metrics[2].item() == len(keys)

        # Next lookup hits GPU cache with the new ckpt2 values.
        spy_find.reset_mock()
        out_v2_warm = eval_model(keys_t, offsets)
        torch.cuda.synchronize()
        torch.testing.assert_close(out_v2_warm, embs_v2.to(device), rtol=0, atol=0)
        assert spy_find.call_count == 0
        assert eval_model.cache.cache_metrics[1].item() == len(keys)


# ---------------------------------------------------------------------------
# 7. Overflow & oversized single-batch refusal + ref-counter / metrics accuracy
# ---------------------------------------------------------------------------


def test_readonly_eval_overflow_and_oversized_batch_metrics():
    """Single batch exceeding main bucket spills cleanly to overflow (cacheable),
    and a single batch exceeding main + overflow skips refused slots gracefully
    with exact output and accurate cache_metrics."""
    dim = 8
    cache_rows = 1024  # 1 main bucket + 3 overflow buckets = 4096 total slots
    total_cache_slots = 4 * cache_rows
    num_keys = 5000

    model = _build_caching_model(
        training=False,
        external=False,
        dims=(dim,),
        max_capacity=16384,
        cache_rows=cache_rows,
    )
    model.eval()
    model.set_record_cache_metrics(True)
    device = torch.device(f"cuda:{model.device_id}")

    all_keys = list(range(1, num_keys + 1))
    all_embs = torch.stack([_deterministic_row(0, k, dim) for k in all_keys], dim=0)
    _seed_model_storage(model, {0: (all_keys, all_embs)})

    with (
        patch.object(model._storage, "find", wraps=model._storage.find) as spy_find,
        patch.object(
            model._storage, "insert", wraps=model._storage.insert
        ) as spy_insert,
    ):
        # 1) Batch of 1500 keys (>1024 main bucket, <4096 total): uses overflow cleanly.
        k1500 = torch.tensor(all_keys[:1500], dtype=torch.int64, device=device)
        out1 = model(k1500, _single_table_offsets(1500, device))
        torch.cuda.synchronize()
        torch.testing.assert_close(out1, all_embs[:1500].to(device), rtol=0, atol=0)
        metrics = model.cache.cache_metrics
        assert metrics[0].item() == 1500
        assert metrics[1].item() == 0
        assert metrics[2].item() == 1500
        assert metrics[3].item() == 0

        # Repeat 1500 keys: 100% hit including overflow entries!
        spy_find.reset_mock()
        out1_hit = model(k1500, _single_table_offsets(1500, device))
        torch.cuda.synchronize()
        torch.testing.assert_close(out1_hit, all_embs[:1500].to(device), rtol=0, atol=0)
        assert spy_find.call_count == 0
        assert metrics[0].item() == 1500
        assert metrics[1].item() == 1500

        # 2) Reset cache, then query 5000 keys in ONE batch (>4096 main + overflow).
        #    Must NOT raise RuntimeError; output exact; metrics excludes refused inserts.
        model.reset_cache_states()
        k5000 = torch.tensor(all_keys, dtype=torch.int64, device=device)
        out_big = model(k5000, _single_table_offsets(num_keys, device))
        torch.cuda.synchronize()
        torch.testing.assert_close(out_big, all_embs.to(device), rtol=0, atol=0)
        assert metrics[0].item() == num_keys
        assert metrics[1].item() == 0
        assert metrics[2].item() == total_cache_slots
        assert metrics[3].item() == 0
        assert int(model.cache.size()) == total_cache_slots
        assert spy_insert.call_count == 0

        # Ref-counter stays strictly zero throughout.
        counter = model.cache._state.key_index_map._ref_counter
        assert torch.count_nonzero(counter).item() == 0


# ---------------------------------------------------------------------------
# 8. Layout compatibility: value_dim == emb_dim, value_dim > emb_dim, and FP8
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "optimizer,emb_dtype,out_dtype",
    [
        (EmbOptimType.NONE, torch.float32, torch.float32),
        (EmbOptimType.SGD, torch.float16, torch.float16),
        (EmbOptimType.ADAM, torch.float32, torch.float32),
        (EmbOptimType.EXACT_ROWWISE_ADAGRAD, FP8_STORAGE_DTYPE, torch.float16),
    ],
    ids=["none_fp32", "sgd_fp16", "adam_fp32_optstate", "rowwise_adagrad_fp8"],
)
def test_readonly_eval_cache_layout_compatibility(optimizer, emb_dtype, out_dtype):
    """CopyMode.EMBEDDING backfill works both when value_dim == emb_dim and when
    value_dim > emb_dim (optimizer state columns present), including fp8 storage."""
    dim = 8
    model = _build_caching_model(
        training=False,
        external=False,
        dims=(dim,),
        optimizer=optimizer,
        embedding_dtype=emb_dtype,
        output_dtype=out_dtype,
    )
    model.eval()
    model.set_record_cache_metrics(True)
    device = torch.device(f"cuda:{model.device_id}")

    keys = list(range(1, 25))
    # Keep values well inside fp8 [-1.75, 1.75] range.
    raw_embs = torch.stack(
        [
            torch.linspace(-0.5, 0.5, dim, dtype=torch.float32) + (k % 7) * 0.1
            for k in keys
        ],
        dim=0,
    )
    _seed_model_storage(model, {0: (keys, raw_embs)})

    # Expected decoded output matches storage precision.
    expected = decode_table_values(
        encode_table_values(raw_embs.to(device), emb_dtype), out_dtype
    )

    k_t = torch.tensor(keys, dtype=torch.int64, device=device)
    offsets = _single_table_offsets(k_t.numel(), device)

    with patch.object(model._storage, "find", wraps=model._storage.find) as spy_find:
        out1 = model(k_t, offsets)
        torch.cuda.synchronize()
        torch.testing.assert_close(out1, expected, rtol=0, atol=0)
        assert spy_find.call_count == 1
        assert model.cache.cache_metrics[2].item() == len(keys)

        spy_find.reset_mock()
        out2 = model(k_t, offsets)
        torch.cuda.synchronize()
        torch.testing.assert_close(out2, expected, rtol=0, atol=0)
        assert spy_find.call_count == 0
        assert model.cache.cache_metrics[1].item() == len(keys)


# ---------------------------------------------------------------------------
# 9. Training instance switched to model.eval() -> ZERO cache side effects
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("external", [False, True], ids=["builtin", "external"])
@pytest.mark.parametrize(
    "score_strategy",
    [
        DynamicEmbScoreStrategy.TIMESTAMP,
        DynamicEmbScoreStrategy.LFU,
        DynamicEmbScoreStrategy.STEP,
    ],
    ids=["TIMESTAMP", "LFU", "STEP"],
)
@pytest.mark.parametrize(
    "pooling_mode",
    [DynamicEmbPoolingMode.NONE, DynamicEmbPoolingMode.SUM],
    ids=["sequence", "pooled"],
)
def test_training_instance_eval_mode_has_zero_cache_side_effects(
    external: bool,
    score_strategy: DynamicEmbScoreStrategy,
    pooling_mode: DynamicEmbPoolingMode,
):
    """When options.training=True and module.eval() is called (mid-training validation),
    eval misses MUST NOT insert into GPU cache, MUST NOT evict, and MUST NOT alter any
    existing cache keys, slots, or eviction scores."""
    dim = 8
    model = _build_caching_model(
        training=True,
        external=external,
        dims=(dim,),
        max_capacity=4096,
        cache_rows=1024,
        score_strategy=score_strategy,
        pooling_mode=pooling_mode,
        optimizer=EmbOptimType.SGD,
        eval_init_value=3.0,
    )
    model.set_record_cache_metrics(True)
    device = torch.device(f"cuda:{model.device_id}")

    keys_a = list(range(1, 33))  # trained -> resident in GPU cache
    keys_b = list(range(101, 133))  # resident in storage only (not in GPU cache)
    keys_c = list(range(501, 517))  # missing from both cache and storage

    # Seed keys_b directly in backing storage so eval hits storage for keys_b.
    embs_b = torch.stack([_deterministic_row(0, k, dim) for k in keys_b], dim=0)
    _seed_model_storage(model, {0: (keys_b, embs_b)})

    # Run 1 training step on keys_a so keys_a live in GPU cache with trained values & scores.
    ka_t = torch.tensor(keys_a, dtype=torch.int64, device=device)
    model.train()
    out_train = model(ka_t, _single_table_offsets(ka_t.numel(), device))
    out_train.sum().backward()
    torch.cuda.synchronize()

    cache_size_before = int(model.cache.size())
    assert cache_size_before == len(keys_a)
    snapshot_before = _snapshot_cache_state(model.cache)
    assert len(snapshot_before) == len(keys_a)

    # Switch to mid-training eval().
    model.eval()
    if external:
        model._storage.forbid_insert = True

    with patch.object(
        model._storage, "insert", wraps=model._storage.insert
    ) as spy_insert:
        # 1) Query keys_b (miss in cache, hit in storage) with duplicates.
        kb_dup = torch.tensor(keys_b + keys_b[:8], dtype=torch.int64, device=device)
        out_b = model(kb_dup, _single_table_offsets(kb_dup.numel(), device))
        torch.cuda.synchronize()
        assert spy_insert.call_count == 0
        assert model.cache.cache_metrics[1].item() == 0
        assert model.cache.cache_metrics[2].item() == 0
        assert model.cache.cache_metrics[3].item() == 0

        if pooling_mode == DynamicEmbPoolingMode.NONE:
            expected_b = torch.cat([embs_b, embs_b[:8]], dim=0).to(device)
            torch.testing.assert_close(out_b, expected_b, rtol=0, atol=0)
        else:
            expected_b_sum = (
                (embs_b.sum(dim=0) + embs_b[:8].sum(dim=0)).unsqueeze(0).to(device)
            )
            torch.testing.assert_close(out_b, expected_b_sum, rtol=1e-5, atol=1e-5)

        # 2) Query keys_a (hits in cache) and keys_c (missing everywhere).
        kac_t = torch.tensor(keys_a + keys_c, dtype=torch.int64, device=device)
        _ = model(kac_t, _single_table_offsets(kac_t.numel(), device))
        torch.cuda.synchronize()
        assert spy_insert.call_count == 0
        assert model.cache.cache_metrics[1].item() == len(keys_a)
        assert model.cache.cache_metrics[2].item() == 0
        assert model.cache.cache_metrics[3].item() == 0

    # Verify GPU cache keys, slots, and scores are 100% IDENTICAL to before eval().
    assert int(model.cache.size()) == cache_size_before
    snapshot_after = _snapshot_cache_state(model.cache)
    assert snapshot_after == snapshot_before

    # Double-check keys_b are still absent from cache (via CONST lookup).
    kb_t = torch.tensor(keys_b, dtype=torch.int64, device=device)
    const_arg = get_find_score_arg(
        model.cache._state, kb_t.numel(), device, const_lookup=True
    )
    _, founds_b, _ = model.cache.key_index_map.lookup_with_overflow(
        kb_t, torch.zeros_like(kb_t), const_arg
    )
    assert not bool(founds_b.any())


# ---------------------------------------------------------------------------
# 10. Additional edge cases: empty batch, output_alloc, PRECISE_CUSTOMIZED,
#     LFU frequency_counters, and DEMB_DETERMINISM_MODE
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "pooling_mode",
    [DynamicEmbPoolingMode.NONE, DynamicEmbPoolingMode.SUM],
    ids=["sequence", "pooled"],
)
def test_readonly_eval_empty_batch(pooling_mode: DynamicEmbPoolingMode):
    """Empty input batch (0 keys) runs cleanly in both sequence and pooled eval."""
    dim = 8
    model = _build_caching_model(
        training=False,
        external=True,
        dims=(dim,),
        pooling_mode=pooling_mode,
    )
    model.eval()
    model._storage.forbid_insert = True
    device = torch.device(f"cuda:{model.device_id}")

    empty_keys = torch.empty(0, dtype=torch.int64, device=device)
    offsets = torch.zeros(3, dtype=torch.int64, device=device)  # batch_size=2, 0 keys
    out = model(empty_keys, offsets)
    torch.cuda.synchronize()
    if pooling_mode == DynamicEmbPoolingMode.NONE:
        assert tuple(out.shape) == (0, dim)
    else:
        assert tuple(out.shape) == (2, dim)
        assert out.eq(0).all()
    assert int(model.cache.size()) == 0


def test_readonly_eval_sequence_output_alloc_with_duplicates_and_fp8():
    """Sequence eval with output_alloc + out_rows permutation + duplicates + fp8
    storage decodes into the allocated buffer accurately on both cold miss and hit."""
    dim = 8
    model = _build_caching_model(
        training=False,
        external=False,
        dims=(dim,),
        pooling_mode=DynamicEmbPoolingMode.NONE,
        optimizer=EmbOptimType.EXACT_ROWWISE_ADAGRAD,
        embedding_dtype=FP8_STORAGE_DTYPE,
        output_dtype=torch.float16,
    )
    model.eval()
    device = torch.device(f"cuda:{model.device_id}")

    keys = [1, 2, 3, 4]
    raw_embs = torch.stack(
        [
            torch.linspace(-0.5, 0.5, dim, dtype=torch.float32) + i * 0.1
            for i in range(4)
        ],
        dim=0,
    )
    _seed_model_storage(model, {0: (keys, raw_embs)})
    decoded = decode_table_values(
        encode_table_values(raw_embs.to(device), FP8_STORAGE_DTYPE), torch.float16
    )

    seq = [3, 1, 3, 2, 4, 1]
    indices = torch.tensor(seq, dtype=torch.int64, device=device)
    offsets = _single_table_offsets(len(seq), device)
    perm = torch.tensor([5, 3, 0, 4, 1, 2], dtype=torch.int32, device=device)

    expected = torch.empty(len(seq), dim, dtype=torch.float16, device=device)
    for pos, k in enumerate(seq):
        expected[perm[pos].item()] = decoded[k - 1]

    def alloc(rows: int, cols: int, dtype: torch.dtype):
        buf = torch.full((rows, cols), -1.0, dtype=dtype, device=device)
        return buf, perm

    model.output_alloc = alloc
    out1 = model(indices, offsets)
    torch.cuda.synchronize()
    torch.testing.assert_close(out1, expected, rtol=0, atol=0)

    # Second call hits cache and writes the same permuted rows.
    with patch.object(model._storage, "find", wraps=model._storage.find) as spy_find:
        out2 = model(indices, offsets)
        torch.cuda.synchronize()
        torch.testing.assert_close(out2, expected, rtol=0, atol=0)
        assert spy_find.call_count == 0


@pytest.mark.parametrize("external", [False, True], ids=["builtin", "external"])
def test_readonly_eval_precise_customized_without_input_scores(external: bool):
    """PRECISE_CUSTOMIZED tables accept eval calls with scores=None and still
    backfill and evict cleanly via GPU-clock LRU."""
    dim = 8
    model = _build_caching_model(
        training=False,
        external=external,
        dims=(dim,),
        max_capacity=4096,
        cache_rows=1024,
        score_strategy=DynamicEmbScoreStrategy.PRECISE_CUSTOMIZED,
    )
    model.eval()
    model.set_record_cache_metrics(True)
    device = torch.device(f"cuda:{model.device_id}")

    keys = list(range(1, 33))
    embs = torch.stack([_deterministic_row(0, k, dim) for k in keys], dim=0)
    _seed_model_storage(model, {0: (keys, embs)})
    if external:
        model._storage.forbid_insert = True

    k_t = torch.tensor(keys, dtype=torch.int64, device=device)
    offsets = _single_table_offsets(k_t.numel(), device)

    out1 = model(k_t, offsets)
    torch.cuda.synchronize()
    torch.testing.assert_close(out1, embs.to(device), rtol=0, atol=0)
    assert model.cache.cache_metrics[2].item() == len(keys)

    with patch.object(model._storage, "find", wraps=model._storage.find) as spy_find:
        out2 = model(k_t, offsets)
        torch.cuda.synchronize()
        torch.testing.assert_close(out2, embs.to(device), rtol=0, atol=0)
        assert spy_find.call_count == 0
        assert model.cache.cache_metrics[1].item() == len(keys)


def test_readonly_eval_lfu_external_uses_frequency_counters():
    """On a read-only NINE LFU cache, explicit frequency_counters boost key
    frequency so high-frequency keys survive eviction over lower-frequency keys."""
    dim = 8
    model = _build_caching_model(
        training=False,
        external=True,
        dims=(dim,),
        max_capacity=4096,
        cache_rows=1024,
        score_strategy=DynamicEmbScoreStrategy.LFU,
    )
    model.eval()
    model.set_record_cache_metrics(True)
    device = torch.device(f"cuda:{model.device_id}")

    all_keys = list(range(1, 1537))
    all_embs = torch.stack([_deterministic_row(0, k, dim) for k in all_keys], dim=0)
    _seed_model_storage(model, {0: (all_keys, all_embs)})
    model._storage.forbid_insert = True

    # Insert keys [1..16] with frequency=10 each, then [17..1024] with frequency=1.
    hot_t = torch.tensor(all_keys[:16], dtype=torch.int64, device=device)
    hot_freq = torch.full((16,), 10, dtype=torch.int64, device=device)
    model(hot_t, _single_table_offsets(16, device), frequency_counters=hot_freq)

    cold_t = torch.tensor(all_keys[16:1024], dtype=torch.int64, device=device)
    cold_freq = torch.ones(1008, dtype=torch.int64, device=device)
    model(cold_t, _single_table_offsets(1008, device), frequency_counters=cold_freq)

    # Stream 512 new keys with frequency=1 -> must evict cold keys, NOT the freq=10 hot keys.
    stream_t = torch.tensor(all_keys[1024:1536], dtype=torch.int64, device=device)
    stream_freq = torch.ones(512, dtype=torch.int64, device=device)
    model(stream_t, _single_table_offsets(512, device), frequency_counters=stream_freq)
    torch.cuda.synchronize()

    with patch.object(model._storage, "find", wraps=model._storage.find) as spy_find:
        out_hot = model(hot_t, _single_table_offsets(16, device))
        torch.cuda.synchronize()
        torch.testing.assert_close(out_hot, all_embs[:16].to(device), rtol=0, atol=0)
        assert spy_find.call_count == 0
        assert model.cache.cache_metrics[1].item() == 16


def test_readonly_eval_determinism_mode(monkeypatch):
    """DEMB_DETERMINISM_MODE works cleanly with read-only eval cache backfill & eviction."""
    monkeypatch.setenv("DEMB_DETERMINISM_MODE", "1")
    dim = 8
    model = _build_caching_model(
        training=False,
        external=True,
        dims=(dim,),
        max_capacity=4096,
        cache_rows=1024,
    )
    model.eval()
    device = torch.device(f"cuda:{model.device_id}")

    all_keys = list(range(1, 1601))
    all_embs = torch.stack([_deterministic_row(0, k, dim) for k in all_keys], dim=0)
    _seed_model_storage(model, {0: (all_keys, all_embs)})
    model._storage.forbid_insert = True

    k1 = torch.tensor(all_keys[:800], dtype=torch.int64, device=device)
    k2 = torch.tensor(all_keys[800:], dtype=torch.int64, device=device)
    torch.testing.assert_close(
        model(k1, _single_table_offsets(800, device)), all_embs[:800].to(device)
    )
    torch.testing.assert_close(
        model(k2, _single_table_offsets(800, device)), all_embs[800:].to(device)
    )
    # Re-query k2 -> all 800 hit cache.
    with patch.object(model._storage, "find", wraps=model._storage.find) as spy_find:
        torch.testing.assert_close(
            model(k2, _single_table_offsets(800, device)), all_embs[800:].to(device)
        )
        assert spy_find.call_count == 0
