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

"""Unified ``PrefetchTrainPipelineSparseDist`` coverage for EC and EBC lookups.

Verifies:
1. Precomputed per-group prefetch eligibility and keyword-argument dispatch in
   ``GroupedPooledEmbeddingsLookup`` (mixed DynamicEmb, ``FUSED``, and
   ``FUSED_UVM_CACHING`` groups, empty/static-only lookups, and backend-side
   dtype normalization in ``BatchedDynamicEmbeddingTablesV2.prefetch``).
2. End-to-end ``PrefetchTrainPipelineSparseDist`` vs ``TrainPipelineSparseDist``
   parity across shared EC and EBC configurations (owner-pooled ROW_WISE and
   TABLE_ROW_WISE, weighted LFU, requester-deduplicated LFU, and mixed static
   ``FUSED`` + DynamicEmb collections).
3. Cache eviction while adjacent batches share hot keys, asserting that
   evictions actually occur on the prefetch stream and that outputs, weights,
   optimizer states, scores, and reference counters remain exact.
"""

import logging
import os
import tempfile
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any, Dict, List, Tuple
from unittest.mock import MagicMock

import pytest
import torch
import torch.distributed as dist
from dynamicemb import (
    DynamicEmbInitializerArgs,
    DynamicEmbInitializerMode,
    DynamicEmbScoreStrategy,
    DynamicEmbTableOptions,
    EmbOptimType,
    get_table_value_bytes,
)
from dynamicemb.batched_dynamicemb_tables import BatchedDynamicEmbeddingTablesV2
from dynamicemb.dump_load import get_dynamic_emb_module
from dynamicemb.optimizer import DynamicEmbOptimType
from dynamicemb.planner import (
    DynamicEmbeddingShardingPlanner,
    DynamicEmbParameterConstraints,
)
from dynamicemb.score.kjt import ScoredKeyedJaggedTensor
from dynamicemb.shard import (
    DynamicEmbeddingBagCollectionSharder,
    DynamicEmbeddingCollectionSharder,
)
from dynamicemb.shard.rw_sharding import (
    GroupedPooledEmbeddingsLookup,
    _pooled_config_needs_prefetch,
)
from fbgemm_gpu.split_table_batched_embeddings_ops_training import (
    SplitTableBatchedEmbeddingBagsCodegen,
)
from torch import nn
from torchrec.distributed.embedding_types import EmbeddingComputeKernel
from torchrec.distributed.model_parallel import DistributedModelParallel
from torchrec.distributed.planner import Topology
from torchrec.distributed.train_pipeline import (
    PrefetchTrainPipelineSparseDist,
    TrainPipelineSparseDist,
)
from torchrec.distributed.types import ShardingType
from torchrec.modules.embedding_configs import (
    EmbeddingBagConfig,
    EmbeddingConfig,
    PoolingType,
)
from torchrec.modules.embedding_modules import (
    EmbeddingBagCollection,
    EmbeddingCollection,
)
from torchrec.optim.keyed import KeyedOptimizerWrapper
from torchrec.optim.optimizers import in_backward_optimizer_filter
from torchrec.sparse.jagged_tensor import KeyedJaggedTensor
from torchrec.streamable import Pipelineable

DIM = 16
CACHE_ROWS = 1024


@pytest.fixture(scope="module", autouse=True)
def _dist_init():
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    initialized_here = False
    store_path = None
    if not dist.is_initialized():
        if os.environ.get("WORLD_SIZE") is not None:
            torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", 0)))
            dist.init_process_group(backend="nccl")
        else:
            torch.cuda.set_device(0)
            fd, store_path = tempfile.mkstemp(prefix="demb_prefetch_pipe_")
            os.close(fd)
            os.unlink(store_path)
            dist.init_process_group(
                backend="nccl",
                store=dist.FileStore(store_path, 1),
                rank=0,
                world_size=1,
            )
        initialized_here = True
    else:
        torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", 0)))
    yield
    if initialized_here and dist.is_initialized():
        dist.destroy_process_group()
    if store_path and os.path.exists(store_path):
        os.unlink(store_path)


def _make_lookup(
    modules: List[Any], splits: List[int]
) -> GroupedPooledEmbeddingsLookup:
    lookup = object.__new__(GroupedPooledEmbeddingsLookup)
    lookup._emb_modules = modules
    lookup._feature_splits = splits
    lookup._group_needs_prefetch = [
        isinstance(getattr(op, "emb_module", None), BatchedDynamicEmbeddingTablesV2)
        or _pooled_config_needs_prefetch(op.config)
        for op in modules
    ]
    lookup._need_prefetch = any(lookup._group_needs_prefetch)
    return lookup


def test_grouped_pooled_lookup_prefetch_dispatch(caplog):
    """Precomputed eligibility dispatches DynamicEmb/UVM groups and skips FUSED."""
    demb_calls, uvm_calls = [], []

    class _FakeDynamicEmb(BatchedDynamicEmbeddingTablesV2):
        def __init__(self):
            self.index_type = torch.int64
            self.per_key_score = True

        def prefetch(self, **kwargs):
            demb_calls.append(kwargs)

    class _FakeUVM(SplitTableBatchedEmbeddingBagsCodegen):
        def __init__(self):
            self.prefetch_pipeline = True

        def prefetch(self, **kwargs):
            uvm_calls.append(kwargs)

    fused_emb = MagicMock(spec=SplitTableBatchedEmbeddingBagsCodegen)
    fused_emb.prefetch_pipeline = False

    def _op(kernel, emb):
        cfg = SimpleNamespace(embedding_tables=[SimpleNamespace(compute_kernel=kernel)])
        return SimpleNamespace(config=cfg, emb_module=emb)

    fused_op = _op(EmbeddingComputeKernel.FUSED, fused_emb)
    lookup = _make_lookup(
        [
            _op(EmbeddingComputeKernel.CUSTOMIZED_KERNEL, _FakeDynamicEmb()),
            fused_op,
            _op(EmbeddingComputeKernel.FUSED_UVM_CACHING, _FakeUVM()),
        ],
        [1, 1, 1],
    )
    assert lookup._group_needs_prefetch == [True, False, True]
    assert lookup._need_prefetch is True

    kjt = KeyedJaggedTensor.from_lengths_sync(
        keys=["f_demb", "f_fused", "f_uvm"],
        values=torch.tensor([10, 20, 30, 40, 50], dtype=torch.int32),
        lengths=torch.tensor([2, 1, 2], dtype=torch.int32),
        weights=torch.tensor([0.5, 1.5, 1.0, 2.0, 3.0], dtype=torch.float32),
    )
    scored = ScoredKeyedJaggedTensor.from_kjt(
        kjt, torch.tensor([101, 102, 103, 104, 105], dtype=torch.int64)
    )
    stream = torch.cuda.Stream()

    with caplog.at_level(logging.ERROR):
        lookup.prefetch(scored, forward_stream=stream)

    assert len(demb_calls) == 1
    assert demb_calls[0]["indices"].dtype == torch.int32
    assert demb_calls[0]["indices"].tolist() == [10, 20]
    assert demb_calls[0]["offsets"].tolist() == [0, 2]
    assert demb_calls[0]["forward_stream"] is stream
    assert "frequency_counters" not in demb_calls[0]
    assert demb_calls[0]["scores"].tolist() == [101, 102]

    fused_emb.prefetch.assert_not_called()
    assert [r for r in caplog.records if r.levelno >= logging.ERROR] == []
    assert len(uvm_calls) == 1
    assert uvm_calls[0]["indices"].tolist() == [40, 50]
    assert uvm_calls[0]["forward_stream"] is stream

    # Empty and FUSED-only lookups return early without splitting the KJT.
    for modules, splits in (([], []), ([fused_op], [1])):
        noop = _make_lookup(modules, splits)
        assert noop._need_prefetch is False
        mock_kjt = MagicMock(spec=KeyedJaggedTensor)
        noop.prefetch(mock_kjt)
        mock_kjt.split.assert_not_called()


def test_batched_tables_prefetch_normalizes_dtypes():
    """BatchedDynamicEmbeddingTablesV2.prefetch accepts int32 indices and offsets."""
    device = torch.device(f"cuda:{torch.cuda.current_device()}")
    option = DynamicEmbTableOptions(
        dim=DIM,
        max_capacity=CACHE_ROWS,
        init_capacity=CACHE_ROWS,
        bucket_capacity=128,
        device_id=device.index,
        index_type=torch.int64,
        embedding_dtype=torch.float32,
        local_hbm_for_values=1024**3,
    )
    mod = BatchedDynamicEmbeddingTablesV2(
        table_options=[option],
        table_names=["t0"],
        feature_table_map=[0],
        optimizer=EmbOptimType.SGD,
        learning_rate=0.01,
    )
    default_stream = torch.cuda.current_stream(device)
    prefetch_stream = torch.cuda.Stream(device=device)
    indices = torch.tensor([1, 2, 3, 2], dtype=torch.int32, device=device)
    offsets = torch.tensor([0, 2, 4], dtype=torch.int32, device=device)
    with torch.cuda.stream(prefetch_stream):
        prefetch_stream.wait_stream(default_stream)
        mod.prefetch(
            indices=indices,
            offsets=offsets,
            forward_stream=default_stream,
            batch_size_per_feature_per_rank=[[2]],
        )
    default_stream.wait_stream(prefetch_stream)
    assert len(mod._prefetch_states) == 1
    mod(indices=indices, offsets=offsets).sum().backward()
    torch.cuda.synchronize()
    assert not mod._prefetch_states


@dataclass(frozen=True)
class _Case:
    name: str
    kind: str
    optimizer: Any = EmbOptimType.SGD
    score_strategy: DynamicEmbScoreStrategy = DynamicEmbScoreStrategy.STEP
    sharding_type: ShardingType = ShardingType.ROW_WISE
    is_weighted: bool = False
    use_index_dedup: bool = False
    mixed_static: bool = False
    num_embeddings: int = 4096


@dataclass
class _Batch(Pipelineable):
    features: KeyedJaggedTensor
    target: torch.Tensor

    def to(self, device: torch.device, non_blocking: bool = False) -> "_Batch":
        return _Batch(
            features=self.features.to(device, non_blocking=non_blocking),
            target=self.target.to(device, non_blocking=non_blocking),
        )

    def record_stream(self, stream: torch.cuda.Stream) -> None:
        self.features.record_stream(stream)
        self.target.record_stream(stream)

    def pin_memory(self) -> "_Batch":
        return _Batch(
            features=self.features.pin_memory(),
            target=self.target.pin_memory(),
        )


def _ec_rows(out, feature_names: List[str]) -> torch.Tensor:
    return torch.cat([out[k].values() for k in feature_names], dim=0)


torch.fx.wrap("_ec_rows")


class _CollectionModel(nn.Module):
    def __init__(
        self, collection: nn.Module, feature_names: List[str], *, is_ec: bool
    ) -> None:
        super().__init__()
        self.collection = collection
        self._feature_names = feature_names
        self._is_ec = is_ec
        self.proj = nn.Linear(DIM, 1, bias=False)
        with torch.no_grad():
            self.proj.weight.fill_(1e-3)

    def forward(self, batch: _Batch) -> Tuple[torch.Tensor, torch.Tensor]:
        out = self.collection(batch.features)
        rows = _ec_rows(out, self._feature_names) if self._is_ec else out.values()
        pred = self.proj(rows.reshape(-1, DIM)).squeeze(-1)
        loss = torch.nn.functional.smooth_l1_loss(pred, batch.target.expand_as(pred))
        return loss, pred


def _build_model(
    case: _Case, device: torch.device, world_size: int, local_size: int
) -> Tuple[DistributedModelParallel, KeyedOptimizerWrapper]:
    specs = [
        ("t0", ["f0", "f1"], PoolingType.SUM),
        ("t1", ["f2"], PoolingType.SUM if case.mixed_static else PoolingType.MEAN),
    ]
    if case.mixed_static:
        specs.append(("t_static", ["f_static"], PoolingType.SUM))
    feature_names = [f for _, feats, _ in specs for f in feats]

    if case.kind == "ec":
        tables = [
            EmbeddingConfig(
                name=name,
                embedding_dim=DIM,
                num_embeddings=case.num_embeddings,
                feature_names=feats,
            )
            for name, feats, _ in specs
        ]
        collection: nn.Module = EmbeddingCollection(
            tables=tables, device=torch.device("meta")
        )
    else:
        tables = [
            EmbeddingBagConfig(
                name=name,
                embedding_dim=DIM,
                num_embeddings=case.num_embeddings,
                feature_names=feats,
                pooling=pooling,
            )
            for name, feats, pooling in specs
        ]
        collection = EmbeddingBagCollection(
            tables=tables, is_weighted=case.is_weighted, device=torch.device("meta")
        )

    model = _CollectionModel(collection, feature_names, is_ec=(case.kind == "ec"))
    model.proj.to(device)

    constraints: Dict[str, DynamicEmbParameterConstraints] = {}
    for table in tables:
        if table.name == "t_static":
            constraints[table.name] = DynamicEmbParameterConstraints(
                sharding_types=[case.sharding_type.value],
                compute_kernels=[EmbeddingComputeKernel.FUSED.value],
                use_dynamicemb=False,
            )
            continue
        row_bytes = (
            get_table_value_bytes(table, case.optimizer, 1) // table.num_embeddings
        )
        constraints[table.name] = DynamicEmbParameterConstraints(
            sharding_types=[case.sharding_type.value],
            enforce_hbm=False,
            use_dynamicemb=True,
            dynamicemb_options=DynamicEmbTableOptions(
                caching=True,
                global_hbm_for_values=CACHE_ROWS * row_bytes * world_size,
                bucket_capacity=128,
                dist_type="roundrobin",
                score_strategy=case.score_strategy,
                initializer_args=DynamicEmbInitializerArgs(
                    mode=DynamicEmbInitializerMode.DEBUG
                ),
            ),
        )

    fused_params = {
        "optimizer": case.optimizer,
        "learning_rate": 1e-3,
        "stochastic_rounding": False,
    }
    if case.optimizer == DynamicEmbOptimType.FTRL:
        fused_params.update({"beta": 1.0, "lambda1": 0.01, "lambda2": 0.01})

    sharder_cls = (
        DynamicEmbeddingCollectionSharder
        if case.kind == "ec"
        else DynamicEmbeddingBagCollectionSharder
    )
    sharder = sharder_cls(
        use_index_dedup=case.use_index_dedup, fused_params=fused_params
    )
    planner = DynamicEmbeddingShardingPlanner(
        topology=Topology(
            world_size=world_size, local_world_size=local_size, compute_device="cuda"
        ),
        constraints=constraints,
    )
    plan = planner.collective_plan(model, [sharder], dist.group.WORLD)
    dmp = DistributedModelParallel(
        module=model, device=device, sharders=[sharder], plan=plan
    )
    if case.mixed_static:
        with torch.no_grad():
            for name, param in dmp.named_parameters():
                if "t_static" in name:
                    param.fill_(0.125)
    dense_opt = KeyedOptimizerWrapper(
        dict(in_backward_optimizer_filter(dmp.named_parameters())),
        lambda params: torch.optim.SGD(params, lr=1e-4),
    )
    return dmp, dense_opt


def _make_batches(
    case: _Case, *, num_batches: int, rank: int, cold_keys_per_bag: int = 1
) -> List[_Batch]:
    keys_order = ["f0", "f1", "f2"] + (["f_static"] if case.mixed_static else [])
    batches: List[_Batch] = []
    next_cold = 1000 + rank * 100_000
    for step in range(num_batches):
        values, lengths, weights = [], [], []
        for f_idx, key in enumerate(keys_order):
            for b in range(4):
                hot = 1 + ((b + step + f_idx) % 12)
                cold = range(next_cold, next_cold + cold_keys_per_bag)
                next_cold += cold_keys_per_bag
                if key == "f_static":
                    cold = [k % case.num_embeddings for k in cold]
                bag = [hot, hot, *cold]
                values.extend(bag)
                lengths.append(len(bag))
                if case.is_weighted:
                    weights.extend([0.5, 0.25] + [1.0] * cold_keys_per_bag)
        kjt = KeyedJaggedTensor.from_lengths_sync(
            keys=keys_order,
            values=torch.tensor(values, dtype=torch.int64),
            lengths=torch.tensor(lengths, dtype=torch.int32),
            weights=(
                torch.tensor(weights, dtype=torch.float32) if case.is_weighted else None
            ),
        )
        batches.append(_Batch(features=kjt, target=torch.tensor([0.5 + 0.1 * step])))
    return batches


def _export_state(model: nn.Module):
    exported = []
    for mod in get_dynamic_emb_module(model):
        mod.flush()
        torch.cuda.synchronize()
        group_state = {}
        for table_id, name in enumerate(mod.table_names):
            ks, vs, os_, ss = [], [], [], []
            for k, v, o, s in mod._storage.export_keys_values(
                torch.device("cpu"), 65536, table_id
            ):
                ks.append(k)
                vs.append(v)
                if o is not None:
                    os_.append(o)
                if s is not None:
                    ss.append(s)
            keys = torch.cat(ks)
            order = torch.argsort(keys)
            group_state[name] = (
                keys[order],
                torch.cat(vs)[order],
                torch.cat(os_)[order] if os_ else None,
                torch.cat(ss)[order] if ss else None,
            )
        exported.append(group_state)
    return exported


def _run_pipeline(
    model: DistributedModelParallel,
    optimizer: KeyedOptimizerWrapper,
    batches: List[_Batch],
    device: torch.device,
    *,
    use_prefetch: bool,
) -> Tuple[List[torch.Tensor], List[Tuple[Any, Any, Any]], int]:
    records: List[Tuple[Any, Any, Any]] = []
    evicted_total = 0
    orig_prefetch, orig_insert = [], []

    for mod in get_dynamic_emb_module(model):
        orig_p = mod.prefetch

        def _make_prefetch_spy(fn):
            def _spy(*args, **kwargs):
                records.append(
                    (
                        kwargs.get(
                            "forward_stream", args[2] if len(args) > 2 else None
                        ),
                        kwargs.get("frequency_counters"),
                        kwargs.get("scores"),
                    )
                )
                return fn(*args, **kwargs)

            return _spy

        orig_prefetch.append((mod, orig_p))
        mod.prefetch = _make_prefetch_spy(orig_p)

        if mod.cache is not None:
            orig_i = mod.cache.insert_and_evict

            def _make_evict_spy(fn):
                def _spy(*args, **kwargs):
                    nonlocal evicted_total
                    res = fn(*args, **kwargs)
                    evicted_total += int(res[1])
                    return res

                return _spy

            orig_insert.append((mod.cache, orig_i))
            mod.cache.insert_and_evict = _make_evict_spy(orig_i)

    try:
        pipe_cls = (
            PrefetchTrainPipelineSparseDist if use_prefetch else TrainPipelineSparseDist
        )
        pipeline = pipe_cls(model, optimizer, device, execute_all_batches=True)
        iterator = iter(batches)
        outputs: List[torch.Tensor] = []
        while True:
            try:
                outputs.append(pipeline.progress(iterator).detach().cpu())
            except StopIteration:
                break
        torch.cuda.synchronize()
    finally:
        for mod, orig_p in orig_prefetch:
            mod.prefetch = orig_p
        for cache, orig_i in orig_insert:
            cache.insert_and_evict = orig_i

    return outputs, records, evicted_total


def _run_and_assert_parity(
    case: _Case,
    *,
    num_batches: int = 6,
    cold_keys_per_bag: int = 1,
    require_eviction: bool = False,
) -> None:
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    local_size = int(os.environ.get("LOCAL_WORLD_SIZE", world_size))
    device = torch.device(f"cuda:{int(os.environ.get('LOCAL_RANK', 0))}")

    ref_model, ref_opt = _build_model(case, device, world_size, local_size)
    pf_model, pf_opt = _build_model(case, device, world_size, local_size)
    batch_kwargs = dict(
        num_batches=num_batches, rank=rank, cold_keys_per_bag=cold_keys_per_bag
    )
    ref_outs, _, ref_evicted = _run_pipeline(
        ref_model,
        ref_opt,
        _make_batches(case, **batch_kwargs),
        device,
        use_prefetch=False,
    )
    pf_outs, pf_records, pf_evicted = _run_pipeline(
        pf_model, pf_opt, _make_batches(case, **batch_kwargs), device, use_prefetch=True
    )

    if require_eviction:
        assert ref_evicted > 0, f"{case.name}: expected reference cache evictions"
        assert pf_evicted > 0, f"{case.name}: expected prefetch cache evictions"

    demb_modules = get_dynamic_emb_module(pf_model)
    expect_freq = case.use_index_dedup and (
        case.kind == "ec" or case.score_strategy == DynamicEmbScoreStrategy.LFU
    )
    assert len(pf_records) == num_batches * len(demb_modules)
    for fwd_stream, freq_counters, scores in pf_records:
        assert (
            fwd_stream is not None
        ), f"{case.name}: prefetch fell back to forward instead of prefetch stream"
        assert (freq_counters is not None) == expect_freq
        assert scores is None

    assert len(pf_outs) == len(ref_outs) == num_batches
    for step, (got, exp) in enumerate(zip(pf_outs, ref_outs)):
        assert torch.isfinite(got).all(), f"{case.name} step {step} non-finite"
        torch.testing.assert_close(
            got, exp, rtol=1e-5, atol=1e-5, msg=f"{case.name} step {step}"
        )

    for mod in demb_modules:
        assert not mod._prefetch_states
        assert mod.cache is not None
        assert torch.count_nonzero(mod.cache._state.key_index_map._ref_counter) == 0

    for got_group, exp_group in zip(_export_state(pf_model), _export_state(ref_model)):
        assert got_group.keys() == exp_group.keys()
        for name in exp_group:
            got_k, got_v, got_o, got_s = got_group[name]
            exp_k, exp_v, exp_o, exp_s = exp_group[name]
            assert torch.equal(got_k, exp_k), f"{case.name} {name} keys differ"
            torch.testing.assert_close(
                got_v, exp_v, rtol=1e-5, atol=1e-5, msg=f"{case.name} {name} values"
            )
            if exp_o is not None:
                torch.testing.assert_close(
                    got_o, exp_o, rtol=1e-5, atol=1e-5, msg=f"{case.name} {name} opt"
                )
            if exp_s is not None:
                assert torch.equal(got_s, exp_s), f"{case.name} {name} scores differ"


_PARITY_CASES = [
    _Case("ec_step_cache", "ec"),
    _Case(
        "ec_dedup_lfu",
        "ec",
        score_strategy=DynamicEmbScoreStrategy.LFU,
        use_index_dedup=True,
    ),
    _Case("ebc_owner_ftrl_cache", "ebc", optimizer=DynamicEmbOptimType.FTRL),
    _Case(
        "ebc_weighted_lfu",
        "ebc",
        score_strategy=DynamicEmbScoreStrategy.LFU,
        is_weighted=True,
    ),
    _Case(
        "ebc_requester_lfu",
        "ebc",
        score_strategy=DynamicEmbScoreStrategy.LFU,
        use_index_dedup=True,
    ),
    _Case(
        "ebc_requester_weighted_lfu",
        "ebc",
        score_strategy=DynamicEmbScoreStrategy.LFU,
        is_weighted=True,
        use_index_dedup=True,
    ),
    _Case("ebc_table_row_wise", "ebc", sharding_type=ShardingType.TABLE_ROW_WISE),
    _Case(
        "ebc_mixed_static_fused", "ebc", optimizer=EmbOptimType.ADAM, mixed_static=True
    ),
]


@pytest.mark.parametrize("case", _PARITY_CASES, ids=lambda c: c.name)
def test_prefetch_pipeline_matches_sparse_dist(case):
    """Unified EC/EBC PrefetchTrainPipelineSparseDist parity against SparseDist."""
    _run_and_assert_parity(case)


@pytest.mark.parametrize("kind", ["ec", "ebc"])
def test_prefetch_pipeline_cache_eviction_with_shared_keys(kind):
    """Cache evictions under prefetch with shared keys across adjacent batches."""
    # 10 batches * 4 bags * 200 cold keys/bag = 8,000 distinct keys per feature
    # (> 1,024 cache + 3,072 overflow = 4,096 slots/table shard) while keeping
    # hot keys 1..12 shared across every adjacent batch.
    case = _Case(
        f"{kind}_eviction",
        kind,
        optimizer=DynamicEmbOptimType.FTRL,
        num_embeddings=65536,
    )
    _run_and_assert_parity(
        case, num_batches=10, cold_keys_per_bag=200, require_eviction=True
    )
