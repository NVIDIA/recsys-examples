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

"""Prefetch dispatch for DynamicEmb ``EmbeddingBagCollection`` lookups.

TorchRec's ``_GroupedPooledEmbeddingsLookup.prefetch`` filters groups to its
own caching/virtual-table kernels and skips ``CUSTOMIZED_KERNEL``. Under
``PrefetchTrainPipelineSparseDist`` a DynamicEmb EBC group therefore received
zero prefetch calls and fell back to synchronous lookup inside ``forward``.

This suite checks both unit dispatch (mixed DynamicEmb + static ``FUSED`` +
``FUSED_UVM_CACHING`` groups, weighted bags, per-key scores, empty/static-only
lookups) and real GPU training under ``PrefetchTrainPipelineSparseDist``
against ``TrainPipelineSparseDist`` across owner-pooled (ROW_WISE and
TABLE_ROW_WISE), weighted LFU, per-key-score, requester-deduplicated LFU, and
mixed static-plus-DynamicEmb collections.
"""

import logging
import os
import tempfile
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Dict, List, Optional, Tuple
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
from dynamicemb.shard import DynamicEmbeddingBagCollectionSharder
from dynamicemb.shard.rw_sharding import GroupedPooledEmbeddingsLookup
from fbgemm_gpu.split_table_batched_embeddings_ops_training import (
    SplitTableBatchedEmbeddingBagsCodegen,
)
from torch import nn
from torchrec.distributed.embedding_types import (
    EmbeddingComputeKernel,
    GroupedEmbeddingConfig,
)
from torchrec.distributed.model_parallel import DistributedModelParallel
from torchrec.distributed.planner import Topology
from torchrec.distributed.train_pipeline import (
    PrefetchTrainPipelineSparseDist,
    TrainPipelineSparseDist,
)
from torchrec.distributed.types import ShardingType
from torchrec.modules.embedding_configs import EmbeddingBagConfig, PoolingType
from torchrec.modules.embedding_modules import EmbeddingBagCollection
from torchrec.optim.keyed import KeyedOptimizerWrapper
from torchrec.optim.optimizers import in_backward_optimizer_filter
from torchrec.sparse.jagged_tensor import KeyedJaggedTensor
from torchrec.streamable import Pipelineable

DIM = 16
NUM_EMBEDDINGS = 4096
CACHE_ROWS = 1024


@pytest.fixture(scope="module", autouse=True)
def _dist_init():
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    initialized_here = False
    store_path = None
    if not dist.is_initialized():
        if os.environ.get("WORLD_SIZE") is not None:
            local_rank = int(os.environ.get("LOCAL_RANK", 0))
            torch.cuda.set_device(local_rank)
            dist.init_process_group(backend="nccl")
        else:
            torch.cuda.set_device(0)
            fd, store_path = tempfile.mkstemp(prefix="demb_ebc_prefetch_")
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


def _fake_grouped_config(kernel: EmbeddingComputeKernel) -> GroupedEmbeddingConfig:
    return SimpleNamespace(embedding_tables=[SimpleNamespace(compute_kernel=kernel)])


def test_grouped_pooled_lookup_prefetch_dispatch(caplog):
    """Mixed DynamicEmb, FUSED, and FUSED_UVM_CACHING groups dispatch cleanly."""
    lookup = object.__new__(GroupedPooledEmbeddingsLookup)

    demb_calls = []

    class _FakeDynamicEmb(BatchedDynamicEmbeddingTablesV2):
        def __init__(self):
            self.index_type = torch.int64
            self.per_key_score = True

        def prefetch(self, indices, offsets, **kwargs):
            demb_calls.append((indices, offsets, kwargs))

    uvm_calls = []

    class _FakeUVM(SplitTableBatchedEmbeddingBagsCodegen):
        def __init__(self):
            self.prefetch_pipeline = True

        def prefetch(self, **kwargs):
            uvm_calls.append(kwargs)

    fused_emb = MagicMock(spec=SplitTableBatchedEmbeddingBagsCodegen)
    fused_emb.prefetch_pipeline = False

    lookup._emb_modules = [
        SimpleNamespace(
            config=_fake_grouped_config(EmbeddingComputeKernel.CUSTOMIZED_KERNEL),
            emb_module=_FakeDynamicEmb(),
        ),
        SimpleNamespace(
            config=_fake_grouped_config(EmbeddingComputeKernel.FUSED),
            emb_module=fused_emb,
        ),
        SimpleNamespace(
            config=_fake_grouped_config(EmbeddingComputeKernel.FUSED_UVM_CACHING),
            emb_module=_FakeUVM(),
        ),
    ]
    lookup._feature_splits = [1, 1, 1]

    kjt = KeyedJaggedTensor.from_lengths_sync(
        keys=["f_demb", "f_fused", "f_uvm"],
        values=torch.tensor([10, 20, 30, 40, 50], dtype=torch.int32),
        lengths=torch.tensor([2, 1, 2], dtype=torch.int32),
        weights=torch.tensor([0.5, 1.5, 1.0, 2.0, 3.0], dtype=torch.float32),
    )
    scores = torch.tensor([101, 102, 103, 104, 105], dtype=torch.int64)
    scored = ScoredKeyedJaggedTensor.from_kjt(kjt, scores)
    stream = torch.cuda.Stream()

    with caplog.at_level(logging.ERROR):
        lookup.prefetch(scored, forward_stream=stream)

    assert len(demb_calls) == 1
    indices, offsets, kwargs = demb_calls[0]
    assert indices.dtype == torch.int64
    assert indices.tolist() == [10, 20]
    assert offsets.dtype == torch.int64
    assert offsets.tolist() == [0, 2]
    assert kwargs["forward_stream"] is stream
    assert "frequency_counters" not in kwargs
    assert kwargs["scores"].tolist() == [101, 102]

    fused_emb.prefetch.assert_not_called()
    assert [r for r in caplog.records if r.levelno >= logging.ERROR] == []

    assert len(uvm_calls) == 1
    assert uvm_calls[0]["indices"].tolist() == [40, 50]
    assert uvm_calls[0]["forward_stream"] is stream


def test_grouped_pooled_lookup_prefetch_empty_and_fused_only():
    """Empty or FUSED-only pooled lookups return without splitting the KJT."""
    empty = object.__new__(GroupedPooledEmbeddingsLookup)
    empty._emb_modules = []
    empty._feature_splits = []
    kjt = MagicMock(spec=KeyedJaggedTensor)
    empty.prefetch(kjt)
    kjt.split.assert_not_called()

    fused_only = object.__new__(GroupedPooledEmbeddingsLookup)
    fused_emb = MagicMock(spec=SplitTableBatchedEmbeddingBagsCodegen)
    fused_emb.prefetch_pipeline = False
    fused_only._emb_modules = [
        SimpleNamespace(
            config=_fake_grouped_config(EmbeddingComputeKernel.FUSED),
            emb_module=fused_emb,
        )
    ]
    fused_only._feature_splits = [1]
    fused_only.prefetch(kjt)
    kjt.split.assert_not_called()
    fused_emb.prefetch.assert_not_called()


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


class _EBCModel(nn.Module):
    def __init__(self, ebc: EmbeddingBagCollection, total_dim: int) -> None:
        super().__init__()
        self.ebc = ebc
        self.proj = nn.Linear(total_dim, 1, bias=False)
        with torch.no_grad():
            self.proj.weight.fill_(1e-3)

    def forward(self, batch: _Batch) -> Tuple[torch.Tensor, torch.Tensor]:
        pooled = self.ebc(batch.features)
        pred = self.proj(pooled.values()).squeeze(-1)
        loss = torch.nn.functional.smooth_l1_loss(pred, batch.target)
        return loss, pred


def _build_sharded_model(
    *,
    device: torch.device,
    world_size: int,
    local_size: int,
    optimizer,
    score_strategy: DynamicEmbScoreStrategy,
    sharding_type: ShardingType,
    is_weighted: bool = False,
    use_index_dedup: bool = False,
    mixed_static: bool = False,
) -> Tuple[DistributedModelParallel, KeyedOptimizerWrapper]:
    tables = [
        EmbeddingBagConfig(
            name="t0",
            embedding_dim=DIM,
            num_embeddings=NUM_EMBEDDINGS,
            feature_names=["f0", "f1"],
            pooling=PoolingType.SUM,
        ),
        EmbeddingBagConfig(
            name="t1",
            embedding_dim=DIM,
            num_embeddings=NUM_EMBEDDINGS,
            feature_names=["f2"],
            pooling=PoolingType.MEAN if not mixed_static else PoolingType.SUM,
        ),
    ]
    if mixed_static:
        tables.append(
            EmbeddingBagConfig(
                name="t_static",
                embedding_dim=DIM,
                num_embeddings=NUM_EMBEDDINGS,
                feature_names=["f_static"],
                pooling=PoolingType.SUM,
            )
        )

    ebc = EmbeddingBagCollection(
        tables=tables, is_weighted=is_weighted, device=torch.device("meta")
    )
    model = _EBCModel(ebc, total_dim=DIM * sum(len(t.feature_names) for t in tables))
    model.proj.to(device)

    constraints: Dict[str, DynamicEmbParameterConstraints] = {}
    for table in tables:
        if table.name == "t_static":
            constraints[table.name] = DynamicEmbParameterConstraints(
                sharding_types=[sharding_type.value],
                compute_kernels=[EmbeddingComputeKernel.FUSED.value],
                use_dynamicemb=False,
            )
            continue
        row_bytes = get_table_value_bytes(table, optimizer, 1) // table.num_embeddings
        constraints[table.name] = DynamicEmbParameterConstraints(
            sharding_types=[sharding_type.value],
            enforce_hbm=False,
            use_dynamicemb=True,
            dynamicemb_options=DynamicEmbTableOptions(
                caching=True,
                global_hbm_for_values=CACHE_ROWS * row_bytes * world_size,
                bucket_capacity=128,
                dist_type="roundrobin",
                score_strategy=score_strategy,
                initializer_args=DynamicEmbInitializerArgs(
                    mode=DynamicEmbInitializerMode.DEBUG
                ),
            ),
        )

    fused_params = {
        "optimizer": optimizer,
        "learning_rate": 1e-3,
        "stochastic_rounding": False,
    }
    if optimizer == DynamicEmbOptimType.FTRL:
        fused_params.update({"beta": 1.0, "lambda1": 0.01, "lambda2": 0.01})

    sharder = DynamicEmbeddingBagCollectionSharder(
        use_index_dedup=use_index_dedup,
        fused_params=fused_params,
    )
    planner = DynamicEmbeddingShardingPlanner(
        topology=Topology(
            world_size=world_size, local_world_size=local_size, compute_device="cuda"
        ),
        constraints=constraints,
    )
    plan = planner.collective_plan(model, [sharder], dist.group.WORLD)
    dmp = DistributedModelParallel(
        module=model,
        device=device,
        sharders=[sharder],
        plan=plan,
    )
    if mixed_static:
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
    *,
    num_batches: int,
    rank: int,
    is_weighted: bool,
    per_key_score: bool,
    mixed_static: bool,
) -> List[_Batch]:
    keys_order = ["f0", "f1", "f2"] + (["f_static"] if mixed_static else [])
    batch_size = 4
    batches: List[_Batch] = []
    for step in range(num_batches):
        values: List[int] = []
        lengths: List[int] = []
        weights: List[float] = []
        scores: List[int] = []
        for f_idx, _ in enumerate(keys_order):
            for b in range(batch_size):
                # Hot keys (1..12) repeat across adjacent batches and within bags;
                # sliding keys force cache movement alongside shared-key updates.
                bag = [
                    1 + ((b + step + f_idx) % 12),
                    1 + ((b + step + f_idx) % 12),
                    100 + step * 32 + rank * 16 + f_idx * 4 + b,
                ]
                values.extend(bag)
                lengths.append(len(bag))
                if is_weighted:
                    weights.extend([0.5, 0.25, 1.0])
                if per_key_score:
                    base = (step + 1) * 1000 + f_idx * 100 + b * 10
                    scores.extend([base + 1, base + 2, base + 3])
        kjt = KeyedJaggedTensor.from_lengths_sync(
            keys=keys_order,
            values=torch.tensor(values, dtype=torch.int64),
            lengths=torch.tensor(lengths, dtype=torch.int32),
            weights=(
                torch.tensor(weights, dtype=torch.float32) if is_weighted else None
            ),
        )
        if per_key_score:
            kjt = ScoredKeyedJaggedTensor.from_kjt(
                kjt, torch.tensor(scores, dtype=torch.int64)
            )
        target = torch.full((batch_size,), 0.5 + 0.1 * step, dtype=torch.float32)
        batches.append(_Batch(features=kjt, target=target))
    return batches


def _export_dynamicemb_state(
    model: nn.Module,
) -> List[
    Dict[
        str,
        Tuple[
            torch.Tensor,
            torch.Tensor,
            Optional[torch.Tensor],
            Optional[torch.Tensor],
        ],
    ]
]:
    exported = []
    for mod in get_dynamic_emb_module(model):
        mod.flush()
        torch.cuda.synchronize()
        group_state: Dict[
            str,
            Tuple[
                torch.Tensor,
                torch.Tensor,
                Optional[torch.Tensor],
                Optional[torch.Tensor],
            ],
        ] = {}
        for table_id, name in enumerate(mod.table_names):
            keys_list, emb_list, opt_list, score_list = [], [], [], []
            for keys, embs, opt_states, scores in mod._storage.export_keys_values(
                torch.device("cpu"), 65536, table_id
            ):
                keys_list.append(keys)
                emb_list.append(embs)
                if opt_states is not None:
                    opt_list.append(opt_states)
                if scores is not None:
                    score_list.append(scores)
            assert keys_list, f"expected persisted keys for table {name}"
            keys = torch.cat(keys_list)
            embs = torch.cat(emb_list)
            opt_states = torch.cat(opt_list) if opt_list else None
            scores = torch.cat(score_list) if score_list else None
            order = torch.argsort(keys)
            group_state[name] = (
                keys[order],
                embs[order],
                opt_states[order] if opt_states is not None else None,
                scores[order] if scores is not None else None,
            )
        exported.append(group_state)
    return exported


def _run_pipeline(
    model: DistributedModelParallel,
    optimizer: KeyedOptimizerWrapper,
    batches: List[_Batch],
    device: torch.device,
    use_prefetch: bool,
) -> Tuple[List[torch.Tensor], List[dict]]:
    records: List[dict] = []
    originals = []
    for mod in get_dynamic_emb_module(model):
        orig = mod.prefetch

        def _make_spy(orig_fn):
            def _spy(*args, **kwargs):
                records.append(
                    {
                        "forward_stream": kwargs.get(
                            "forward_stream", args[2] if len(args) > 2 else None
                        ),
                        "frequency_counters": kwargs.get("frequency_counters"),
                        "scores": kwargs.get("scores"),
                    }
                )
                return orig_fn(*args, **kwargs)

            return _spy

        originals.append((mod, orig))
        mod.prefetch = _make_spy(orig)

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
        for mod, orig in originals:
            mod.prefetch = orig

    return outputs, records


@pytest.mark.parametrize(
    "case_name,optimizer,score_strategy,sharding_type,is_weighted,use_index_dedup,mixed_static",
    [
        (
            "owner_pooled_ftrl_cache",
            DynamicEmbOptimType.FTRL,
            DynamicEmbScoreStrategy.STEP,
            ShardingType.ROW_WISE,
            False,
            False,
            False,
        ),
        (
            "weighted_lfu",
            EmbOptimType.SGD,
            DynamicEmbScoreStrategy.LFU,
            ShardingType.ROW_WISE,
            True,
            False,
            False,
        ),
        (
            "requester_pooled_lfu",
            EmbOptimType.SGD,
            DynamicEmbScoreStrategy.LFU,
            ShardingType.ROW_WISE,
            False,
            True,
            False,
        ),
        (
            "requester_pooled_weighted_lfu",
            EmbOptimType.SGD,
            DynamicEmbScoreStrategy.LFU,
            ShardingType.ROW_WISE,
            True,
            True,
            False,
        ),
        (
            "table_row_wise",
            EmbOptimType.SGD,
            DynamicEmbScoreStrategy.STEP,
            ShardingType.TABLE_ROW_WISE,
            False,
            False,
            False,
        ),
        (
            "mixed_static_fused",
            EmbOptimType.ADAM,
            DynamicEmbScoreStrategy.STEP,
            ShardingType.ROW_WISE,
            False,
            False,
            True,
        ),
    ],
)
def test_ebc_prefetch_pipeline_matches_sparse_dist(
    case_name,
    optimizer,
    score_strategy,
    sharding_type,
    is_weighted,
    use_index_dedup,
    mixed_static,
):
    """PrefetchTrainPipelineSparseDist dispatches EBC prefetch and matches SparseDist."""
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    local_size = int(os.environ.get("LOCAL_WORLD_SIZE", world_size))
    device = torch.device(f"cuda:{int(os.environ.get('LOCAL_RANK', 0))}")
    per_key_score = score_strategy == DynamicEmbScoreStrategy.PRECISE_CUSTOMIZED
    num_batches = 6

    batches_ref = _make_batches(
        num_batches=num_batches,
        rank=rank,
        is_weighted=is_weighted,
        per_key_score=per_key_score,
        mixed_static=mixed_static,
    )
    batches_pf = _make_batches(
        num_batches=num_batches,
        rank=rank,
        is_weighted=is_weighted,
        per_key_score=per_key_score,
        mixed_static=mixed_static,
    )

    ref_model, ref_opt = _build_sharded_model(
        device=device,
        world_size=world_size,
        local_size=local_size,
        optimizer=optimizer,
        score_strategy=score_strategy,
        sharding_type=sharding_type,
        is_weighted=is_weighted,
        use_index_dedup=use_index_dedup,
        mixed_static=mixed_static,
    )
    pf_model, pf_opt = _build_sharded_model(
        device=device,
        world_size=world_size,
        local_size=local_size,
        optimizer=optimizer,
        score_strategy=score_strategy,
        sharding_type=sharding_type,
        is_weighted=is_weighted,
        use_index_dedup=use_index_dedup,
        mixed_static=mixed_static,
    )

    ref_outs, _ = _run_pipeline(
        ref_model, ref_opt, batches_ref, device, use_prefetch=False
    )
    pf_outs, pf_records = _run_pipeline(
        pf_model, pf_opt, batches_pf, device, use_prefetch=True
    )

    demb_modules = get_dynamic_emb_module(pf_model)
    assert len(pf_records) == num_batches * len(demb_modules)
    for rec in pf_records:
        assert (
            rec["forward_stream"] is not None
        ), f"{case_name}: prefetch fell back to forward instead of prefetch stream"
        if use_index_dedup and score_strategy == DynamicEmbScoreStrategy.LFU:
            assert rec["frequency_counters"] is not None
        else:
            assert rec["frequency_counters"] is None
        if per_key_score:
            assert rec["scores"] is not None
        else:
            assert rec["scores"] is None

    assert len(pf_outs) == len(ref_outs) == num_batches
    for step, (got, exp) in enumerate(zip(pf_outs, ref_outs)):
        assert torch.isfinite(got).all(), f"{case_name} step {step} non-finite"
        torch.testing.assert_close(
            got, exp, rtol=1e-5, atol=1e-5, msg=f"{case_name} step {step}"
        )

    for mod in demb_modules:
        assert not mod._prefetch_states
        assert mod.cache is not None
        counter = mod.cache._state.key_index_map._ref_counter
        assert torch.count_nonzero(counter).item() == 0

    ref_state = _export_dynamicemb_state(ref_model)
    pf_state = _export_dynamicemb_state(pf_model)
    assert len(pf_state) == len(ref_state)
    for got_group, exp_group in zip(pf_state, ref_state):
        assert got_group.keys() == exp_group.keys()
        for name in exp_group:
            got_k, got_v, got_o, got_s = got_group[name]
            exp_k, exp_v, exp_o, exp_s = exp_group[name]
            assert torch.equal(got_k, exp_k), f"{case_name} {name} keys differ"
            torch.testing.assert_close(
                got_v, exp_v, rtol=1e-5, atol=1e-5, msg=f"{case_name} {name} values"
            )
            if exp_o is not None:
                assert got_o is not None
                torch.testing.assert_close(
                    got_o,
                    exp_o,
                    rtol=1e-5,
                    atol=1e-5,
                    msg=f"{case_name} {name} optimizer states",
                )
            if exp_s is not None:
                assert got_s is not None
                assert torch.equal(got_s, exp_s), f"{case_name} {name} scores differ"


def test_ebc_per_key_score_direct_prefetch_on_stream():
    """Sharded EBC prefetch forwards per-key scores on a dedicated stream."""
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    local_size = int(os.environ.get("LOCAL_WORLD_SIZE", world_size))
    device = torch.device(f"cuda:{int(os.environ.get('LOCAL_RANK', 0))}")
    num_batches = 4

    batches_ref = _make_batches(
        num_batches=num_batches,
        rank=rank,
        is_weighted=False,
        per_key_score=True,
        mixed_static=False,
    )
    batches_pf = _make_batches(
        num_batches=num_batches,
        rank=rank,
        is_weighted=False,
        per_key_score=True,
        mixed_static=False,
    )

    ref_model, ref_opt = _build_sharded_model(
        device=device,
        world_size=world_size,
        local_size=local_size,
        optimizer=EmbOptimType.SGD,
        score_strategy=DynamicEmbScoreStrategy.PRECISE_CUSTOMIZED,
        sharding_type=ShardingType.ROW_WISE,
    )
    pf_model, pf_opt = _build_sharded_model(
        device=device,
        world_size=world_size,
        local_size=local_size,
        optimizer=EmbOptimType.SGD,
        score_strategy=DynamicEmbScoreStrategy.PRECISE_CUSTOMIZED,
        sharding_type=ShardingType.ROW_WISE,
    )

    # Plain forward reference (no explicit prefetch). Keep the dense projection
    # fixed so manual EBC stage calls below match without DDP all-reduce.
    ref_outs = []
    for batch in batches_ref:
        ref_opt.zero_grad()
        loss, pred = ref_model(batch.to(device))
        loss.backward()
        ref_outs.append(pred.detach().cpu())

    # Drive input_dist -> prefetch (on prefetch_stream) -> compute_and_output_dist.
    records = []
    demb_modules = get_dynamic_emb_module(pf_model)
    originals = []
    for mod in demb_modules:
        orig = mod.prefetch

        def _make_spy(orig_fn):
            def _spy(*args, **kwargs):
                records.append(
                    {
                        "forward_stream": kwargs.get(
                            "forward_stream", args[2] if len(args) > 2 else None
                        ),
                        "frequency_counters": kwargs.get("frequency_counters"),
                        "scores": kwargs.get("scores"),
                    }
                )
                return orig_fn(*args, **kwargs)

            return _spy

        originals.append((mod, orig))
        mod.prefetch = _make_spy(orig)

    sharded_ebc = pf_model.module.ebc
    default_stream = torch.cuda.current_stream(device)
    prefetch_stream = torch.cuda.Stream(device=device)
    pf_outs = []
    try:
        for batch in batches_pf:
            pf_opt.zero_grad()
            gpu_batch = batch.to(device)
            ctx = sharded_ebc.create_context()
            dist_input = sharded_ebc.input_dist(ctx, gpu_batch.features).wait().wait()
            with torch.cuda.stream(prefetch_stream):
                prefetch_stream.wait_stream(default_stream)
                sharded_ebc.prefetch(
                    dist_input=dist_input,
                    forward_stream=default_stream,
                    ctx=ctx,
                )
            default_stream.wait_stream(prefetch_stream)
            pooled = sharded_ebc.compute_and_output_dist(ctx, dist_input).wait()
            pred = pf_model.module.proj(pooled.values()).squeeze(-1)
            loss = torch.nn.functional.smooth_l1_loss(pred, gpu_batch.target)
            loss.backward()
            pf_outs.append(pred.detach().cpu())
        torch.cuda.synchronize()
    finally:
        for mod, orig in originals:
            mod.prefetch = orig

    assert len(records) == num_batches * len(demb_modules)
    for rec in records:
        assert rec["forward_stream"] is default_stream
        assert rec["frequency_counters"] is None
        assert rec["scores"] is not None

    for step, (got, exp) in enumerate(zip(pf_outs, ref_outs)):
        assert torch.isfinite(got).all()
        torch.testing.assert_close(got, exp, rtol=1e-5, atol=1e-5, msg=f"step {step}")

    ref_state = _export_dynamicemb_state(ref_model)
    pf_state = _export_dynamicemb_state(pf_model)
    for got_group, exp_group in zip(pf_state, ref_state):
        for name in exp_group:
            got_k, got_v, got_o, got_s = got_group[name]
            exp_k, exp_v, exp_o, exp_s = exp_group[name]
            assert torch.equal(got_k, exp_k)
            torch.testing.assert_close(got_v, exp_v, rtol=1e-5, atol=1e-5)
            if exp_o is not None:
                assert got_o is not None
                torch.testing.assert_close(got_o, exp_o, rtol=1e-5, atol=1e-5)
            assert torch.equal(got_s, exp_s)
