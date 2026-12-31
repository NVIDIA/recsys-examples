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

import copy
import os
import random
from collections import Counter
from dataclasses import dataclass
from typing import Any, List

import hier_switch
import pytest
import torch
import torch.distributed as dist
import torchrec
from dynamicemb import (
    DynamicEmbInitializerArgs,
    DynamicEmbInitializerMode,
    DynamicEmbScoreStrategy,
    DynamicEmbTableOptions,
    EmbOptimType,
    get_table_value_bytes,
)
from dynamicemb.batched_dynamicemb_tables import BatchedDynamicEmbeddingTablesV2
from dynamicemb.construct_twin_module import ConstructTwinModule, create_embedding_model
from dynamicemb.dump_load import get_dynamic_emb_module
from dynamicemb.optimizer import DynamicEmbOptimType
from dynamicemb.planner import (
    DynamicEmbeddingShardingPlanner,
    DynamicEmbParameterConstraints,
)
from dynamicemb.shard.embedding import DynamicEmbeddingCollectionContext
from torchrec.distributed.embedding_types import EmbeddingComputeKernel
from torchrec.distributed.planner import Topology
from torchrec.distributed.train_pipeline import (
    PrefetchTrainPipelineSparseDist,
    TrainPipelineSparseDist,
)
from torchrec.distributed.types import ShardingType
from torchrec.modules.embedding_configs import PoolingType


def init_fn(x: torch.Tensor):
    with torch.no_grad():
        x.uniform_(0, 1)


def generate_sparse_feature(
    feature_names,
    num_embeddings_list,
    multi_hot_sizes,
    local_batch_size,
    weighted=False,
):
    feature_batch = len(feature_names) * local_batch_size

    indices = []
    lengths = []

    for i in range(feature_batch):
        f = i // local_batch_size
        cur_bag_size = random.randint(0, multi_hot_sizes[f])
        cur_bag = set({})
        while len(cur_bag) < cur_bag_size:
            cur_bag.add(random.randint(0, num_embeddings_list[f] - 1))

        indices.extend(list(cur_bag))
        lengths.append(cur_bag_size)

    weights = None
    if weighted:
        weights = torch.rand(len(indices), dtype=torch.float32).cuda() * 1.5 + 0.5

    return torchrec.KeyedJaggedTensor(
        keys=feature_names,
        values=torch.tensor(indices, dtype=torch.int64).cuda(),
        lengths=torch.tensor(lengths, dtype=torch.int64).cuda(),
        weights=weights,
    )


def with_key_dtype(features: torchrec.KeyedJaggedTensor, key_dtype: torch.dtype):
    """The same features, with their keys in ``key_dtype``."""
    return torchrec.KeyedJaggedTensor(
        keys=features.keys(),
        values=features.values().to(key_dtype),
        lengths=features.lengths(),
        weights=features.weights_or_none(),
    )


def embedding_lookup_backward(ret, is_pooled):
    """
    Perform backward pass on embeddings for both pooled and non-pooled cases
    """
    if is_pooled:
        # For pooled embeddings (EmbeddingBagCollection output)
        # The output is a KeyedTensor - directly sum values
        reduced_tensor = ret.values().sum()
        reduced_tensor.backward()
    else:
        # For non-pooled embeddings (EmbeddingCollection output)
        # The output is a dict of KeyedJaggedTensors
        jagged_tensors = []
        for k, v in ret.items():
            jagged_tensors.append(v.values())

        if jagged_tensors:  # Check if list is not empty
            concatenated_tensor = torch.cat(jagged_tensors, dim=0)
            reduced_tensor = concatenated_tensor.sum()
            reduced_tensor.backward()


optimizer_dict = {
    "sgd": {
        "optimizer": "sgd",
        "learning_rate": 0.01,
    },
    "exact_adagrad": {
        "optimizer": "exact_adagrad",
        "learning_rate": 0.01,
        "eps": 1e-10,
    },
    "exact_row_wise_adagrad": {
        "optimizer": "exact_row_wise_adagrad",
        "learning_rate": 0.01,
        "eps": 1e-10,
    },
    "adam": {
        "optimizer": "adam",
        "learning_rate": 0.001,
        "beta1": 0.9,
        "beta2": 0.999,
        "eps": 1e-12,
        "weight_decay": 0,
    },
    "adamw": {
        "optimizer": "adam",
        "learning_rate": 0.001,
        "beta1": 0.9,
        "beta2": 0.999,
        "eps": 1e-12,
        "weight_decay": 0.1,
    },
}


def test_dynamic_embedding_collection_context_initializes_fresh_lists():
    field_names = (
        "sharding_contexts",
        "input_features",
        "reverse_indices",
        "seq_vbe_ctx",
        "frequency_counters",
    )

    first = DynamicEmbeddingCollectionContext()
    second = DynamicEmbeddingCollectionContext()

    for field_name in field_names:
        assert getattr(first, field_name) == []
        assert getattr(first, field_name) is not getattr(second, field_name)


@pytest.fixture
def tolerance():
    return {
        "rtol": 1e-7,  # Relative tolerance (5 significant digits)
        "atol": 1e-5,  # Absolute tolerance for values near zero
    }


@pytest.fixture
def seed():
    return 1234


@pytest.fixture(scope="session")
def backend_session():
    dist.init_process_group(backend="nccl")
    local_rank = int(os.environ["LOCAL_RANK"])
    int(os.environ["WORLD_SIZE"])
    torch.cuda.set_device(local_rank)
    yield
    # dist.barrier()
    dist.destroy_process_group()


@pytest.fixture(autouse=True)
def release_hier_ops():
    """At the end of each test, on every rank, passed or not: quiesces the ops
    of the models the test gave the hierarchical dist (hier_switch.py)."""
    yield
    hier_switch.release()


@pytest.mark.parametrize(
    "table_num, num_embeddings",
    [
        pytest.param(1, [128 * 1024]),
        pytest.param(4, [i * 128 * 1024 for i in [1, 2, 3, 4]]),
    ],
)
# The bag size belongs with the pooling mode: a sequence lookup has one
# embedding per key by definition, while SUM has to actually accumulate several
# of them -- with a bag of at most one key the reduction being tested never runs.
# The key dtype is that of the keys the DynamicEmb model reads. The TorchRec
# model always reads them as int64, so an int32 run is checked against the int64
# one.
@pytest.mark.parametrize(
    "is_pooled, pooling_mode, max_bag_size, key_dtype",
    [
        (True, PoolingType.SUM, 8, torch.int64),
        (False, None, 1, torch.int64),
        (False, None, 1, torch.int32),
    ],
    ids=["pooled-int64", "sequence-int64", "sequence-int32"],
)
@pytest.mark.parametrize("batch_size", [32, 2048])
@pytest.mark.parametrize("num_iteration", [10])
@pytest.mark.parametrize("dim", [128])
@pytest.mark.parametrize(
    "optimizer_name",
    ["sgd", "exact_row_wise_adagrad", "exact_adagrad"],
)
@pytest.mark.parametrize("use_index_dedup", [True, False])
@pytest.mark.parametrize("is_weighted", [False, True])
def test_twin_module(
    table_num: int,
    dim: int,
    num_embeddings: List[int],
    is_pooled: bool,
    pooling_mode,
    max_bag_size: int,
    batch_size,
    num_iteration,
    tolerance,
    seed,
    optimizer_name,
    backend_session,
    use_index_dedup,
    is_weighted,
    key_dtype,
):
    run_twin_module(
        table_num,
        dim,
        num_embeddings,
        is_pooled,
        pooling_mode,
        max_bag_size,
        batch_size,
        num_iteration,
        seed,
        optimizer_name,
        use_index_dedup,
        is_weighted,
        key_dtype,
        dist_type="roundrobin",
    )


# The twin seeds its reference with the rows each rank's table holds, so it has
# to decide a key's owner as the table does: a wrong hash_bucket rule (or the
# wrong global_capacity / bucket_capacity behind it) leaves rows in the reference
# that the table does not have, and the outputs differ. Two table sizes that do
# not divide evenly over the ranks, pooled and sequence, are enough to show it.
@pytest.mark.parametrize(
    "table_num, num_embeddings",
    [
        pytest.param(1, [128 * 1024 + 77]),
        pytest.param(2, [100 * 1024 + 5, 3 * 128 * 1024 + 1]),
    ],
)
@pytest.mark.parametrize(
    "is_pooled, pooling_mode, max_bag_size",
    [(True, PoolingType.SUM, 8), (False, None, 1)],
    ids=["pooled", "sequence"],
)
@pytest.mark.parametrize("batch_size", [2048])
@pytest.mark.parametrize("num_iteration", [10])
@pytest.mark.parametrize("dim", [128])
@pytest.mark.parametrize("optimizer_name", ["sgd"])
def test_twin_module_hash_bucket(
    table_num: int,
    dim: int,
    num_embeddings: List[int],
    is_pooled: bool,
    pooling_mode,
    max_bag_size: int,
    batch_size,
    num_iteration,
    tolerance,
    seed,
    optimizer_name,
    backend_session,
):
    run_twin_module(
        table_num,
        dim,
        num_embeddings,
        is_pooled,
        pooling_mode,
        max_bag_size,
        batch_size,
        num_iteration,
        seed,
        optimizer_name,
        use_index_dedup=True,
        is_weighted=False,
        key_dtype=torch.int64,
        dist_type="hash_bucket",
    )


def run_twin_module(
    table_num: int,
    dim: int,
    num_embeddings: List[int],
    is_pooled: bool,
    pooling_mode,
    max_bag_size: int,
    batch_size,
    num_iteration,
    seed,
    optimizer_name,
    use_index_dedup,
    is_weighted,
    key_dtype,
    dist_type: str,
):
    if is_weighted:
        if not (is_pooled and pooling_mode == PoolingType.SUM):
            pytest.skip("weighted pooling only exists for pooled SUM collections")
        if optimizer_name != "exact_row_wise_adagrad":
            # The weights only scale what reaches the gradient reduction; which
            # optimizer consumes the result afterwards is orthogonal. Covering
            # every optimizer again would triple this axis for no extra signal.
            pytest.skip("weighted path is covered once, on exact_row_wise_adagrad")
    local_rank = int(os.environ["LOCAL_RANK"])
    world_size = int(os.environ["WORLD_SIZE"])

    device = torch.device(f"cuda:{local_rank}")
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)

    [f"t_{t}" for t in range(table_num)]
    feature_names = [f"f_{t}" for t in range(table_num)]

    optimizer_kwargs = copy.deepcopy(optimizer_dict[optimizer_name])

    dims = [dim] * table_num
    # randint(0, max_bag_size) per bag, so lengths still vary and empty bags
    # still occur; this only sets the upper end.
    multi_hot_sizes = [max_bag_size] * table_num

    # With dedup disabled a bag sharder always communicates owner-pooled rows.
    output_dist_options = (
        {}
        if is_pooled and not use_index_dedup
        else hier_switch.options(
            world_size=world_size,
            row_bytes=4 * dim,
            dist_types=[dist_type],
        )
    )
    construct = ConstructTwinModule(
        table_num,
        dims,
        num_embeddings,
        pooling_mode,
        is_pooled,
        multi_hot_sizes,
        optimizer_kwargs=optimizer_kwargs,
        use_index_dedup=use_index_dedup,
        is_weighted=is_weighted,
        rank=local_rank,
        world_size=world_size,
        dist_type=dist_type,
        dynamicemb_options_kwargs=output_dist_options,
        global_rank=dist.get_rank(),
    )
    construct.init_twin_embedding_model()
    dynamicemb_model = construct.dynamicemb_model
    torchrec_model = construct.torchrec_model
    hier_switch.track(dynamicemb_model, output_dist_options)

    for i in range(num_iteration):
        if i % 2 == 0:
            sparse_feature = generate_sparse_feature(
                feature_names,
                num_embeddings,
                multi_hot_sizes,
                batch_size,
                weighted=is_weighted,
            )
        ret = dynamicemb_model(with_key_dtype(sparse_feature, key_dtype))
        if i == 0:
            hier_switch.check_path(dynamicemb_model, output_dist_options)
        # The reference reads the same KJT next, and splits it by its totals.
        hier_switch.check_totals(sparse_feature, output_dist_options)
        ret_compare = torchrec_model(sparse_feature)

        embedding_lookup_backward(ret, is_pooled)
        embedding_lookup_backward(ret_compare, is_pooled)

        if is_pooled:
            # Check for equivalence with relative tolerance
            assert ret_compare.keys() == ret.keys()

            # Get the values
            torchrec_values = ret_compare.values()
            dynamicemb_values = ret.values()
            torch.testing.assert_close(torchrec_values, dynamicemb_values)
        else:
            for key, value in ret_compare.items():
                torchrec_values = value.values()
                dynamicemb_values = ret[key].values()
                torch.testing.assert_close(torchrec_values, dynamicemb_values)


@dataclass(frozen=True)
class _PrefetchCase:
    name: str
    kind: str
    optimizer: Any = EmbOptimType.SGD
    score_strategy: DynamicEmbScoreStrategy = DynamicEmbScoreStrategy.STEP
    sharding_type: ShardingType = ShardingType.ROW_WISE
    is_weighted: bool = False
    use_index_dedup: bool = False
    mixed_static: bool = False
    eviction: bool = False

    @property
    def num_embeddings(self):
        # Each rank contributes its own cold keys. Keep enough backing rows per
        # shard to evict from the 1,024-row cache without evicting stored keys.
        rows_per_rank = 65536 if self.eviction else 4096
        return rows_per_rank * dist.get_world_size()


def _ec_rows(out, feature_names: List[str]) -> torch.Tensor:
    return torch.cat([out[k].values() for k in feature_names], dim=0)


torch.fx.wrap("_ec_rows")


class _PipelineModel(torch.nn.Module):
    """Expose a sharded collection and the loss/output pair used by TorchRec pipelines."""

    def __init__(self, collection, sequence_features):
        super().__init__()
        self.collection = collection
        self.sequence_features = sequence_features

    def forward(self, features):
        output = self.collection(features)
        if self.sequence_features:
            rows = _ec_rows(output, self.sequence_features)
        else:
            rows = output.values()
        # Alternating +1/-1 gradients expose wrong row routing and sum exactly
        # across duplicate keys, regardless of the order of the CUDA reductions.
        return rows[::2].sum() - rows[1::2].sum(), rows


def _prefetch_model(case, device, dim, output_dist_options):
    world_size = dist.get_world_size()
    pooled = case.kind == "ebc"
    features = {"t0": ["f0", "f1"], "t1": ["f2"]}
    if case.mixed_static:
        features["t_static"] = ["f_static"]
    configs, constraints = [], {}
    for name, names in features.items():
        common = dict(
            name=name,
            embedding_dim=dim,
            num_embeddings=case.num_embeddings,
            feature_names=names,
        )
        if pooled:
            pooling = (
                PoolingType.MEAN
                if name == "t1" and not case.mixed_static
                else PoolingType.SUM
            )
            config = torchrec.EmbeddingBagConfig(**common, pooling=pooling)
        else:
            config = torchrec.EmbeddingConfig(**common)
        configs.append(config)
        if name == "t_static":
            constraints[name] = DynamicEmbParameterConstraints(
                sharding_types=[case.sharding_type.value],
                compute_kernels=[EmbeddingComputeKernel.FUSED.value],
                use_dynamicemb=False,
            )
        else:
            row_bytes = (
                get_table_value_bytes(config, case.optimizer, 1)
                // config.num_embeddings
            )
            constraints[name] = DynamicEmbParameterConstraints(
                sharding_types=[case.sharding_type.value],
                enforce_hbm=False,
                use_dynamicemb=True,
                dynamicemb_options=DynamicEmbTableOptions(
                    **output_dist_options,
                    caching=True,
                    global_hbm_for_values=1024 * row_bytes * world_size,
                    bucket_capacity=128,
                    dist_type="roundrobin",
                    score_strategy=case.score_strategy,
                    initializer_args=DynamicEmbInitializerArgs(
                        mode=DynamicEmbInitializerMode.DEBUG
                    ),
                ),
            )
    fused_params = dict(
        optimizer=case.optimizer, learning_rate=1e-3, stochastic_rounding=False
    )
    if case.optimizer == DynamicEmbOptimType.FTRL:
        fused_params.update(beta=1.0, lambda1=0.01, lambda2=0.01)
    model = create_embedding_model(
        configs,
        is_pooled=pooled,
        is_weighted=case.is_weighted,
        use_index_dedup=case.use_index_dedup,
        fused_params=fused_params,
        device=device,
        planner=DynamicEmbeddingShardingPlanner(
            topology=Topology(
                world_size=world_size,
                local_world_size=int(os.environ["LOCAL_WORLD_SIZE"]),
                compute_device=device.type,
            ),
            constraints=constraints,
        ),
    )
    hier_switch.track(model, output_dist_options)
    if case.mixed_static:
        with torch.no_grad():
            for name, param in model.named_parameters():
                if "t_static" in name:
                    param.fill_(0.125)
    return (
        _PipelineModel(model.module, [] if pooled else ["f0", "f1", "f2"]),
        model.fused_optimizer,
    )


def _prefetch_batches(
    case: _PrefetchCase, *, num_batches: int, rank: int, cold_keys_per_bag: int = 1
) -> List[torchrec.KeyedJaggedTensor]:
    keys_order = ["f0", "f1", "f2"] + (["f_static"] if case.mixed_static else [])
    batches: List[torchrec.KeyedJaggedTensor] = []
    next_cold = 1000 + rank * 100_000
    table_size = case.num_embeddings
    for step in range(num_batches):
        values, lengths, weights = [], [], []
        for f_idx, key in enumerate(keys_order):
            for b in range(4):
                hot = 1 + ((b + step + f_idx) % 12)
                cold = range(next_cold, next_cold + cold_keys_per_bag)
                next_cold += cold_keys_per_bag
                if key == "f_static":
                    cold = [k % table_size for k in cold]
                bag = [hot, hot, *cold]
                values.extend(bag)
                lengths.append(len(bag))
                if case.is_weighted:
                    weights.extend([0.5, 0.25] + [1.0] * cold_keys_per_bag)
        kjt = torchrec.KeyedJaggedTensor.from_lengths_sync(
            keys=keys_order,
            values=torch.tensor(values, dtype=torch.int64),
            lengths=torch.tensor(lengths, dtype=torch.int32),
            weights=(
                torch.tensor(weights, dtype=torch.float32) if case.is_weighted else None
            ),
        )
        batches.append(kjt)
    return batches


def _prefetch_table_state(module):
    """Export both cache and backing storage in key order for comparison across pipelines."""
    module.flush()
    state = {}
    for table_id, name in enumerate(module.table_names):
        chunks = list(
            module.tables.export_keys_values(torch.device("cpu"), 65536, table_id)
        )
        keys, values, optim, scores = zip(*chunks)
        order = torch.cat(keys).argsort()
        state[name] = tuple(
            torch.cat(column)[order] if column[0] is not None else None
            for column in (keys, values, optim, scores)
        )
    return state


def _run_twin_pipeline(pipeline, batches):
    iterator = iter(batches)
    outputs = []
    while True:
        try:
            outputs.append(pipeline.progress(iterator).detach())
        except StopIteration:
            break
    return [out.cpu() for out in outputs]


_PREFETCH_CASES = [
    _PrefetchCase("ec_step_cache", "ec"),
    _PrefetchCase(
        "ec_dedup_lfu",
        "ec",
        score_strategy=DynamicEmbScoreStrategy.LFU,
        use_index_dedup=True,
    ),
    _PrefetchCase("ebc_owner_ftrl_cache", "ebc", optimizer=DynamicEmbOptimType.FTRL),
    _PrefetchCase(
        "ebc_weighted_lfu",
        "ebc",
        score_strategy=DynamicEmbScoreStrategy.LFU,
        is_weighted=True,
    ),
    _PrefetchCase(
        "ebc_requester_lfu",
        "ebc",
        score_strategy=DynamicEmbScoreStrategy.LFU,
        use_index_dedup=True,
    ),
    _PrefetchCase(
        "ebc_requester_weighted_lfu",
        "ebc",
        score_strategy=DynamicEmbScoreStrategy.LFU,
        is_weighted=True,
        use_index_dedup=True,
    ),
    _PrefetchCase(
        "ebc_table_row_wise", "ebc", sharding_type=ShardingType.TABLE_ROW_WISE
    ),
    _PrefetchCase(
        "ebc_mixed_static_fused", "ebc", optimizer=EmbOptimType.ADAM, mixed_static=True
    ),
    _PrefetchCase(
        "ec_eviction", "ec", optimizer=DynamicEmbOptimType.FTRL, eviction=True
    ),
    _PrefetchCase(
        "ebc_eviction", "ebc", optimizer=DynamicEmbOptimType.FTRL, eviction=True
    ),
]


@pytest.mark.parametrize("case", _PREFETCH_CASES, ids=lambda case: case.name)
def test_twin_prefetch_pipeline(case, backend_session, monkeypatch):
    """Compare ordinary and prefetched training on identical keys and initial tables."""
    device = torch.device("cuda", torch.cuda.current_device())
    dim = 16
    # Owner pooling communicates pooled rows with TorchRec reduce-scatter.
    output_dist_options = (
        hier_switch.options(
            world_size=dist.get_world_size(),
            row_bytes=4 * dim,
            all_dynamicemb=not case.mixed_static,
            dist_types=["roundrobin"],
            score_strategies=[case.score_strategy],
        )
        if case.sharding_type == ShardingType.ROW_WISE
        and (case.kind == "ec" or case.use_index_dedup)
        else {}
    )
    # Keep the reference on TorchRec's output dist in both runs.
    baseline, ref_opt = _prefetch_model(case, device, dim, {})
    prefetched, opt = _prefetch_model(case, device, dim, output_dist_options)
    batches = _prefetch_batches(
        case,
        rank=dist.get_rank(),
        num_batches=10 if case.eviction else 6,
        cold_keys_per_bag=200 if case.eviction else 1,
    )
    ref_modules = get_dynamic_emb_module(baseline)
    modules = get_dynamic_emb_module(prefetched)
    assert modules and len(modules) == len(ref_modules)

    evictions = Counter()
    if case.eviction:
        # Adjacent batches share hot keys while cold keys exceed the cache's capacity.
        # Inclusive placement reports victims directly through cache metrics.
        def track_evictions(cache):
            cache.set_record_cache_metrics(True)
            record = cache.record_metrics

            def counted(metrics):
                evictions[cache] += metrics.num_evicted
                record(metrics)

            monkeypatch.setattr(cache, "record_metrics", counted)

        for mod in ref_modules + modules:
            track_evictions(mod.cache)

    reference = _run_twin_pipeline(
        TrainPipelineSparseDist(baseline, ref_opt, device, execute_all_batches=True),
        batches,
    )
    calls = Counter()
    expect_counters = case.use_index_dedup and (
        case.kind == "ec" or case.score_strategy == DynamicEmbScoreStrategy.LFU
    )
    prefetch = BatchedDynamicEmbeddingTablesV2.prefetch

    def check_dispatch(
        module,
        *args,
        forward_stream=None,
        frequency_counters=None,
        scores=None,
        **kwargs,
    ):
        # The pipeline chooses the forward stream. A synchronous fallback supplies none.
        assert (
            forward_stream is not None and torch.cuda.current_stream() != forward_stream
        )
        assert (frequency_counters is not None) == expect_counters
        assert scores is None
        calls[module] += 1
        return prefetch(
            module,
            *args,
            forward_stream=forward_stream,
            frequency_counters=frequency_counters,
            scores=scores,
            **kwargs,
        )

    monkeypatch.setattr(BatchedDynamicEmbeddingTablesV2, "prefetch", check_dispatch)
    actual = _run_twin_pipeline(
        PrefetchTrainPipelineSparseDist(
            prefetched, opt, device, execute_all_batches=True
        ),
        batches,
    )
    hier_switch.check_path(prefetched, output_dist_options)
    assert calls == {mod: len(batches) for mod in modules}
    assert len(actual) == len(reference) == len(batches)
    for got, expected in zip(actual, reference):
        assert torch.isfinite(got).all()
        torch.testing.assert_close(got, expected, rtol=1e-5, atol=1e-5)

    if case.eviction:
        assert sum(evictions[mod.cache] for mod in modules) > 0
        assert sum(evictions[mod.cache] for mod in ref_modules) > 0
    for mod, ref in zip(modules, ref_modules):
        assert mod.runtime.num_queued_batches == 0
        assert mod.cache is not None
        assert torch.count_nonzero(mod.cache._state.key_index_map._ref_counter) == 0
        state, expected = _prefetch_table_state(mod), _prefetch_table_state(ref)
        assert state.keys() == expected.keys()
        for table in state:
            keys, values, optimizer, scores = state[table]
            ref_keys, ref_values, ref_optimizer, ref_scores = expected[table]
            if case.optimizer in (DynamicEmbOptimType.FTRL, EmbOptimType.ADAM):
                assert ref_optimizer is not None
            torch.testing.assert_close(
                (keys, scores), (ref_keys, ref_scores), rtol=0, atol=0
            )
            torch.testing.assert_close(
                (values, optimizer), (ref_values, ref_optimizer), rtol=1e-5, atol=1e-5
            )


def test_requester_prefetch_without_context_preserves_lfu_counts(backend_session):
    device = torch.device("cuda", torch.cuda.current_device())
    case = _PrefetchCase(
        "ebc_requester_lfu",
        "ebc",
        score_strategy=DynamicEmbScoreStrategy.LFU,
        use_index_dedup=True,
    )
    model, _ = _prefetch_model(case, device, dim=16, output_dist_options={})
    collection = model.collection
    # Round-robin sends each rank's repeated key back to that rank's shard.
    world_size = dist.get_world_size()
    key = world_size + dist.get_rank()
    features = torchrec.KeyedJaggedTensor.from_lengths_sync(
        keys=["f0", "f1", "f2"],
        values=torch.tensor([key, key, key, key + world_size, key], device=device),
        lengths=torch.tensor([3, 1, 1], dtype=torch.int32, device=device),
    )
    ctx = collection.create_context()
    dist_input = collection.input_dist(ctx, features).wait().wait()

    collection.prefetch(dist_input)
    output = collection.compute_and_output_dist(ctx, dist_input).wait()
    output.values().sum().backward()

    table_module = next(
        module for module in get_dynamic_emb_module(model) if "t0" in module.table_names
    )
    keys, _, _, scores = _prefetch_table_state(table_module)["t0"]
    assert scores[keys == key].tolist() == [3]
