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

import os
import random
import sys
from datetime import timedelta
from typing import Any, Dict, List, Optional

import pytest
import torch
import torch.distributed as dist
import torchrec
from dynamicemb import (
    BATCH_SIZE_PER_DUMP,
    DynamicEmbInitializerArgs,
    DynamicEmbInitializerMode,
    DynamicEmbScoreStrategy,
    DynamicEmbTableOptions,
)
from dynamicemb.dump_load import get_dynamic_emb_module
from dynamicemb.dynamicemb_config import ScoreStrategy
from dynamicemb.incremental_dump import (
    get_score,
    incremental_dump,
    replay_increment,
    set_score,
)
from dynamicemb.planner import (
    DynamicEmbeddingShardingPlanner,
    DynamicEmbParameterConstraints,
)
from dynamicemb.shard import (
    DynamicEmbeddingBagCollectionSharder,
    DynamicEmbeddingCollectionSharder,
)
from fbgemm_gpu.split_embedding_configs import EmbOptimType
from torchrec.distributed.comm import intra_and_cross_node_pg
from torchrec.distributed.model_parallel import DistributedModelParallel
from torchrec.distributed.planner import Topology
from torchrec.distributed.types import BoundsCheckMode, ShardingType
from torchrec.modules.embedding_configs import BaseEmbeddingConfig, PoolingType

# hier_switch is in unit_tests, a directory up, so it is put on the path from here.
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import hier_switch  # noqa: E402


@pytest.fixture
def current_device():
    assert torch.cuda.is_available()
    return torch.cuda.current_device()


class CustomizedScore:
    def __init__(self, table_names: List[int]):
        self.table_names_ = table_names
        self.steps_: Dict[str, int] = {table_name: 1 for table_name in table_names}

    def get(self, table_name: str):
        assert table_name in self.table_names_
        ret = self.steps_[table_name]
        self.steps_[table_name] += 1
        return ret


def random_indices(batch, min_index, max_index):
    result = set({})
    while len(result) < batch:
        result.add(random.randint(min_index, max_index))
    return result


class Platform:
    def __init__(self, device):
        device_id = device.index
        gpu_name = torch.cuda.get_device_name(device_id)
        if "A100" in gpu_name:
            self.platform = "a100"
            self.intra_host_bw = 300e9
            self.inter_host_bw = 25e9
            self.hbm_cap = 80 * 1024 * 1024 * 1024
        elif "H100" in gpu_name:
            self.platform = "h100"
            self.intra_host_bw = 450e9
            self.inter_host_bw = 25e9  # TODO: need check
            self.hbm_cap = 80 * 1024 * 1024 * 1024
        elif "H200" in gpu_name:
            self.platform = "h200"
            self.intra_host_bw = 450e9
            self.inter_host_bw = 450e9
            self.hbm_cap = 140 * 1024 * 1024 * 1024
        else:
            raise RuntimeError(f"Not plan for {gpu_name}")


def get_planner(
    table_names: List[str],
    eb_configs: List[BaseEmbeddingConfig],
    use_dynamicembs: List[bool],
    score_strategies: List[Optional[ScoreStrategy]],
    batch_size: int,
    multi_hot_sizes: List[int],
    device,
    training: bool = True,
    dynamicemb_options_kwargs: Optional[Dict[str, Any]] = None,
):
    dict_const = {}
    for i in range(len(table_names)):
        const = DynamicEmbParameterConstraints(
            sharding_types=[
                ShardingType.ROW_WISE.value,
            ],
            pooling_factors=[multi_hot_sizes[i]],
            num_poolings=[1],
            enforce_hbm=True,
            bounds_check_mode=BoundsCheckMode.NONE,
            use_dynamicemb=use_dynamicembs[i],
            dynamicemb_options=DynamicEmbTableOptions(
                global_hbm_for_values=1024**3,
                score_strategy=score_strategies[i],
                training=training,
                initializer_args=DynamicEmbInitializerArgs(
                    mode=DynamicEmbInitializerMode.DEBUG,
                ),
                **(dynamicemb_options_kwargs or {}),
            ),
        )
        dict_const[table_names[i]] = const

    platform = Platform(device)
    topology = Topology(
        local_world_size=torchrec.distributed.comm.get_local_size(),
        world_size=dist.get_world_size(),
        compute_device=device.type,
        hbm_cap=platform.hbm_cap,
        # One node's host memory, not one rank's: Topology replicates
        # whatever it is given to every device instead of dividing it.
        ddr_cap=1024 * 1024 * 1024 * 1024 // torchrec.distributed.comm.get_local_size(),
        intra_host_bw=platform.intra_host_bw,
        inter_host_bw=platform.inter_host_bw,
    )
    return DynamicEmbeddingShardingPlanner(
        topology=topology,
        constraints=dict_const,
        batch_size=batch_size,
        debug=True,
    )


def generate_sparse_feature(
    feature_names: List[str],
    multi_hot_sizes: List[int],
    local_batch_size: int,
    unique_indices_list: List[set],
    use_dynamicembs: List[bool],
    num_embeddings: List[int],
):
    feature_num = len(feature_names)
    feature_batch = feature_num * local_batch_size

    indices = []
    lengths = []

    for i in range(feature_batch):
        f = i // local_batch_size
        cur_bag_size = random.randint(0, multi_hot_sizes[f])
        cur_bag = set({})
        while len(cur_bag) < cur_bag_size:
            if use_dynamicembs[f]:
                cur_bag.add(random.randint(0, (1 << 63) - 1))
            else:
                cur_bag.add(random.randint(0, num_embeddings[f] - 1))

        unique_indices_list[f].update(cur_bag)
        indices.extend(list(cur_bag))
        lengths.append(cur_bag_size)

    return torchrec.KeyedJaggedTensor(
        keys=feature_names,
        values=torch.tensor(indices, dtype=torch.int64).cuda(),
        lengths=torch.tensor(lengths, dtype=torch.int64).cuda(),
    )


@pytest.fixture
def optimizer_kwargs():
    optimizer_kwargs_ = {
        "optimizer": EmbOptimType.ADAM,
        "learning_rate": 0.1,
        "beta1": 0.9,
        "beta2": 0.999,
        "weight_decay": 0,
        "eps": 0.001,
    }
    return optimizer_kwargs_


@pytest.fixture(scope="session")
def backend_session():
    dist.init_process_group(backend="nccl", timeout=timedelta(seconds=120))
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
    "table_num, num_embeddings, use_dynamicembs, score_strategies, multi_hot_sizes",
    [
        pytest.param(
            1,
            [BATCH_SIZE_PER_DUMP * 8],
            [True],
            [DynamicEmbScoreStrategy.TIMESTAMP],
            [10],
        ),
        pytest.param(
            4,
            [BATCH_SIZE_PER_DUMP * 8] * 4,
            [True] * 4,
            [
                DynamicEmbScoreStrategy.STEP,
                DynamicEmbScoreStrategy.TIMESTAMP,
                DynamicEmbScoreStrategy.CUSTOMIZED,
                DynamicEmbScoreStrategy.STEP,
            ],
            [10] * 4,
        ),
        pytest.param(
            4,
            [BATCH_SIZE_PER_DUMP * 8] * 4,
            [False, False, False, False],
            [None, None, None, None],
            [10] * 4,
        ),
        pytest.param(
            4,
            [BATCH_SIZE_PER_DUMP * 8] * 4,
            [True, False, True, False],
            [
                DynamicEmbScoreStrategy.STEP,
                None,
                DynamicEmbScoreStrategy.CUSTOMIZED,
                None,
            ],
            [10] * 4,
        ),
        pytest.param(
            4,
            [BATCH_SIZE_PER_DUMP * 8] * 4,
            [True] * 4,
            [DynamicEmbScoreStrategy.CUSTOMIZED] * 4,
            [10] * 4,
        ),
    ],
)
@pytest.mark.parametrize(
    "is_pooled, pooling_mode",
    [
        (True, PoolingType.SUM),
        (False, None),
        (False, None),
    ],
)
@pytest.mark.parametrize("local_batch", [128])
@pytest.mark.parametrize("num_iteration", [12])
@pytest.mark.parametrize("dump_interval", [3])
@pytest.mark.parametrize("dim", [8])
@torch.no_grad()
def test_incremental_dump_api(
    request,
    table_num,
    num_embeddings,
    use_dynamicembs,
    score_strategies,
    multi_hot_sizes,
    is_pooled,
    pooling_mode,
    local_batch,
    num_iteration,
    dump_interval,
    dim,
    optimizer_kwargs,
    backend_session,
):
    local_rank = int(os.environ["LOCAL_RANK"])
    device = torch.device(f"cuda:{local_rank}")

    table_names = [f"t_{t}" for t in range(table_num)]
    feature_names = [f"f_{t}" for t in range(table_num)]

    if is_pooled:
        eb_configs = [
            torchrec.EmbeddingBagConfig(
                name=table_names[feature_idx],
                embedding_dim=dim,
                num_embeddings=num_embeddings[feature_idx],
                feature_names=[feature_names[feature_idx]],
                pooling=pooling_mode,
            )
            for feature_idx in range(table_num)
        ]
        ebc = torchrec.EmbeddingBagCollection(
            device=torch.device("meta"),
            tables=eb_configs,
        )
    else:
        eb_configs = [
            torchrec.EmbeddingConfig(
                name=table_names[feature_idx],
                embedding_dim=dim,
                num_embeddings=num_embeddings[feature_idx],
                feature_names=[feature_names[feature_idx]],
            )
            for feature_idx in range(table_num)
        ]
        ebc = torchrec.EmbeddingCollection(
            device=torch.device("meta"),
            tables=eb_configs,
        )

    print("EmbeddingCollection:", ebc)
    output_dist_options = hier_switch.options(
        world_size=dist.get_world_size(),
        row_bytes=4 * dim,
        all_dynamicemb=all(use_dynamicembs),
        score_strategies=score_strategies,
    )
    planner = get_planner(
        table_names,
        eb_configs,
        use_dynamicembs,
        score_strategies,
        local_batch,
        multi_hot_sizes,
        device,
        dynamicemb_options_kwargs=output_dist_options,
    )

    if is_pooled:
        sharder = DynamicEmbeddingBagCollectionSharder(
            fused_params=optimizer_kwargs, use_index_dedup=bool(output_dist_options)
        )
    else:
        sharder = DynamicEmbeddingCollectionSharder(
            fused_params=optimizer_kwargs, use_index_dedup=False
        )

    plan = planner.collective_plan(ebc, [sharder], dist.GroupMember.WORLD)
    print("Plan:", plan)

    model = DistributedModelParallel(
        module=ebc,
        device=device,
        # pyre-ignore
        sharders=[sharder],
        plan=plan,
    )
    hier_switch.track(model, output_dist_options)

    customized_scores = CustomizedScore(table_names)
    ret: Dict[str, Dict[str, int]] = get_score(model)
    prefix_path = "model"

    if ret is None:
        return
    else:
        assert len(ret) == 1 and prefix_path in ret
    undump_score: Dict[str, int] = ret[prefix_path]

    scores_to_set: Dict[str, int] = {}
    for i in range(table_num):
        if score_strategies[i] == DynamicEmbScoreStrategy.CUSTOMIZED:
            scores_to_set[table_names[i]] = customized_scores.get(table_names[i])
    all_customized = (
        True
        if score_strategies == [DynamicEmbScoreStrategy.CUSTOMIZED] * table_num
        else False
    )
    param_scores = (
        scores_to_set[table_names[0]]
        if all_customized
        else {prefix_path: scores_to_set}
    )
    set_score(model, param_scores)
    undump_score.update(scores_to_set)

    for i in range(0, num_iteration):
        unique_indices = [set({}) for _ in table_names]
        for j in range(dump_interval):
            scores_to_set: Dict[str, int] = {}
            for i in range(table_num):
                if score_strategies[i] == DynamicEmbScoreStrategy.CUSTOMIZED:
                    scores_to_set[table_names[i]] = customized_scores.get(
                        table_names[i]
                    )
            set_score(model, {prefix_path: scores_to_set})
            sparse_feature = generate_sparse_feature(
                feature_names,
                multi_hot_sizes,
                local_batch,
                unique_indices,
                use_dynamicembs,
                num_embeddings,
            )
            ret = model(sparse_feature)  # => this is awaitable
            kt = ret.values()  # wait

        print("Dump score=", undump_score)
        param_scores = (
            undump_score[table_names[0]]
            if all_customized
            else {prefix_path: undump_score}
        )
        res = incremental_dump(model, param_scores, intra_and_cross_node_pg()[0])
        dr = res[prefix_path]  # DeltaDumpResult for this collection
        undump_score = {
            tn: dr.meta[j]["current_score"] for j, tn in enumerate(dr.table_names)
        }
        for i, (table_name, indices) in enumerate(zip(table_names, unique_indices)):
            if use_dynamicembs[i]:
                col = dr.table_names.index(table_name)
                dump_keys = dr.keys[col]
                dump_vals = dr.values[col]
                dumped_indices = set(dump_keys.tolist())
                assert indices.issubset(dumped_indices)

                ############### Test the dumped embeddings ###############
                dump_keys = dump_keys % 100000
                dump_vals = dump_vals.to(dump_keys.dtype)
                assert torch.all(dump_keys.unsqueeze(1).expand(-1, dim) == dump_vals)

    hier_switch.check_path(model, output_dist_options)


def _output_dist_options(score_strategies, dim) -> Dict[str, Any]:
    """The output_dist fields (hier_switch.py) of the tables of
    _build_sharded_model, whose output is fp32 (the default)."""
    return hier_switch.options(
        world_size=dist.get_world_size(),
        row_bytes=4 * dim,
        score_strategies=score_strategies,
    )


def _build_sharded_model(
    table_names, eb_configs, score_strategies, batch, dim, device, training=True
):
    """One row-wise sharded EmbeddingCollection over dynamic embedding tables.

    ``training=False`` builds a serving replica: the table option (not
    ``nn.Module.training``) is what drops the optimizer, so the value row is the
    embedding alone and there is no per-row state for a replay to restore.
    """
    ebc = torchrec.EmbeddingCollection(device=torch.device("meta"), tables=eb_configs)
    output_dist_options = _output_dist_options(score_strategies, dim)
    planner = get_planner(
        table_names,
        eb_configs,
        [True] * len(table_names),
        score_strategies,
        batch,
        [1] * len(table_names),
        device,
        training=training,
        dynamicemb_options_kwargs=output_dist_options,
    )
    sharder = DynamicEmbeddingCollectionSharder(
        fused_params={"optimizer": EmbOptimType.SGD, "learning_rate": 0.1},
        use_index_dedup=False,
    )
    plan = planner.collective_plan(ebc, [sharder], dist.GroupMember.WORLD)
    model = DistributedModelParallel(
        module=ebc, device=device, sharders=[sharder], plan=plan
    )
    hier_switch.track(model, output_dist_options)
    return model


@pytest.mark.parametrize("table_num, dim, local_batch", [(2, 8, 64)])
@torch.no_grad()
def test_replay_increment_distributed(
    request, table_num, dim, local_batch, backend_session
):
    """A globally gathered delta replayed into a second sharded model: every rank
    keeps only the keys it owns, and together they restore the whole delta."""
    local_rank = int(os.environ["LOCAL_RANK"])
    dist.get_world_size()
    device = torch.device(f"cuda:{local_rank}")
    prefix_path = "model"

    table_names = [f"t_{t}" for t in range(table_num)]
    eb_configs = [
        torchrec.EmbeddingConfig(
            name=table_names[t],
            embedding_dim=dim,
            num_embeddings=BATCH_SIZE_PER_DUMP * 8,
            feature_names=[f"f_{t}"],
        )
        for t in range(table_num)
    ]
    strategies = [DynamicEmbScoreStrategy.TIMESTAMP] * table_num

    train_model = _build_sharded_model(
        table_names, eb_configs, strategies, local_batch, dim, device
    )
    # A serving replica: no optimizer state in the value row, and eval forwards
    # that neither insert nor admit, so everything it holds came from the delta.
    serve_model = _build_sharded_model(
        table_names, eb_configs, strategies, local_batch, dim, device, training=False
    )
    serve_model.eval()

    unique_indices = [set({}) for _ in table_names]
    sparse_feature = generate_sparse_feature(
        [f"f_{t}" for t in range(table_num)],
        [1] * table_num,
        local_batch,
        unique_indices,
        [True] * table_num,
        [BATCH_SIZE_PER_DUMP * 8] * table_num,
    )
    trained = {k: v.values().clone() for k, v in train_model(sparse_feature).items()}
    hier_switch.check_path(train_model, _output_dist_options(strategies, dim))

    pg = intra_and_cross_node_pg()[0]
    deltas = incremental_dump(train_model, 0, pg)
    stats = replay_increment(serve_model, deltas)

    delta = deltas[prefix_path]
    for j, table_name in enumerate(delta.table_names):
        s = stats[prefix_path][table_name]
        total = delta.keys[j].numel()
        assert s.upserted + s.skipped == total

        # Row-wise sharding is a partition: the ranks' shares must sum to the
        # whole delta, with no key landing on two ranks.
        counted = torch.tensor([s.upserted], dtype=torch.int64, device=device)
        dist.all_reduce(counted, group=pg)
        assert int(counted.item()) == total, (int(counted.item()), total)

    # What the replica is for: serving the same batch and returning what the
    # source would. Comparing forward outputs rather than a dump of the replica
    # exercises the path a replica is actually used through -- input dist,
    # lookup, pooling -- instead of re-reading the table the replay just wrote.
    served = {k: v.values() for k, v in serve_model(sparse_feature).items()}
    assert set(served.keys()) == set(trained.keys())
    for feature in trained:
        torch.testing.assert_close(served[feature], trained[feature])


@torch.no_grad()
def test_erase_untracked_is_the_groups_not_one_ranks(request, backend_session):
    """A delta gathers every rank's keys and slots, and is then handed whole to
    every receiver, so a rank that erased keys without retaining them has to taint
    it even when the rank whose copy is shipped did not. Otherwise the receiver
    replays a delta that is missing the reclaimed slots those erases left."""
    if dist.get_world_size() < 2:
        pytest.skip("needs a second rank to erase on")
    local_rank = int(os.environ["LOCAL_RANK"])
    device = torch.device(f"cuda:{local_rank}")
    table_names = ["t_0", "t_1"]
    dim, local_batch = 8, 64
    eb_configs = [
        torchrec.EmbeddingConfig(
            name=name,
            embedding_dim=dim,
            num_embeddings=BATCH_SIZE_PER_DUMP * 8,
            feature_names=[f"f_{t}"],
        )
        for t, name in enumerate(table_names)
    ]
    strategies = [DynamicEmbScoreStrategy.TIMESTAMP] * len(table_names)
    train_model = _build_sharded_model(
        table_names, eb_configs, strategies, local_batch, dim, device
    )
    serve_model = _build_sharded_model(
        table_names, eb_configs, strategies, local_batch, dim, device, training=False
    )
    serve_model.eval()

    sparse_feature = generate_sparse_feature(
        [f"f_{t}" for t in range(len(table_names))],
        [1] * len(table_names),
        local_batch,
        [set({}) for _ in table_names],
        [True] * len(table_names),
        [BATCH_SIZE_PER_DUMP * 8] * len(table_names),
    )
    train_model(sparse_feature)
    hier_switch.check_path(train_model, _output_dist_options(strategies, dim))

    pg = intra_and_cross_node_pg()[0]
    prefix_path = "model"
    everything = incremental_dump(train_model, 0, pg)[prefix_path]

    # Rank 1, and only rank 1, erases table t_0's keys without RETAIN_KEY. The
    # keys it does not own are simply absent from its table.
    if dist.get_rank() == 1:
        j = everything.table_names.index("t_0")
        keys = everything.keys[j].to(device)
        modules = get_dynamic_emb_module(train_model)
        assert modules, "no dynamic embedding module found in the model"
        for module in modules:
            table_id = module._table_names.index("t_0")
            assert module._storage.erase_keys(table_id, keys) > 0

    deltas = incremental_dump(train_model, 0, pg)
    delta = deltas[prefix_path]
    flags = {
        name: delta.meta[j]["erase_untracked"]
        for j, name in enumerate(delta.table_names)
    }
    # Every rank sees rank 1's erase, and only on the table it touched.
    assert flags == {"t_0": True, "t_1": False}, flags

    with pytest.raises(ValueError, match="without retaining"):
        replay_increment(serve_model, deltas)


def test_exclusive_access_votes_before_touching_checkpoint(backend_session, tmp_path):
    """Ranks without a local table still participate in the boundary."""
    from dynamicemb import DynamicEmbExclusiveAccess, DynamicEmbDump, DynamicEmbPoolingMode
    from test_no_grad_slot_lifetime import batch, make_model

    rank = dist.get_rank()
    owner = dist.get_world_size() - 1
    model = torch.nn.Module()
    if rank == owner:
        model, _ = make_model(DynamicEmbPoolingMode.NONE, "cache")
        model.prefetch(*batch(0))
    snapshot = tmp_path / "snapshot"
    with pytest.raises(RuntimeError, match="1 forward" if rank == owner else "another rank"):
        DynamicEmbDump(str(snapshot), model)
    assert not snapshot.exists()
    if rank == owner:
        model(*batch(0)).sum().backward()
    with DynamicEmbExclusiveAccess(model, pg=dist.group.WORLD):
        with DynamicEmbExclusiveAccess(model, pg=dist.group.WORLD):
            if rank == owner:
                model.reset_cache_states()

    def fail():
        raise RuntimeError("last writer failed")

    if rank == owner:
        model._storage._state.buffers.host_writeback.submit(fail)
    with pytest.raises(RuntimeError, match="last writer" if rank == owner else "another rank"):
        with DynamicEmbExclusiveAccess(model, pg=dist.group.WORLD):
            pytest.fail("entry must propagate the writer failure")


@pytest.mark.parametrize("standalone", [False, True])
@torch.no_grad()
def test_dump_uses_one_timestamp_per_rank(
    backend_session, tmp_path, monkeypatch, standalone
):
    """Recover the rank's dump time from each saved age and its original score."""
    import dynamicemb.dump_load as dl
    from dynamicemb import DynamicEmbPoolingMode
    from dynamicemb.checkpoint.files import encode_checkpoint_file_path
    from runtime_helpers import make_model

    rank, world_size = dist.get_rank(), dist.get_world_size()
    snapshot = tmp_path / f"snapshot-{rank}"
    keys = torch.tensor([rank, rank + world_size], device="cuda")
    offsets = torch.arange(3, device="cuda")
    model = torch.nn.ModuleList()
    for _ in range(1 if standalone else 2):
        tables, _ = make_model(DynamicEmbPoolingMode.NONE, "hbm")
        tables(keys, offsets)
        model.append(tables)

    if standalone:
        model[0].dump(str(snapshot), optim=False)
    else:
        collections = [(str(i), str(i), tables) for i, tables in enumerate(model)]
        monkeypatch.setattr(dl, "find_sharded_modules", lambda *args: collections)
        dl.DynamicEmbDump(str(snapshot), model)

    dump_times = set()
    for i, tables in enumerate(model):
        directory = snapshot if standalone else snapshot / str(i)
        for table_id, name in enumerate(tables.table_names):
            path = encode_checkpoint_file_path(
                str(directory), name, rank, world_size, "scores"
            )
            age = torch.from_file(path, size=1, dtype=torch.int64).item()
            *_, score = next(
                tables.tables.export_keys_values(torch.device("cpu"), table_id=table_id)
            )
            dump_times.add(score.item() + age)
    assert len(dump_times) == 1


@pytest.mark.parametrize("failure", ["empty", "topology", "discovery", "root", "second_table", "no_local"])
def test_dump_phase_votes(backend_session, tmp_path, monkeypatch, failure):
    import dynamicemb.batched_dynamicemb_tables as tables
    import dynamicemb.dump_load as dl
    from dynamicemb import DynamicEmbPoolingMode
    from test_no_grad_slot_lifetime import make_model

    if dist.get_world_size() < 2:
        pytest.skip("needs a peer")
    owner = dist.get_rank() == 0
    model = torch.nn.Module()
    if failure != "empty" and (owner or failure != "no_local"):
        model, _ = make_model(DynamicEmbPoolingMode.NONE, "hbm")
    collections = [("model", "model", model)]
    if failure == "empty" or (failure == "topology" and not owner):
        collections = []
    monkeypatch.setattr(dl, "find_sharded_modules", lambda *args: collections)
    snapshot = tmp_path / f"snapshot-{dist.get_rank()}"
    if failure == "empty":
        with pytest.warns(UserWarning, match="No sharded"):
            dl.DynamicEmbDump(str(snapshot), model)
        assert not snapshot.exists()
        return
    if failure == "no_local":
        with dl.DynamicEmbExclusiveAccess(model, pg=dist.group.WORLD):
            dl.DynamicEmbDump(str(snapshot), model)
        assert (snapshot / "model").is_dir()
        return
    if failure == "topology":
        with pytest.raises(RuntimeError, match="paths differ"):
            dl.DynamicEmbDump(str(snapshot), model)
        assert not snapshot.exists()
        return

    def fail(*args):
        raise RuntimeError("injected dump failure")

    if owner:
        if failure == "discovery":
            monkeypatch.setattr(dl, "find_sharded_modules", fail)
        elif failure == "root":
            monkeypatch.setattr(dl, "_prepare_dump_directory", fail)
        else:
            encode = tables.encode_meta_json_file_path

            def encode_checked(path, name):
                return fail() if name == "t1" else encode(path, name)

            monkeypatch.setattr(tables, "encode_meta_json_file_path", encode_checked)
    with pytest.raises(RuntimeError, match="injected dump failure" if owner else "another rank"):
        dl.DynamicEmbDump(str(snapshot), model)
    for module in dl.get_dynamic_emb_module(model):
        assert not module.runtime.has_exclusive_access


def _share_checkpoint_shards(directory):
    # pytest gives each rank a private directory. Reconstruct the tiny
    # checkpoint locally so the reader sees all shards and rank 0's metadata.
    files = {f.name: f.read_bytes() for f in directory.iterdir()}
    shards = [None] * dist.get_world_size()
    dist.all_gather_object(shards, files)
    for shard in shards:
        for name, content in shard.items():
            (directory / name).write_bytes(content)


@torch.no_grad()
def test_selective_checkpoint(backend_session, tmp_path, monkeypatch):
    import dynamicemb.dump_load as dl
    from dynamicemb import DynamicEmbPoolingMode
    from runtime_helpers import make_model

    # Use real module traversal with two collections sharing the same table names.
    def make_collections():
        model = torch.nn.Module()
        model.embeddings, _ = make_model(DynamicEmbPoolingMode.NONE, "hbm")
        model.other, _ = make_model(DynamicEmbPoolingMode.NONE, "hbm")
        return model

    source = make_collections()
    monkeypatch.setattr(dl, "ShardedEmbeddingCollection", type(source.embeddings))
    rank = dist.get_rank()
    keys = torch.tensor([rank, rank + dist.get_world_size()], device="cuda")
    for module in source.children():
        module(keys, torch.arange(3, device="cuda"))

    selected = {"model.embeddings": ["t0"]}
    partial = tmp_path / f"partial-{rank}"
    dl.DynamicEmbDump(str(partial), source, table_names=selected)
    assert {p.name for p in partial.iterdir()} == {"model.embeddings"}
    files = [p.name for p in (partial / "model.embeddings").iterdir()]
    assert files and all(name.startswith("t0") for name in files)

    # Load from a full checkpoint so any accidental fallback is observable.
    full = tmp_path / f"full-{rank}"
    dl.DynamicEmbDump(str(full), source)
    for name in ("model.embeddings", "model.other"):
        _share_checkpoint_shards(full / name)
    target = make_collections()
    dl.DynamicEmbLoad(str(full), target, table_names=selected)
    assert target.embeddings.tables.key_index_map.size(0) == 1
    assert target.embeddings.tables.key_index_map.size(1) == 0
    assert target.other.tables.key_index_map.size(0) == 0
    assert target.other.tables.key_index_map.size(1) == 0


@pytest.mark.parametrize(
    "selection,error",
    [
        ({}, None),
        ({"model": []}, None),
        ({"model": None}, TypeError),
        ({"model": "t0"}, TypeError),
        (["t0"], TypeError),
        ({"embeddings": ["t0"]}, ValueError),
    ],
)
def test_checkpoint_selection_before_io(backend_session, tmp_path, monkeypatch, selection, error):
    import dynamicemb.dump_load as dl
    from dynamicemb import DynamicEmbPoolingMode
    from runtime_helpers import make_model

    tables, _ = make_model(DynamicEmbPoolingMode.NONE, "hbm")
    monkeypatch.setattr(dl, "ShardedEmbeddingCollection", type(tables))
    path = tmp_path / "unused"
    for operation in (dl.DynamicEmbDump, dl.DynamicEmbLoad):
        if error is None:
            operation(str(path), tables, table_names=selection)
        else:
            with pytest.raises(error, match="table_names|Unknown checkpoint collection"):
                operation(str(path), tables, table_names=selection)
        assert not path.exists()
        assert not tables.runtime.has_failed


@pytest.mark.parametrize(
    "case",
    ["single", "multiple", "standalone", "metadata", "counter", "no_local", "discovery", "success"],
)
@torch.no_grad()
def test_load_phase_votes(backend_session, tmp_path, monkeypatch, case):
    """A local failure must reach peers before any of them can resume training."""
    from pathlib import Path

    import dynamicemb.dump_load as dl
    from dynamicemb import DynamicEmbPoolingMode
    from dynamicemb.checkpoint.files import encode_checkpoint_file_path, encode_meta_json_file_path
    from runtime_helpers import make_model

    rank, world_size = dist.get_rank(), dist.get_world_size()
    if world_size < 2:
        pytest.skip("needs a peer")
    counter = case == "counter"
    tables, _ = make_model(DynamicEmbPoolingMode.NONE, "hbm", admit=counter)
    keys = torch.tensor([rank, rank + world_size], device="cuda")
    offsets = torch.arange(3, device="cuda")
    tables(keys, offsets)
    if counter:
        tables(keys, offsets)

    snapshot = tmp_path / f"snapshot-{rank}"
    directory = snapshot / "model"
    tables.dump(str(directory), counter=counter)
    _share_checkpoint_shards(directory)

    empty = rank != 0 and case in ("no_local", "success")
    model = torch.nn.Module() if empty else tables

    def discover(*args):
        if case == "discovery" and rank == 0:
            raise ValueError("discovery failed")
        return [("model", "model", model)]

    monkeypatch.setattr(dl, "find_sharded_modules", discover)
    selected = {"model": ["t0"]} if case in ("single", "no_local", "success") else None
    if case == "success":
        dl.DynamicEmbLoad(str(snapshot), model, table_names=selected)
        assert not tables.runtime.has_failed
        return

    error_type, message = ValueError, "number of scores"
    if case == "discovery":
        message = "discovery failed"
    elif case == "metadata":
        error_type, message = RuntimeError, "Error loading data from JSON"
        if rank == 0:
            Path(encode_meta_json_file_path(str(directory), "t0")).write_text("{")
    elif counter:
        message = "counter load failed"

        def fail(*args, **kwargs):
            raise ValueError("counter load failed")

        if rank == 0:
            monkeypatch.setattr(tables._admission_counter, "load", fail)
    elif rank == 0:
        scores = encode_checkpoint_file_path(str(directory), "t0", rank, world_size, "scores")
        Path(scores).write_bytes(b"")

    with pytest.raises(
        error_type if rank == 0 else RuntimeError,
        match=message if rank == 0 else "another rank",
    ):
        if case == "standalone":
            tables.load(str(directory))
        else:
            with dl.DynamicEmbExclusiveAccess(model, pg=dist.group.WORLD):
                dl.DynamicEmbLoad(str(snapshot), model, table_names=selected, counter=counter)
    assert not tables.runtime.has_exclusive_access
    assert tables.runtime.has_failed == (not empty and case != "discovery")
    dist.barrier()  # A subsequent collective must still work on every rank.
