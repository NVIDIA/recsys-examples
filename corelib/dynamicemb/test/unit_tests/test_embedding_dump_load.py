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
import shutil
from itertools import product
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import click
import hier_switch
import torch
import torch.distributed as dist
import torch.nn as nn
from dynamicemb import (
    DynamicEmbScoreStrategy,
    DynamicEmbTableOptions,
    FrequencyAdmissionStrategy,
    get_global_table_capacity,
)
from dynamicemb.batched_dynamicemb_tables import BatchedDynamicEmbeddingTablesV2
from dynamicemb.dump_load import (
    DynamicEmbDump,
    DynamicEmbLoad,
    find_sharded_modules,
    get_dynamic_emb_module,
)
from dynamicemb.dynamicemb_config import (
    DEFAULT_BUCKET_CAPACITY,
    DynamicEmbInitializerArgs,
    DynamicEmbInitializerMode,
    ScoreStrategy,
    get_table_value_bytes,
)
from dynamicemb.embedding_admission import KVCounter
from dynamicemb.key_ownership import hashed_shard_capacity, murmur3_fmix64
from dynamicemb.key_value_table import DynamicEmbStorage, HybridStorage
from dynamicemb.planner import get_planner
from dynamicemb.scored_hashtable import ScoreArg, ScorePolicy
from dynamicemb.shard import (
    DynamicEmbeddingBagCollectionSharder,
    DynamicEmbeddingCollectionSharder,
)
from dynamicemb.shard.input_dist import dist_type_codes
from dynamicemb.types import MAX_BUCKET_CAPACITY, AdmissionStrategy
from fbgemm_gpu.split_embedding_configs import EmbOptimType, SparseType
from torchrec import DataType
from torchrec.distributed.model_parallel import DistributedModelParallel
from torchrec.modules.embedding_configs import EmbeddingBagConfig, EmbeddingConfig
from torchrec.modules.embedding_modules import (
    EmbeddingBagCollection,
    EmbeddingCollection,
)
from torchrec.sparse.jagged_tensor import KeyedJaggedTensor, KeyedTensor

# Constant value every table in these tests initializes its embeddings with.
# Tests that assert on embedding values compare against it.
TABLE_INITIALIZER_VALUE = 1e-1

# Per-rank room for keys an admission strategy is still counting. They are
# erased on admission, so this only has to hold the ones still waiting.
ADMISSION_COUNTER_CAPACITY = 1024 * 1024

# Prefix "<scope>/" of every table name when set, as TorchRec names the tables
# of fused feature groups; such a table dumps into a subdirectory.
TABLE_SCOPE = ""


def idx_to_name(embedding_collection_idx: int, embedding_idx: int) -> Tuple[str, str]:
    table_name = f"embedding_collection_{embedding_collection_idx}_{embedding_idx}"
    return (
        f"feature_{embedding_collection_idx}_{embedding_idx}",
        f"{TABLE_SCOPE}/{table_name}" if TABLE_SCOPE else table_name,
    )


def data_parallel_idx_to_name(embedding_collection_idx: int) -> Tuple[str, str]:
    return (
        f"data_parallel_feature_{embedding_collection_idx}",
        f"data_parallel_table_{embedding_collection_idx}",
    )


def get_optimizer_kwargs(optimizer_type: str) -> Dict[str, Any]:
    if optimizer_type == "sgd":
        return {"optimizer": EmbOptimType.SGD, "lr": 1e-3}
    elif optimizer_type == "adam":
        return {"optimizer": EmbOptimType.ADAM, "lr": 1e-3}
    elif optimizer_type == "adagrad":
        return {"optimizer": EmbOptimType.EXACT_ADAGRAD, "lr": 1e-3}
    elif optimizer_type == "rowwise_adagrad":
        return {"optimizer": EmbOptimType.EXACT_ROWWISE_ADAGRAD, "lr": 1e-3}
    else:
        raise ValueError("unknown optimizer type")


def get_score_strategy(score_strategy_str: str) -> ScoreStrategy:
    if score_strategy_str == "timestamp":
        return DynamicEmbScoreStrategy.TIMESTAMP
    elif score_strategy_str == "step":
        return DynamicEmbScoreStrategy.STEP
    elif score_strategy_str == "lfu":
        return DynamicEmbScoreStrategy.LFU
    elif score_strategy_str == "lru_lfu":
        return (DynamicEmbScoreStrategy.TIMESTAMP, DynamicEmbScoreStrategy.LFU)
    else:
        raise ValueError(f"Invalid score strategy: {score_strategy_str}")


def assert_batched_dynamicemb_storage_class(
    model,
    *,
    caching: bool,
    global_hbm_budget_scale: float = 1.0,
) -> None:
    """Check ``BatchedDynamicEmbeddingTablesV2`` backing storage type.

    - Must be :class:`DynamicEmbStorage` or :class:`HybridStorage`.
    - With ``--caching``: expect ``DynamicEmbStorage`` (backing store under cache).
    - No cache and ``global_hbm_budget_scale < 1``: expect ``HybridStorage``
      (the generic prefetch path / two-tier).
    - No cache and full budget: expect single-tier ``DynamicEmbStorage``.
    """
    for _, _, sharded_module in find_sharded_modules(model, ""):
        for emb in get_dynamic_emb_module(sharded_module):
            storage = emb.tables
            assert isinstance(storage, (DynamicEmbStorage, HybridStorage)), (
                "BatchedDynamicEmbedding storage must be DynamicEmbStorage or "
                f"HybridStorage, got {type(storage)}"
            )
            if caching:
                assert isinstance(
                    storage, DynamicEmbStorage
                ), f"With --caching, expected DynamicEmbStorage, got {type(storage)}"
            elif global_hbm_budget_scale < 1.0:
                assert isinstance(storage, HybridStorage), (
                    f"With global_hbm_budget_scale={global_hbm_budget_scale} (no cache), "
                    f"expected HybridStorage, got {type(storage)}"
                )
            else:
                assert isinstance(storage, DynamicEmbStorage), (
                    "Full HBM budget without cache: expected DynamicEmbStorage, "
                    f"got {type(storage)}"
                )


def assert_get_dynamic_emb_module_finds_submodules(model) -> None:
    """Verify get_dynamic_emb_module discovers BatchedDynamicEmbeddingTablesV2.

    Tests two paths:
      1. Via find_sharded_modules + get_dynamic_emb_module (existing usage)
      2. Via get_dynamic_emb_module directly on the DMP model (requires
         children() traversal through wrapper modules, the fix for #353)

    Both must return the same set of modules.
    """
    # Path 1: existing approach - find sharded modules first, then search each
    via_sharded = []
    for _, _, sharded_module in find_sharded_modules(model, ""):
        via_sharded.extend(get_dynamic_emb_module(sharded_module))

    # Path 2: search directly on the DMP wrapper (requires children() traversal)
    via_dmp = get_dynamic_emb_module(model)

    assert (
        len(via_sharded) > 0
    ), "find_sharded_modules + get_dynamic_emb_module found no modules"
    assert (
        len(via_dmp) > 0
    ), "get_dynamic_emb_module on DMP model found no modules (children() traversal broken)"

    # Every module found via either path must be BatchedDynamicEmbeddingTablesV2
    for m in via_sharded:
        assert isinstance(
            m, BatchedDynamicEmbeddingTablesV2
        ), f"Expected BatchedDynamicEmbeddingTablesV2, got {type(m)}"
    for m in via_dmp:
        assert isinstance(
            m, BatchedDynamicEmbeddingTablesV2
        ), f"Expected BatchedDynamicEmbeddingTablesV2, got {type(m)}"

    # Both paths must discover the exact same set of modules (by identity)
    ids_sharded = set(id(m) for m in via_sharded)
    ids_dmp = set(id(m) for m in via_dmp)
    assert ids_sharded == ids_dmp, (
        f"Module sets differ: via_sharded has {len(ids_sharded)} modules, "
        f"via_dmp has {len(ids_dmp)} modules"
    )

    # No duplicates in either result
    assert len(via_sharded) == len(ids_sharded), "Duplicates in via_sharded path"
    assert len(via_dmp) == len(ids_dmp), "Duplicates in via_dmp path"


def update_scores(
    score_strategy: str,
    expect_scores: Dict[int, int],
    key: int,
    step: int,
):
    if score_strategy == "step":
        expect_scores[key] = step
    elif score_strategy == "lfu":
        if key not in expect_scores:
            expect_scores[key] = 1
        else:
            expect_scores[key] = expect_scores[key] + 1
    else:
        return


def random_key(key_dtype: torch.dtype) -> int:
    """A random key of *key_dtype*.

    int64 keys are non-negative. int32 keys take the whole int32 range, negative
    keys included, except -4 to -1: a table stores an int32 key widened to int64
    with its sign, and as int64 those four are the hash table's reserved keys.
    """
    if key_dtype == torch.int64:
        return random.randint(0, (1 << 63) - 1)
    while True:
        key = random.randint(-(1 << 31), (1 << 31) - 1)
        if not -4 <= key <= -1:
            return key


def generate_sparse_feature(
    num_embedding_collections: int,
    num_embeddings: List[int],
    multi_hot_sizes: List[int],
    rank: int,
    world_size: int,
    batch_size: int,
    num_iterations: int,
    score_strategy: str,
    scores_collection: Dict[str, Dict[int, int]],
    seed: int = 42,
    key_dtype: torch.dtype = torch.int64,
):
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    batch_size_per_rank = batch_size // world_size
    kjts = []
    all_kjts = []
    for embedding_collection_id in range(num_embedding_collections):
        for embedding_id, _ in enumerate(num_embeddings):
            _, table_name = idx_to_name(embedding_collection_id, embedding_id)
            scores_collection[table_name] = {}
    step = 0
    for _ in range(num_iterations):
        step += 1
        cur_indices, cur_lengths = [], []
        all_indices, all_lengths = [], []
        keys = []
        for embedding_collection_id in range(num_embedding_collections):
            for embedding_id, num_embedding in enumerate(num_embeddings):
                feature_name, table_name = idx_to_name(
                    embedding_collection_id, embedding_id
                )
                expected_scores: Dict[int, int] = scores_collection[table_name]
                for sample_id in range(batch_size):
                    hotness = random.randint(
                        0, multi_hot_sizes[embedding_collection_id]
                    )
                    indices = [random_key(key_dtype) for _ in range(hotness)]
                    all_indices.extend(indices)
                    all_lengths.append(hotness)
                    if sample_id // batch_size_per_rank == rank:
                        cur_indices.extend(indices)
                        cur_lengths.append(hotness)
                    for index in indices:
                        update_scores(score_strategy, expected_scores, index, step)
                keys.append(feature_name)
        kjts.append(
            KeyedJaggedTensor.from_lengths_sync(
                keys=keys,
                values=torch.tensor(cur_indices, dtype=key_dtype).cuda(),
                lengths=torch.tensor(cur_lengths, dtype=torch.int64).cuda(),
            )
        )
        all_kjts.append(
            KeyedJaggedTensor.from_lengths_sync(
                keys=keys,
                values=torch.tensor(all_indices, dtype=key_dtype).cuda(),
                lengths=torch.tensor(all_lengths, dtype=torch.int64).cuda(),
            )
        )
    return kjts, keys, all_kjts


class TestModel(nn.Module):
    def __init__(
        self,
        embedding_modules: List[Union[EmbeddingCollection, EmbeddingBagCollection]],
    ):
        super().__init__()
        self.embedding_modules = nn.ModuleList(embedding_modules)
        # The row-wise tables of each collection and the output_dist fields
        # apply_dmp gave them (hier_switch.py), until the first training
        # forward checks the path they ask for.
        self.output_dist_to_check: List[Tuple[List[str], Dict[str, Any]]] = []

    def forward(self, kjt: KeyedJaggedTensor) -> torch.Tensor:
        outputs = [
            embedding_module(kjt).wait() for embedding_module in self.embedding_modules
        ]
        if self.training and self.output_dist_to_check:
            for tables, options in self.output_dist_to_check:
                hier_switch.check_path(self, options, tables=tables)
            self.output_dist_to_check = []
        embeddings = []
        for output in outputs:
            if isinstance(output, KeyedTensor):
                embeddings.extend(output.to_dict().values())
            else:
                embeddings.extend(embedding.values() for embedding in output.values())
        return torch.cat(embeddings, dim=0)


def apply_dmp(
    model: torch.nn.Module,
    optimizer_kwargs: Dict[str, Any],
    device: torch.device,
    score_strategy: ScoreStrategy = DynamicEmbScoreStrategy.LFU,
    dist_type: str = "roundrobin",
    use_index_dedup: bool = False,
    caching: bool = False,
    cache_capacity_ratio: float = 0.5,
    admit_strategy: AdmissionStrategy = None,
    global_hbm_budget_scale: float = 1.0,
    table_option_overrides: Optional[Dict[str, Dict[str, Any]]] = None,
    data_parallel_table_names: Sequence[str] = (),
    is_pooled: bool = False,
):
    """``table_option_overrides`` maps a table name to ``DynamicEmbTableOptions``
    fields that replace the ones every table otherwise shares, for a collection
    whose tables are not configured alike."""
    collection_configs = [
        m.embedding_bag_configs() if is_pooled else m.embedding_configs()
        for m in model.embedding_modules
    ]
    eb_configs = [config for configs in collection_configs for config in configs]

    world_size = dist.get_world_size()
    # The row-wise tables of a collection are one sharding, so they get the
    # same output_dist fields (hier_switch.py), from the options below and
    # each table's overrides. The output is fp32 (fused_params below).
    overrides = table_option_overrides or {}
    collection_output_dist: List[Tuple[List[str], Dict[str, Any]]] = []
    for configs in collection_configs:
        if is_pooled and not use_index_dedup:
            continue  # Owner pooling uses the TorchRec output dist.
        row_wise = [c for c in configs if c.name not in data_parallel_table_names]
        if not row_wise:
            continue
        table_overrides = [overrides.get(c.name, {}) for c in row_wise]
        fields = hier_switch.options(
            world_size=world_size,
            row_bytes=4 * row_wise[0].embedding_dim,
            dist_types=[
                table_override.get("dist_type", dist_type)
                for table_override in table_overrides
            ],
            score_strategies=[
                table_override.get("score_strategy", score_strategy)
                for table_override in table_overrides
            ],
        )
        collection_output_dist.append(([c.name for c in row_wise], fields))
    table_output_dist = {
        name: fields for names, fields in collection_output_dist for name in names
    }
    dynamicemb_options_dict: Dict[str, DynamicEmbTableOptions] = {}
    for eb_config in eb_configs:
        emb_opt_type = (
            optimizer_kwargs.get("optimizer") if optimizer_kwargs else None
        ) or EmbOptimType.SGD

        value_bytes = get_table_value_bytes(
            eb_config,
            emb_opt_type,
            world_size,
            table_bucket_capacity(dist_type),
        )
        if caching:
            global_hbm = int(value_bytes * cache_capacity_ratio)
        else:
            global_hbm = int(value_bytes * global_hbm_budget_scale)

        option_kwargs = dict(
            global_hbm_for_values=global_hbm,
            score_strategy=score_strategy,
            dist_type=dist_type,
            initializer_args=DynamicEmbInitializerArgs(
                mode=DynamicEmbInitializerMode.CONSTANT,
                value=TABLE_INITIALIZER_VALUE,
            ),
            bucket_capacity=table_bucket_capacity(
                dist_type
            ),  # keep same to the bucket capacity from get_table_value_bytes
            caching=caching,
            admit_strategy=admit_strategy,
            **table_output_dist.get(eb_config.name, {}),
        )
        option_kwargs.update((table_option_overrides or {}).get(eb_config.name, {}))
        dynamicemb_options_dict[eb_config.name] = DynamicEmbTableOptions(
            **option_kwargs
        )
    planner = get_planner(
        eb_configs,
        set(data_parallel_table_names),
        dynamicemb_options_dict,
        device,
    )

    fused_params = {}
    fused_params["output_dtype"] = SparseType.FP32
    fused_params.update(optimizer_kwargs)

    sharder_cls = (
        DynamicEmbeddingBagCollectionSharder
        if is_pooled
        else DynamicEmbeddingCollectionSharder
    )
    sharder = sharder_cls(
        fused_params=fused_params,
        use_index_dedup=use_index_dedup,
    )
    plan = planner.collective_plan(model, [sharder], dist.GroupMember.WORLD)

    # Same usage of TorchREC
    dmp = DistributedModelParallel(
        module=model,
        device=device,
        # pyre-ignore
        sharders=[sharder],
        plan=plan,
    )
    model.output_dist_to_check = [
        (names, fields) for names, fields in collection_output_dist if fields
    ]
    hier_switch.track(dmp, *(fields for _, fields in collection_output_dist))
    return dmp


def table_bucket_capacity(dist_type: str) -> int:
    """The bucket capacity these tests give a table: one bucket per shard
    (``MAX_BUCKET_CAPACITY``), except under ``hash_bucket``, which exists for the
    global bucket layout of a table of ordinary buckets. With one bucket per shard
    its global capacity is ``world_size * shard rows`` and changes with the
    fan-out, so a checkpoint would never be reloaded under the layout it was
    written with."""
    if dist_type == "hash_bucket":
        return DEFAULT_BUCKET_CAPACITY
    return MAX_BUCKET_CAPACITY


def create_model(
    num_embedding_collections: int,
    num_embeddings: List[int],
    embedding_dim: int,
    optimizer_kwargs: Dict[str, Any],
    score_strategy: ScoreStrategy = DynamicEmbScoreStrategy.LFU,
    dist_type: str = "roundrobin",
    use_index_dedup: bool = False,
    caching: bool = False,
    cache_capacity_ratio: float = 0.5,
    admit_strategy: AdmissionStrategy = None,
    global_hbm_budget_scale: float = 1.0,
    table_option_overrides: Optional[Dict[str, Dict[str, Any]]] = None,
    data_parallel_table: bool = False,
    is_pooled: bool = False,
):
    config_cls = EmbeddingBagConfig if is_pooled else EmbeddingConfig
    collection_cls = EmbeddingBagCollection if is_pooled else EmbeddingCollection
    ebc_list = []
    data_parallel_table_names = []
    for embedding_collection_id in range(num_embedding_collections):
        eb_configs = []
        if data_parallel_table:
            # A TorchRec table sharded data parallel, declared first. The
            # collection then has two shardings, and this one comes first.
            feature_name, table_name = data_parallel_idx_to_name(
                embedding_collection_id
            )
            eb_configs.append(
                config_cls(
                    name=table_name,
                    embedding_dim=embedding_dim,
                    num_embeddings=100,
                    feature_names=[feature_name],
                    data_type=DataType.FP32,
                )
            )
            data_parallel_table_names.append(table_name)
        for embedding_id, num_embedding in enumerate(num_embeddings):
            feature_name, embedding_name = idx_to_name(
                embedding_collection_id, embedding_id
            )
            eb_configs.append(
                config_cls(
                    name=embedding_name,
                    embedding_dim=embedding_dim,
                    num_embeddings=num_embedding,
                    feature_names=[feature_name],
                    data_type=DataType.FP32,
                )
            )
        ebc_list.append(
            collection_cls(
                device=torch.device("meta"),
                tables=eb_configs,
            )
        )
    model = TestModel(
        embedding_modules=ebc_list,
    )

    model = apply_dmp(
        model,
        optimizer_kwargs,
        torch.device(f"cuda:{torch.cuda.current_device()}"),
        score_strategy=score_strategy,
        dist_type=dist_type,
        use_index_dedup=use_index_dedup,
        caching=caching,
        cache_capacity_ratio=cache_capacity_ratio,
        admit_strategy=admit_strategy,
        global_hbm_budget_scale=global_hbm_budget_scale,
        table_option_overrides=table_option_overrides,
        data_parallel_table_names=data_parallel_table_names,
        is_pooled=is_pooled,
    )
    return model


def check_counter_table_checkpoint(x, y):
    device = torch.device(f"cuda:{torch.cuda.current_device()}")
    tables_x = get_dynamic_emb_module(x)
    tables_y = get_dynamic_emb_module(y)
    assert len(tables_x) == len(tables_y)

    for table_x, table_y in zip(tables_x, tables_y):
        cnt_x = table_x._admission_counter
        cnt_y = table_y._admission_counter
        if cnt_x is None:
            assert cnt_y is None
            continue
        assert cnt_x.table_.size() == cnt_y.table_.size()

        freq_name = cnt_x.score_name_
        for table_id in range(len(table_x._table_names)):
            for keys, named_scores, _ in cnt_x.table_._batched_export_keys_scores(
                [freq_name], device, table_id
            ):
                if keys.numel() == 0:
                    continue
                frequencies = named_scores[freq_name]

                lookup_table_ids = torch.full(
                    (keys.numel(),), table_id, dtype=torch.int64, device=device
                )
                score_arg_lookup = ScoreArg(
                    name=freq_name,
                    value=torch.zeros_like(frequencies),
                    policy=ScorePolicy.CONST,
                )
                score_out, founds, _ = cnt_y.table_.lookup(
                    keys, lookup_table_ids, score_arg_lookup
                )
                assert founds.all(), (
                    f"counter keys missing from loaded table_id={table_id}: "
                    f"{keys[~founds].tolist()}"
                )
                assert torch.equal(
                    frequencies, score_out
                ), f"counter frequency mismatch for table_id={table_id}"


def owns_key(
    key: int,
    rank: int,
    world_size: int,
    dist_type: str,
    num_embeddings: Optional[int] = None,
) -> bool:
    """Whether *rank* is the one holding *key*, under the rule the model uses.

    The question `dynamicemb.key_ownership` answers for tensors, asked one
    scalar at a time because the checks below walk the input KJTs in Python.

    This used to be spelled `key % world_size == rank` inline, which is the
    roundrobin rule written out by hand -- right for the default, wrong for
    hash_roundrobin, and invisible either way at world_size 1, where the only
    rank owns everything. The hash_roundrobin coverage ran at one rank.

    A key from an int32 KJT arrives as a Python int with its sign, so it is read
    as the int64 key a table stores.

    hash_bucket routes by the table's global bucket layout, so it needs the
    table's size: its whole-table capacity and the rows one shard holds follow from
    ``num_embeddings`` and the bucket capacity the tests give it
    (``table_bucket_capacity``), as the planner derives them.
    """
    if world_size <= 1:
        return True
    if dist_type == "hash_roundrobin":
        return int(murmur3_fmix64(key)) % world_size == rank
    if dist_type == "hash_bucket":
        if num_embeddings is None:
            raise ValueError("owns_key: hash_bucket needs the table's num_embeddings")
        bucket_capacity = table_bucket_capacity(dist_type)
        global_capacity = get_global_table_capacity(
            EmbeddingConfig(
                name="owns_key",
                embedding_dim=1,
                num_embeddings=num_embeddings,
                feature_names=["owns_key"],
            ),
            bucket_capacity,
        )
        shard_capacity = hashed_shard_capacity(
            global_capacity, bucket_capacity, world_size
        )
        h = int(murmur3_fmix64(key)) & ((1 << 63) - 1)
        return (h % global_capacity) // shard_capacity == rank
    return (int(key) & 0xFFFFFFFFFFFFFFFF) % world_size == rank


def assert_dist_type_path(model: nn.Module, expected_dist_type: str) -> None:
    seen_sharding = False
    seen_input_dist = False

    for _, _, sharded_module in find_sharded_modules(model):
        shardings = (
            sharded_module._embedding_shardings
            if hasattr(sharded_module, "_embedding_shardings")
            else sharded_module._sharding_type_to_sharding.values()
        )
        for sharding in shardings:
            if hasattr(sharding, "_dist_type_per_feature"):
                assert set(sharding._dist_type_per_feature.values()) == {
                    expected_dist_type
                }
                seen_sharding = True

        for input_dist in getattr(sharded_module, "_input_dists", []):
            codes = getattr(input_dist, "_dist_type_tensor", None)
            if codes is not None:
                # The distributor holds the rule as the kernel's int32 codes,
                # resolved once at construction; go through the same function
                # rather than restating the mapping here.
                expected_code = int(dist_type_codes([expected_dist_type])[0])
                assert set(codes.tolist()) == {expected_code}
                # hash_bucket carries its parameters next to the codes:
                # every feature a positive whole-table and shard capacity.
                global_caps = input_dist._global_capacity_tensor.tolist()
                shard_caps = input_dist._shard_capacity_tensor.tolist()
                assert len(global_caps) == len(shard_caps) == codes.numel()
                if expected_dist_type == "hash_bucket":
                    assert all(c > 0 for c in global_caps), global_caps
                    assert all(c > 0 for c in shard_caps), shard_caps
                seen_input_dist = True

    assert seen_sharding, "Did not find any DynamicEmb sharding carrying dist_type."
    assert seen_input_dist, "Did not find any input_dist carrying dist_type."


@click.command()
@click.option("--num-embedding-collections", type=int, required=True)
@click.option("--num-embeddings", type=str, required=True)
@click.option("--multi-hot-sizes", type=str, required=True)
@click.option("--embedding-dim", type=int, required=True)
@click.option("--save-path", type=str, required=True)
@click.option(
    "--optimizer-type",
    type=click.Choice(["sgd", "adam", "adagrad", "rowwise_adagrad"]),
    required=True,
)
@click.option("--mode", type=click.Choice(["load", "dump"]), required=True)
@click.option(
    "--score-strategy",
    type=click.Choice(["timestamp", "step", "lfu"]),
    required=True,
)
@click.option(
    "--dist-type",
    type=click.Choice(["continuous", "roundrobin", "hash_roundrobin", "hash_bucket"]),
    default="roundrobin",
    show_default=True,
)
@click.option(
    "--key-dtype",
    type=click.Choice(["int64", "int32"]),
    default="int64",
    show_default=True,
)
@click.option(
    "--batch-size",
    type=int,
    default=128,
    show_default=True,
    help="A multiple of the world size: each rank feeds an equal share of it.",
)
@click.option("--optim", type=bool, required=True)
@click.option("--counter", type=bool, required=True)
@click.option(
    "--pooled",
    is_flag=True,
    help="Train and checkpoint pooled embeddings with index dedup.",
)
@click.option("--table-scope", type=str, default="", show_default=True)
def test_model_load_dump(
    pooled: bool,
    num_embedding_collections: int,
    num_embeddings: str,
    multi_hot_sizes: str,
    embedding_dim: int,
    optimizer_type: str,
    score_strategy: str,
    dist_type: str,
    key_dtype: str,
    mode: str,
    save_path: str,
    optim: bool,
    counter: bool,
    table_scope: str,
    batch_size: int = 128,
    num_iterations: int = 10,
):
    global TABLE_SCOPE
    TABLE_SCOPE = table_scope
    rank = dist.get_rank()  # the owner rank of owns_key, across nodes too
    world_size = int(os.environ["WORLD_SIZE"])

    num_embeddings = [int(v) for v in num_embeddings.split(",")]
    multi_hot_sizes = [int(v) for v in multi_hot_sizes.split(",")]

    for num_embedding, multi_hot_size in zip(num_embeddings, multi_hot_sizes):
        if batch_size * num_iterations * multi_hot_size > num_embedding:
            raise ValueError(
                "batch_size * num_iterations * multi_hot_size > num_embedding, this may lead to eviction of dynamicemb and cause test fail"
            )
    if batch_size % world_size != 0:
        raise ValueError(
            f"batch_size {batch_size} is not a multiple of the world size "
            f"{world_size}, so some samples would reach no rank"
        )

    optimizer_kwargs = get_optimizer_kwargs(optimizer_type)
    score_strategy_ = get_score_strategy(score_strategy)

    ref_model = create_model(
        num_embedding_collections=num_embedding_collections,
        num_embeddings=num_embeddings,
        embedding_dim=embedding_dim,
        optimizer_kwargs=optimizer_kwargs,
        score_strategy=score_strategy_,
        is_pooled=pooled,
        use_index_dedup=pooled,
        dist_type=dist_type,
        admit_strategy=FrequencyAdmissionStrategy(
            threshold=2 if counter else 1,
            counter=KVCounter(ADMISSION_COUNTER_CAPACITY),
        ),
    )

    assert_get_dynamic_emb_module_finds_submodules(ref_model)

    expect_scores_collection: Dict[str, Dict[int, int]] = {}
    kjts, feature_names, all_kjts = generate_sparse_feature(
        num_embedding_collections=num_embedding_collections,
        num_embeddings=num_embeddings,
        multi_hot_sizes=multi_hot_sizes,
        rank=dist.get_rank(),
        world_size=dist.get_world_size(),
        batch_size=batch_size,
        num_iterations=num_iterations,
        score_strategy=score_strategy,
        scores_collection=expect_scores_collection,
        key_dtype=getattr(torch, key_dtype),
    )

    asserted_ref_dist_type = False
    for kjt in kjts:
        ret = ref_model(kjt)
        if not asserted_ref_dist_type:
            assert_dist_type_path(ref_model, dist_type)
            asserted_ref_dist_type = True
        loss = (
            ret.sum() * dist.get_world_size()
        )  # scale the loss by world size to make the gradients consistent between different gpu settings
        loss.backward()

    if mode == "dump":
        shutil.rmtree(save_path, ignore_errors=True)
        dist.barrier()
        DynamicEmbDump(save_path, ref_model, optim=optim, counter=counter)

    if mode == "load":
        model = create_model(
            num_embedding_collections=num_embedding_collections,
            num_embeddings=num_embeddings,
            embedding_dim=embedding_dim,
            optimizer_kwargs=optimizer_kwargs,
            score_strategy=score_strategy_,
            is_pooled=pooled,
            use_index_dedup=pooled,
            dist_type=dist_type,
            admit_strategy=FrequencyAdmissionStrategy(
                threshold=2 if counter else 1,
                counter=KVCounter(ADMISSION_COUNTER_CAPACITY),
            ),
        )

        DynamicEmbLoad(save_path, model, optim=optim, counter=counter)

        if counter:
            check_counter_table_checkpoint(model, ref_model)

        table_name_to_key_score_dict = {}
        table_name_to_visited_key_dict = {}
        for _, _, sharded_module in find_sharded_modules(model):
            dynamic_emb_modules = get_dynamic_emb_module(sharded_module)
            for dynamic_emb_module in dynamic_emb_modules:
                storage = dynamic_emb_module.tables
                counter = dynamic_emb_module._admission_counter
                for table_idx, table_name in enumerate(dynamic_emb_module.table_names):
                    key_to_score = {}
                    visited_keys = set({})
                    for batched_key, _, _, batched_score in storage.export_keys_values(
                        torch.device("cpu"), table_id=table_idx
                    ):
                        for key, score in zip(
                            batched_key.tolist(), batched_score.tolist()
                        ):
                            key_to_score[key] = score

                    for (
                        keys,
                        named_scores,
                        _,
                    ) in counter.table_._batched_export_keys_scores(
                        counter.table_.score_names_,
                        torch.device("cpu"),
                        table_id=table_idx,
                    ):
                        if keys.numel() == 0:
                            continue
                        for key in keys.tolist():
                            visited_keys.add(key)

                    table_name_to_key_score_dict[table_name] = key_to_score
                    table_name_to_visited_key_dict[table_name] = visited_keys

        for embedding_collection_idx, embedding_idx in product(
            range(num_embedding_collections), range(len(num_embeddings))
        ):
            feature_name, table_name = idx_to_name(
                embedding_collection_idx, embedding_idx
            )
            key_to_score_dict = table_name_to_key_score_dict[table_name].copy()
            expect_scores = expect_scores_collection[table_name]
            visited_keys = table_name_to_visited_key_dict[table_name]

            if pooled:
                # A roundtrip of empty shards would skip the optimizer check.
                loaded = torch.tensor(len(key_to_score_dict), device="cuda")
                dist.all_reduce(loaded)
                assert loaded.item() > 0, f"No rows restored for {table_name}"

            if score_strategy == "lfu":
                for kjt in reversed(all_kjts):
                    keys = kjt[feature_name].values().tolist()
                    for key in keys:
                        if (
                            owns_key(
                                key,
                                rank,
                                world_size,
                                dist_type,
                                num_embeddings[embedding_idx],
                            )
                            and key not in visited_keys
                        ):
                            assert (
                                key in key_to_score_dict
                            ), f"Key {key} must exist in table of rank {rank}."
                            assert (
                                key_to_score_dict[key] == expect_scores[key]
                            ), f"Expect {key_to_score_dict[key]} = {expect_scores[key]}"
            # The idea is that the score of a newer key is greater than that of an older key. Therefore, I iterate through the input in reverse order and track the minimum score encountered. For each batch, the score should be lower than the minimum score from the previous batch. To avoid issues caused by duplicate keys, every time I access a key, I set its score to -inf. This ensures that if that key appears again, its score will be sufficiently small to remain below the minimum score.
            elif score_strategy == "timestamp" or score_strategy == "step":
                min_score = float("inf")
                lasted_min_score = float("inf")
                for kjt in reversed(all_kjts):
                    keys = kjt[feature_name].values().tolist()
                    for key in keys:
                        if (
                            owns_key(
                                key,
                                rank,
                                world_size,
                                dist_type,
                                num_embeddings[embedding_idx],
                            )
                            and key not in visited_keys
                        ):
                            assert (
                                key in key_to_score_dict
                            ), f"Key {key} must exist in table of rank {rank}."
                        else:
                            continue

                        assert (
                            key_to_score_dict[key] <= min_score
                        ), f"key {key} score {key_to_score_dict[key]} should be < min_score {min_score}"
                        lasted_min_score = min(lasted_min_score, key_to_score_dict[key])
                        visited_keys.add(key)

                    min_score = lasted_min_score
                    lasted_min_score = min_score

            else:
                raise RuntimeError("Not supported score strategy.")

        if optim:
            for kjt in kjts:
                ret = model(kjt)
                ret.sum().backward()
                ref_ret = ref_model(kjt)
                ref_ret.sum().backward()

        ref_model = ref_model.eval()
        model = model.eval()

        with torch.inference_mode():
            asserted_loaded_dist_type = False
            for kjt in kjts:
                ret = model(kjt)
                if not asserted_loaded_dist_type:
                    assert_dist_type_path(model, dist_type)
                    asserted_loaded_dist_type = True
                ref_ret = ref_model(kjt)
                assert torch.allclose(ret, ref_ret)

    hier_switch.release()


if __name__ == "__main__":
    LOCAL_RANK = int(os.environ.get("LOCAL_RANK", 0))
    torch.cuda.set_device(LOCAL_RANK)

    dist.init_process_group(backend="nccl")
    test_model_load_dump()
    dist.destroy_process_group()
