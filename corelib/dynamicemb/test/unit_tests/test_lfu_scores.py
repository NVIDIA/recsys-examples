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
from collections import defaultdict
from typing import Dict, List, Optional, Tuple

import click
import hier_switch
import torch
import torch.distributed as dist
import torch.nn as nn
from dynamicemb import DynamicEmbScoreStrategy
from dynamicemb.dump_load import find_sharded_modules, get_dynamic_emb_module
from test_embedding_dump_load import (
    assert_batched_dynamicemb_storage_class,
    create_model,
    data_parallel_idx_to_name,
    get_optimizer_kwargs,
    idx_to_name,
)
from torchrec.sparse.jagged_tensor import KeyedJaggedTensor


def generate_deterministic_sparse_features_with_frequency_tracking(
    num_embedding_collections: int,
    num_embeddings: List[int],
    multi_hot_sizes: List[int],
    rank: int,
    world_size: int,
    batch_size: int,
    num_iterations: int,
    empty_rank_iteration: Optional[int] = None,
    data_parallel_table: bool = False,
    seed: int = 42,
    caching: bool = False,
    key_dtype: torch.dtype = torch.int64,
) -> Tuple[List[KeyedJaggedTensor], Dict[str, Dict[int, int]]]:
    """
    Generate deterministic sparse features and track frequency for each embedding table.

    Args:
        empty_rank_iteration: At this iteration rank 0 has no keys
        data_parallel_table: Add keys for the data-parallel table, none on rank 0
        caching: If True, generate more unique keys to trigger cache eviction
        key_dtype: dtype of the KJT keys

    Returns:
        kjts: List of KeyedJaggedTensor for each iteration
        table_frequency_counters: Dict mapping table_name -> {key: frequency}
    """
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    batch_size_per_rank = batch_size // world_size
    kjts = []
    table_frequency_counters = {}

    # Initialize frequency counters for each table
    for embedding_collection_id in range(num_embedding_collections):
        for embedding_id, num_embedding in enumerate(num_embeddings):
            _, embedding_name = idx_to_name(embedding_collection_id, embedding_id)
            table_frequency_counters[embedding_name] = defaultdict(int)

    for iteration in range(num_iterations):
        cur_indices = []
        cur_lengths = []
        keys = []

        for embedding_collection_id in range(num_embedding_collections):
            if data_parallel_table:
                # One key per sample, none on rank 0.
                feature_name, _ = data_parallel_idx_to_name(embedding_collection_id)
                for _ in range(batch_size_per_rank):
                    indices = [] if rank == 0 else [0]
                    cur_indices.extend(indices)
                    cur_lengths.append(len(indices))
                keys.append(feature_name)

            for embedding_id, num_embedding in enumerate(num_embeddings):
                feature_name, embedding_name = idx_to_name(
                    embedding_collection_id, embedding_id
                )

                for sample_id in range(batch_size):
                    hotness = random.randint(
                        1, multi_hot_sizes[embedding_collection_id]
                    )
                    if caching:
                        # In caching mode, use wider range to trigger eviction
                        # Use 80% of num_embedding to generate enough unique keys
                        max_key = int(num_embedding * 0.8) - 1
                    else:
                        # In storage-only mode, limit to 100 keys for more duplicates
                        max_key = min(num_embedding - 1, 100)
                    indices = [random.randint(0, max_key) for _ in range(hotness)]
                    sample_rank = sample_id // batch_size_per_rank
                    if iteration == empty_rank_iteration and sample_rank == 0:
                        indices = []
                    # Track frequency for all generated indices
                    for idx in indices:
                        table_frequency_counters[embedding_name][idx] += 1

                    if sample_rank == rank:
                        cur_indices.extend(indices)
                        cur_lengths.append(len(indices))

                keys.append(feature_name)

        kjts.append(
            KeyedJaggedTensor.from_lengths_sync(
                keys=keys,
                values=torch.tensor(cur_indices, dtype=key_dtype).cuda(),
                lengths=torch.tensor(cur_lengths, dtype=torch.int64).cuda(),
            )
        )

    # Convert defaultdicts to regular dicts
    for table_name in table_frequency_counters:
        table_frequency_counters[table_name] = dict(
            table_frequency_counters[table_name]
        )

    return kjts, table_frequency_counters


def local_DynamicEmbDump(
    model: nn.Module,
    table_names: Optional[Dict[str, List[str]]] = None,
    optim: Optional[bool] = False,
    pg: Optional[dist.ProcessGroup] = None,
) -> Dict[str, Dict[int, int]]:
    """
    Load scores from dynamic embedding tables directly (without disk I/O).

    Returns:
        Dict[table_name, Dict[key, score]]: Scores organized by table name
    """

    if torch.cuda.is_available():
        torch.cuda.synchronize()
    dist.barrier(group=pg, device_ids=[torch.cuda.current_device()])
    device = torch.device(f"cuda:{torch.cuda.current_device()}")

    batch_size = 65536

    all_table_scores = {}

    for _, collection_name, sharded_module in find_sharded_modules(model, ""):
        dynamic_emb_modules = get_dynamic_emb_module(sharded_module)

        for dynamic_emb_module in dynamic_emb_modules:
            dynamic_emb_module.flush()
            storage = dynamic_emb_module.tables

            for table_idx, table_name in enumerate(dynamic_emb_module.table_names):
                if table_names is not None and table_name not in set(
                    table_names[collection_name]
                ):
                    continue

                table_key_scores = {}

                for keys, _, _, scores in storage.export_keys_values(
                    device, batch_size, table_id=table_idx
                ):
                    # For the compound (TIMESTAMP, LFU) score strategy each key
                    # exports two score words [timestamp, frequency]; the frequency
                    # is the reduction (last) word. Plain LFU exports a single
                    # frequency word.
                    if scores.dim() == 2:
                        scores = scores[:, -1]
                    for key, score in zip(keys, scores):
                        table_key_scores[int(key)] = int(score)

                all_table_scores[table_name] = table_key_scores

    if torch.cuda.is_available():
        torch.cuda.synchronize()

    dist.barrier(group=pg, device_ids=[torch.cuda.current_device()])

    return all_table_scores


def validate_lfu_scores(
    expected_frequencies: Dict[str, Dict[int, int]],
    actual_scores: Dict[str, Dict[int, int]],
    tolerance: float = 0.0,
):
    """
    Validate that actual scores match expected frequencies for LFU strategy.

    Returns:
        (is_valid, error_message)
    """
    for table_name in expected_frequencies:
        if table_name not in actual_scores:
            assert (
                table_name in actual_scores
            ), f"Table {table_name} missing from actual scores"

        expected = expected_frequencies[table_name]
        actual = actual_scores[table_name]

        for key in actual.keys():
            exp_freq = expected[key]
            act_score = actual[key]
            assert (
                exp_freq == act_score
            ), f"Table {table_name}, Key {key}: Expected frequency: {exp_freq}, Actual score: {act_score}"


@click.command()
@click.option("--num-embedding-collections", type=int, default=1)
@click.option("--num-embeddings", type=str, default="1000")
@click.option("--multi-hot-sizes", type=str, default="3")
@click.option("--embedding-dim", type=int, default=16)
@click.option(
    "--optimizer-type",
    type=click.Choice(["sgd", "adam", "adagrad", "rowwise_adagrad"]),
    default="sgd",
)
@click.option("--batch-size", type=int, default=16)
@click.option("--num-iterations", type=int, default=3)
@click.option("--tolerance", type=float, default=0.0)
@click.option("--caching", is_flag=True, help="Enable cache + storage architecture")
@click.option(
    "--cache-capacity-ratio",
    type=float,
    default=0.5,
    help="Cache capacity as ratio of storage capacity (only used when --caching is enabled)",
)
@click.option(
    "--use-index-dedup/--no-use-index-dedup",
    default=True,
    help="Enable/disable index deduplication",
)
@click.option(
    "--empty-rank-iteration",
    type=int,
    default=None,
    help="At this iteration rank 0 has no keys.",
)
@click.option(
    "--data-parallel-table",
    is_flag=True,
    help=(
        "Give each collection a data-parallel TorchRec table, declared first, "
        "with no keys on rank 0."
    ),
)
@click.option(
    "--global-hbm-budget-scale",
    type=float,
    default=1.0,
    help=(
        "Scale DynamicEmb HBM byte budget vs full table. Values < 1.0 force "
        "HybridStorage and prefetch the generic prefetch path (_generic_forward_path)."
    ),
)
@click.option(
    "--lru-lfu",
    is_flag=True,
    help=(
        "Use the compound (TIMESTAMP, LFU) score strategy (the LruLfu policy): LFU "
        "tables also carry a timestamp column (physical word 0 = timestamp, word 1 = "
        "frequency). The frequency (word 1) must still equal the true access count -- "
        "this reuses the same validation to prove the extra timestamp word does not "
        "corrupt LFU semantics. Not supported with caching/HybridStorage (multi-word "
        "checkpoints are a follow-up)."
    ),
)
@click.option(
    "--mixed-score-strategies",
    is_flag=True,
    help=(
        "Give every table of even index within a collection TIMESTAMP instead of "
        "LFU, so one collection holds both -- with the first table not LFU and "
        "LFU tables after a non-LFU one. Each table's frequencies must still be "
        "gathered or left alone according to its own strategy, not the first "
        "table's; only the LFU tables are validated."
    ),
)
@click.option(
    "--key-dtype",
    type=click.Choice(["int64", "int32"]),
    default="int64",
    help="dtype of the KJT keys.",
)
@click.option(
    "--pooled", "is_pooled", is_flag=True, help="Use SUM-pooled embedding bags."
)
def test_lfu_score_validation(
    is_pooled: bool,
    num_embedding_collections: int,
    num_embeddings: str,
    multi_hot_sizes: str,
    embedding_dim: int,
    optimizer_type: str,
    batch_size: int,
    num_iterations: int,
    tolerance: float,
    caching: bool,
    cache_capacity_ratio: float,
    use_index_dedup: bool,
    empty_rank_iteration: Optional[int],
    data_parallel_table: bool,
    global_hbm_budget_scale: float,
    lru_lfu: bool,
    mixed_score_strategies: bool,
    key_dtype: str,
):
    """Test LFU score correctness by comparing with naive frequency counting.

    This test supports:
    - Storage-only (default): HBM-only storage when budget fits (HBM_DIRECT path)
    - the generic prefetch path: --global-hbm-budget-scale < 1 → HybridStorage
    - Cache + Storage (--caching): LFU through cache to storage
    """

    num_embeddings = [int(v) for v in num_embeddings.split(",")]
    multi_hot_sizes = [int(v) for v in multi_hot_sizes.split(",")]

    if lru_lfu and (caching or global_hbm_budget_scale < 1.0):
        raise ValueError(
            "--lru-lfu is only supported for storage-only (HBM_DIRECT) LFU; "
            "caching / HybridStorage multi-word score layouts are a follow-up."
        )

    if mixed_score_strategies and len(num_embeddings) < 2:
        raise ValueError("--mixed-score-strategies needs at least two tables.")

    if not caching:
        for num_embedding, multi_hot_size in zip(num_embeddings, multi_hot_sizes):
            if batch_size * num_iterations * multi_hot_size > num_embedding:
                raise ValueError(
                    "batch_size * num_iterations * multi_hot_size > num_embedding, "
                    "this may lead to eviction of dynamicemb and cause test fail"
                )

    print(f"Configuration:")
    print(f"  - Embedding collections: {num_embedding_collections}")
    print(f"  - Num embeddings: {num_embeddings}")
    print(f"  - Multi-hot sizes: {multi_hot_sizes}")
    print(f"  - Embedding dim: {embedding_dim}")
    print(f"  - Optimizer: {optimizer_type}")
    print(f"  - Batch size: {batch_size}")
    print(f"  - Iterations: {num_iterations}")
    print(f"  - Empty rank iteration: {empty_rank_iteration}")
    print(f"  - Data-parallel table: {data_parallel_table}")
    print(f"  - Tolerance: {tolerance}")
    print(f"  - Use index dedup: {use_index_dedup}")
    print(f"  - Key dtype: {key_dtype}")
    if caching:
        print(f"  - Caching: ENABLED ✓")
        print(f"  - Cache capacity ratio: {cache_capacity_ratio}")
    else:
        print(f"  - Caching: DISABLED")
    print(f"  - Global HBM budget scale: {global_hbm_budget_scale}")
    print(f"  - compound (TIMESTAMP, LFU) score: {lru_lfu} (LruLfu 2-word score)")
    print(f"  - Mixed score strategies: {mixed_score_strategies}")
    if not caching and global_hbm_budget_scale < 1.0:
        print(f"  - Storage path: expect HybridStorage (the generic prefetch path)")

    # Create model. When --lru-lfu is set, use the compound (TIMESTAMP, LFU) score
    # strategy so LFU tables also carry a timestamp column; eviction is still driven
    # by the LFU frequency, so the same validation applies.
    optimizer_kwargs = get_optimizer_kwargs(optimizer_type)
    score_strategy = (
        (DynamicEmbScoreStrategy.TIMESTAMP, DynamicEmbScoreStrategy.LFU)
        if lru_lfu
        else DynamicEmbScoreStrategy.LFU
    )
    # Even-indexed tables are TIMESTAMP, the rest keep the strategy above.
    table_option_overrides = {}
    lfu_tables = set()
    for collection_id in range(num_embedding_collections):
        for embedding_id in range(len(num_embeddings)):
            _, table_name = idx_to_name(collection_id, embedding_id)
            if mixed_score_strategies and embedding_id % 2 == 0:
                table_option_overrides[table_name] = {
                    "score_strategy": DynamicEmbScoreStrategy.TIMESTAMP
                }
            else:
                lfu_tables.add(table_name)
    model = create_model(
        num_embedding_collections=num_embedding_collections,
        num_embeddings=num_embeddings,
        embedding_dim=embedding_dim,
        optimizer_kwargs=optimizer_kwargs,
        score_strategy=score_strategy,
        use_index_dedup=use_index_dedup,
        is_pooled=is_pooled,
        caching=caching,
        cache_capacity_ratio=cache_capacity_ratio if caching else 0.1,
        global_hbm_budget_scale=global_hbm_budget_scale,
        table_option_overrides=table_option_overrides,
        data_parallel_table=data_parallel_table,
    )
    assert_batched_dynamicemb_storage_class(
        model,
        caching=caching,
        global_hbm_budget_scale=global_hbm_budget_scale,
    )
    if dist.get_rank() == 0:
        for _, _, sm in find_sharded_modules(model, ""):
            for emb in get_dynamic_emb_module(sm):
                print(f"  - Storage class: {type(emb.tables).__name__}")

    # Generate features with frequency tracking
    (
        kjts,
        expected_frequencies,
    ) = generate_deterministic_sparse_features_with_frequency_tracking(
        num_embedding_collections=num_embedding_collections,
        num_embeddings=num_embeddings,
        multi_hot_sizes=multi_hot_sizes,
        rank=dist.get_rank(),
        world_size=dist.get_world_size(),
        batch_size=batch_size,
        num_iterations=num_iterations,
        empty_rank_iteration=empty_rank_iteration,
        data_parallel_table=data_parallel_table,
        caching=caching,
        key_dtype=getattr(torch, key_dtype),
    )

    # Run forward passes to populate frequency information
    if caching:
        print(f"\nRunning {num_iterations} iterations with cache enabled...")
    else:
        print(f"\nRunning {num_iterations} iterations...")

    for iteration, kjt in enumerate(kjts):
        ret = model(kjt)
        torch.cuda.synchronize()
        loss = ret.sum() * dist.get_world_size()
        loss.backward()
        torch.cuda.synchronize()

    # Extract actual scores
    actual_scores = local_DynamicEmbDump(model, optim=True)

    torch.cuda.synchronize()

    # Validate scores. Only LFU tables hold frequencies.
    assert lfu_tables, "no LFU table to validate"
    for table_name in lfu_tables:
        assert table_name in actual_scores, f"Table {table_name} missing from scores"
    validate_lfu_scores(
        {name: expected_frequencies[name] for name in lfu_tables},
        actual_scores,
        tolerance,
    )
    hier_switch.release()


if __name__ == "__main__":
    LOCAL_RANK = int(os.environ.get("LOCAL_RANK", 0))
    torch.cuda.set_device(LOCAL_RANK)

    dist.init_process_group(backend="nccl")
    test_lfu_score_validation()
    dist.barrier()
    dist.destroy_process_group()
