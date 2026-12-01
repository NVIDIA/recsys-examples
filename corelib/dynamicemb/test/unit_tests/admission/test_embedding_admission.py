# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import os
import random
import sys
from collections import defaultdict
from typing import Dict, List, Optional, Set, Tuple

import click
import torch
import torch.distributed as dist
import torch.nn as nn
from dynamicemb.dump_load import find_sharded_modules, get_dynamic_emb_module
from dynamicemb.embedding_admission import FrequencyAdmissionStrategy, KVCounter
from dynamicemb.types import DynamicEmbInitializerArgs, DynamicEmbInitializerMode

# test_embedding_dump_load is the fixture module the tests in unit_tests share
# -- test_lfu_scores and test_hybrid_storage_export import it too -- so it stays
# a directory up and has to be put on the path from here.
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import hier_switch

# from dynamicemb.admission_strategy import FrequencyAdmissionStrategy
from test_embedding_dump_load import (
    ADMISSION_COUNTER_CAPACITY,
    TABLE_INITIALIZER_VALUE,
    assert_batched_dynamicemb_storage_class,
    create_model,
    get_optimizer_kwargs,
    get_score_strategy,
    idx_to_name,
    owns_key,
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
    seed: int = 42,
    caching: bool = False,
    key_dtype: torch.dtype = torch.int64,
) -> Tuple[
    List[KeyedJaggedTensor],
    Dict[str, Dict[int, int]],
    List[Dict[str, Dict[int, int]]],
]:
    """
    Generate deterministic sparse features and track frequency for each embedding table.

    Args:
        empty_rank_iteration: At this iteration rank 0 has no keys
        caching: If True, generate more unique keys to trigger cache eviction
        key_dtype: dtype of the KJT keys

    Returns:
        kjts: List of KeyedJaggedTensor for each iteration
        table_frequency_counters: Dict mapping table_name -> {key: frequency}
        iteration_frequencies: The same counts, one dict per iteration
    """
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    batch_size_per_rank = batch_size // world_size
    kjts = []
    table_frequency_counters = {}
    iteration_frequencies = []

    # Initialize frequency counters for each table
    for embedding_collection_id in range(num_embedding_collections):
        for embedding_id, num_embedding in enumerate(num_embeddings):
            _, embedding_name = idx_to_name(embedding_collection_id, embedding_id)
            table_frequency_counters[embedding_name] = defaultdict(int)

    for iteration in range(num_iterations):
        cur_indices = []
        cur_lengths = []
        keys = []
        this_iteration = defaultdict(lambda: defaultdict(int))

        for embedding_collection_id in range(num_embedding_collections):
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
                        this_iteration[embedding_name][idx] += 1

                    if sample_rank == rank:
                        cur_indices.extend(indices)
                        cur_lengths.append(len(indices))

                keys.append(feature_name)

        iteration_frequencies.append(
            {name: dict(counts) for name, counts in this_iteration.items()}
        )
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

    return kjts, table_frequency_counters, iteration_frequencies


def get_table_scores(
    model: nn.Module,
    table_names: Optional[Dict[str, List[str]]] = None,
    pg: Optional[dist.ProcessGroup] = None,
) -> Dict[str, Dict[int, int]]:
    """
    Get keys and their scores from dynamic embedding tables directly (without disk I/O).

    For the compound (TIMESTAMP, LFU) strategy a key exports two score words;
    the frequency is the last one, and that is the score returned.

    Returns:
        Dict[table_name, Dict[key, score]]: What each table stores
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

                table_scores = {}

                for keys, _, _, scores in storage.export_keys_values(
                    device, batch_size, table_id=table_idx
                ):
                    if scores.dim() == 2:
                        scores = scores[:, -1]
                    for key, score in zip(keys, scores):
                        table_scores[int(key)] = int(score)

                all_table_scores[table_name] = table_scores

    if torch.cuda.is_available():
        torch.cuda.synchronize()

    dist.barrier(group=pg, device_ids=[torch.cuda.current_device()])

    return all_table_scores


def validate_admission_keys(
    expected_frequencies: Dict[str, Dict[int, int]],
    actual_keys: Dict[str, Set[int]],
    threshold: int,
    dist_type: str,
):
    """
    Validate that exactly the keys with frequency >= threshold are stored in tables.

    In multi-GPU scenarios, keys are sharded across GPUs. Each rank validates the
    keys in its local tables, and that every key it owns with frequency >=
    threshold is among them.

    Args:
        expected_frequencies: Dict mapping table_name -> {key: frequency}
        actual_keys: Dict mapping table_name -> Set[key]
        threshold: Admission threshold
        dist_type: The rule that maps a key to the rank that owns it
    """
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    for table_name in expected_frequencies:
        if table_name not in actual_keys:
            raise AssertionError(f"Table {table_name} missing from actual keys")

        expected = expected_frequencies[table_name]
        actual = actual_keys[table_name]

        for key in actual:
            if key not in expected:
                raise AssertionError(
                    f"Table {table_name}, Key {key}: "
                    f"Found in table but not in expected frequencies (unexpected key)"
                )

            if expected[key] < threshold:
                raise AssertionError(
                    f"Table {table_name}, Key {key}: "
                    f"Admitted with frequency={expected[key]} < threshold={threshold} "
                    f"(should have been rejected)"
                )

        # And the other way round: every key this rank owns that reached the
        # threshold is admitted.
        expected_on_rank = {
            key
            for key, frequency in expected.items()
            if frequency >= threshold and owns_key(key, rank, world_size, dist_type)
        }
        not_admitted = sorted(expected_on_rank - actual)
        if not_admitted:
            examples = ", ".join(
                f"key {key} with frequency {expected[key]}" for key in not_admitted[:5]
            )
            raise AssertionError(
                f"Table {table_name}: {len(not_admitted)} keys reached "
                f"threshold={threshold} but were not admitted, e.g. {examples}"
            )

        # Count expected admitted/rejected for reporting
        expected_admitted_count = sum(
            1 for freq in expected.values() if freq >= threshold
        )
        expected_rejected_count = sum(
            1 for freq in expected.values() if freq < threshold
        )
        actual_admitted_count = len(actual)

        print(
            f"✓ Table {table_name}: "
            f"{actual_admitted_count} keys admitted on this rank "
            f"(global: {expected_admitted_count} expected admitted, "
            f"{expected_rejected_count} expected rejected), "
            f"threshold={threshold}"
        )


def expected_admitted_scores(
    iteration_frequencies: List[Dict[str, Dict[int, int]]],
    threshold: int,
) -> Dict[str, Dict[int, int]]:
    """
    The LFU score each key should hold after every iteration ran.

    A key waits in the counter until its occurrences reach the threshold. The
    iteration that admits it gives it a score: the whole count it waited with,
    that iteration's occurrences included. Every later occurrence adds one, like
    any LFU key.
    """
    expected: Dict[str, Dict[int, int]] = defaultdict(dict)
    waiting: Dict[str, Dict[int, int]] = defaultdict(lambda: defaultdict(int))
    for counts in iteration_frequencies:
        for table_name, table_counts in counts.items():
            scores = expected[table_name]
            for key, frequency in table_counts.items():
                if key in scores:
                    scores[key] += frequency
                    continue
                waiting[table_name][key] += frequency
                if waiting[table_name][key] >= threshold:
                    scores[key] = waiting[table_name][key]
    return dict(expected)


def validate_admitted_scores(
    expected: Dict[str, Dict[int, int]],
    actual: Dict[str, Dict[int, int]],
):
    """Validate that every key a table stores holds the score its history gives it."""
    for table_name, table_scores in actual.items():
        mismatched = [
            (key, score, expected[table_name][key])
            for key, score in table_scores.items()
            if score != expected[table_name][key]
        ]
        if mismatched:
            examples = ", ".join(
                f"key {key}: score {score}, expected {want}"
                for key, score, want in mismatched[:5]
            )
            raise AssertionError(
                f"Table {table_name}: {len(mismatched)} of {len(table_scores)} "
                f"admitted keys hold the wrong score, e.g. {examples}"
            )
        print(f"✓ Table {table_name}: {len(table_scores)} admitted keys' scores match")


def validate_non_admitted_embedding_values(
    output: torch.Tensor,
    expected_value: float,
    iteration: int,
    bag_lengths: Optional[torch.Tensor] = None,
):
    """
    Validate the embedding values a rejected key is looked up with.

    Under a threshold no key can reach, admission rejects every key, so the
    whole forward output comes from whichever initializer owns non-admitted
    rows -- the strategy's when it has one, the table's otherwise. Any other
    value means those rows were left uninitialized or the wrong initializer
    wrote them.

    Args:
        output: Forward output, one row per key or pooled bag.
        expected_value: The constant the owning initializer writes.
        iteration: Iteration index, for the failure message.
        bag_lengths: Feature-major bag lengths for SUM-pooled output.
    """
    expected = torch.full_like(output, expected_value)
    if bag_lengths is not None:
        expected *= bag_lengths.reshape(-1, 1)
    if torch.allclose(output, expected, rtol=0, atol=1e-6):
        return

    mismatched = ~torch.isclose(output, expected, rtol=0, atol=1e-6)
    num_mismatched = int(mismatched.sum())
    sample = output[mismatched][:8].tolist()
    raise AssertionError(
        f"Iteration {iteration}: {num_mismatched} of {output.numel()} values "
        f"do not match the initializer {expected_value} after lookup "
        f"(range [{float(output.min())}, {float(output.max())}], "
        f"first mismatches {sample})"
    )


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
@click.option("--threshold", type=int, default=5, help="Admission frequency threshold")
@click.option("--caching", is_flag=True, help="Enable cache + storage architecture")
@click.option(
    "--cache-capacity-ratio",
    type=float,
    default=0.5,
    help="Cache capacity as ratio of storage capacity (only used when --caching is enabled)",
)
@click.option(
    "--empty-rank-iteration",
    type=int,
    default=None,
    help="At this iteration rank 0 has no keys.",
)
@click.option(
    "--score-strategy",
    type=click.Choice(["timestamp", "lfu", "step", "lru_lfu"]),
    default="timestamp",
    help="Score strategy. lru_lfu is the compound (TIMESTAMP, LFU).",
)
@click.option(
    "--global-hbm-budget-scale",
    type=float,
    default=1.0,
    help=(
        "Scale DynamicEmb HBM byte budget vs full table (after planner: per-rank "
        "local_hbm). Values < 1.0 force HybridStorage and the generic "
        "prefetch path (_generic_forward_path), not the HBM-direct one."
    ),
)
@click.option(
    "--non-admitted-init-value",
    type=float,
    default=0.0,
    help="Constant the admission strategy initializes non-admitted embeddings with.",
)
@click.option(
    "--no-strategy-initializer",
    is_flag=True,
    help=(
        "Give the admission strategy no initializer of its own, so non-admitted "
        "rows fall back to the table's initializer."
    ),
)
@click.option(
    "--case",
    type=str,
    default=None,
    help=(
        "Run one case of the suite. It supplies the options it cares about; "
        "anything also given on the command line still wins. --list-cases "
        "prints the names, --list-cases --num-gpus N those worth that many."
    ),
)
@click.option(
    "--expect-all-rejected",
    is_flag=True,
    help=(
        "Assert no key is admitted and every forward value equals the initializer "
        "constant that owns non-admitted rows. Pass a threshold no key can reach."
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
def test_admission_strategy_validation(
    is_pooled: bool,
    num_embedding_collections: int,
    num_embeddings: str,
    multi_hot_sizes: str,
    embedding_dim: int,
    optimizer_type: str,
    batch_size: int,
    num_iterations: int,
    threshold: int,
    caching: bool,
    cache_capacity_ratio: float,
    empty_rank_iteration: Optional[int],
    score_strategy: str,
    global_hbm_budget_scale: float,
    non_admitted_init_value: float,
    no_strategy_initializer: bool,
    expect_all_rejected: bool,
    case: Optional[str],
    key_dtype: str,
):
    """Test admission strategy correctness by comparing with naive frequency counting.

    This test validates that the tables store exactly the keys with frequency >= threshold.
    It supports:
    - Storage-only (default): HBM-only DynamicEmbStorage when budget fits (HBM_DIRECT)
    - the generic prefetch path: pass --global-hbm-budget-scale < 1 to use HybridStorage
    - Cache + Storage (--caching): admission through cache to storage
    """

    num_embeddings = [int(v) for v in num_embeddings.split(",")]
    multi_hot_sizes = [int(v) for v in multi_hot_sizes.split(",")]
    use_index_dedup = True
    # The rule that maps a key to its rank, for the model and for the check.
    dist_type = "roundrobin"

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
    print(f"  - Admission threshold: {threshold}")
    print(f"  - Use index dedup: {use_index_dedup}")
    print(f"  - Key dtype: {key_dtype}")
    print(f"  - Score strategy: {score_strategy}")
    if caching:
        print(f"  - Caching: ENABLED ✓")
        print(f"  - Cache capacity ratio: {cache_capacity_ratio}")
    else:
        print(f"  - Caching: DISABLED")
    print(f"  - Global HBM budget scale: {global_hbm_budget_scale}")
    if not caching and global_hbm_budget_scale < 1.0:
        print(
            f"  - Storage path: expect HybridStorage (prefetch the generic prefetch path)"
        )

    # Create admission strategy. Without an initializer of its own, a rejected
    # key's row is left to the table initializer.
    if no_strategy_initializer:
        non_admitted_initializer_args = None
        expected_non_admitted_value = TABLE_INITIALIZER_VALUE
    else:
        non_admitted_initializer_args = DynamicEmbInitializerArgs(
            mode=DynamicEmbInitializerMode.CONSTANT,
            value=non_admitted_init_value,
        )
        expected_non_admitted_value = non_admitted_init_value
    if expect_all_rejected:
        print(f"  - Expecting every key rejected, value {expected_non_admitted_value}")

    admission_strategy = FrequencyAdmissionStrategy(
        threshold=threshold,
        counter=KVCounter(ADMISSION_COUNTER_CAPACITY),
        initializer_args=non_admitted_initializer_args,
    )

    # Create model with admission strategy
    optimizer_kwargs = get_optimizer_kwargs(optimizer_type)
    model = create_model(
        num_embedding_collections=num_embedding_collections,
        num_embeddings=num_embeddings,
        embedding_dim=embedding_dim,
        optimizer_kwargs=optimizer_kwargs,
        score_strategy=get_score_strategy(
            score_strategy
        ),  # Use timestamp for admission
        dist_type=dist_type,
        use_index_dedup=use_index_dedup,
        is_pooled=is_pooled,
        caching=caching,
        cache_capacity_ratio=cache_capacity_ratio if caching else 0.1,
        admit_strategy=admission_strategy,  # Pass admission strategy
        global_hbm_budget_scale=global_hbm_budget_scale,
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
        iteration_frequencies,
    ) = generate_deterministic_sparse_features_with_frequency_tracking(
        num_embedding_collections=num_embedding_collections,
        num_embeddings=num_embeddings,
        multi_hot_sizes=multi_hot_sizes,
        rank=dist.get_rank(),
        world_size=dist.get_world_size(),
        batch_size=batch_size,
        num_iterations=num_iterations,
        empty_rank_iteration=empty_rank_iteration,
        caching=caching,
        key_dtype=getattr(torch, key_dtype),
    )

    # Run forward passes to trigger admission logic
    if caching:
        print(
            f"\nRunning {num_iterations} iterations with cache and admission enabled..."
        )
    else:
        print(f"\nRunning {num_iterations} iterations with admission enabled...")

    for iteration, kjt in enumerate(kjts):
        ret = model(kjt)
        torch.cuda.synchronize()
        if expect_all_rejected:
            validate_non_admitted_embedding_values(
                ret,
                expected_non_admitted_value,
                iteration,
                bag_lengths=kjt.lengths() if is_pooled else None,
            )
        loss = ret.sum() * dist.get_world_size()
        loss.backward()
        torch.cuda.synchronize()

    # Extract actual keys stored in tables
    actual_scores = get_table_scores(model)
    actual_keys = {name: set(scores) for name, scores in actual_scores.items()}

    torch.cuda.synchronize()

    # Validate admission logic
    print(f"\nValidating admission with threshold={threshold}...")
    validate_admission_keys(expected_frequencies, actual_keys, threshold, dist_type)

    if score_strategy in ("lfu", "lru_lfu"):
        validate_admitted_scores(
            expected_admitted_scores(iteration_frequencies, threshold),
            actual_scores,
        )

    if expect_all_rejected:
        for table_name, keys in actual_keys.items():
            if keys:
                raise AssertionError(
                    f"Table {table_name}: {len(keys)} keys admitted under "
                    f"threshold={threshold}, expected none"
                )
        print(f"✓ Rejected-key outputs match initializer {expected_non_admitted_value}")

    hier_switch.release()
    print(f"\n✓ Admission strategy test passed!")


# The suite as a table rather than as copies of a torchrun line. A case names
# only the options that differ from the command's defaults, and says which
# process counts it means anything at. test_embedding_admission.sh asks for the
# names and runs each one in its own process, so no parameter lives there.

STORAGE_MODES = {
    # The three ways a lookup reaches admission.
    "hbm-direct": {},
    "hybrid": {"global_hbm_budget_scale": 0.25},
    "cache": {"caching": True, "cache_capacity_ratio": 0.3},
}
OPTIMIZERS = ("sgd", "adam", "rowwise_adagrad")
SCORE_STRATEGIES = ("timestamp", "lfu", "step")

_FOUR_TABLES = {
    "num_embedding_collections": 2,
    "num_embeddings": "10000,10000,10000,10000",
    "multi_hot_sizes": "5,5,5,5",
    "embedding_dim": 16,
    "batch_size": 32,
    "num_iterations": 10,
    "threshold": 4,
}
_ONE_TABLE = {
    "num_embedding_collections": 1,
    "embedding_dim": 16,
    "optimizer_type": "sgd",
    "threshold": 4,
}


def _build_cases():
    cases = {}

    # Admission over every storage path, every optimizer and every score
    # strategy a table can be built with.
    for storage, storage_options in STORAGE_MODES.items():
        for optimizer in OPTIMIZERS:
            for score_strategy in SCORE_STRATEGIES:
                cases[f"{storage}-{optimizer}-{score_strategy}"] = {
                    "gpus": (1, 8),
                    "options": {
                        **_FOUR_TABLES,
                        **storage_options,
                        "optimizer_type": optimizer,
                        "score_strategy": score_strategy,
                    },
                }

    # Long enough for a key to accumulate its way past the threshold.
    for storage, storage_options in (
        ("hbm-direct", {}),
        ("cache", {"caching": True, "cache_capacity_ratio": 0.4}),
    ):
        cases[f"high-frequency-{storage}"] = {
            "gpus": (1,),
            "options": {
                **_ONE_TABLE,
                **storage_options,
                "num_embeddings": "5000",
                "multi_hot_sizes": "3",
                "batch_size": 16,
                "num_iterations": 50,
            },
        }

    # A cache far too small for the keys, so admission runs against eviction.
    for optimizer in ("sgd", "adam"):
        cases[f"tiny-cache-{optimizer}"] = {
            "gpus": (1,),
            "options": {
                **_ONE_TABLE,
                "optimizer_type": optimizer,
                "num_embeddings": "10000",
                "multi_hot_sizes": "5",
                "batch_size": 64,
                "num_iterations": 25,
                "caching": True,
                "cache_capacity_ratio": 0.08,
            },
        }

    # int32 keys. Index dedup counts their frequency as it does for int64 keys.
    # With caching the keys spread over 8000 values per table, and only one key
    # of all 8 tables reaches the threshold of 4. A threshold of 2 admits about
    # 360 of them.
    for storage, storage_options in STORAGE_MODES.items():
        options = {
            **_FOUR_TABLES,
            **storage_options,
            "optimizer_type": "sgd",
            "score_strategy": "lfu",
            "key_dtype": "int32",
        }
        if storage == "cache":
            options["threshold"] = 2
        cases[f"int32-keys-{storage}"] = {"gpus": (1, 8), "options": options}

    for storage, storage_options in STORAGE_MODES.items():
        for score_strategy in ("lfu", "lru_lfu"):
            options = {
                **_FOUR_TABLES,
                **storage_options,
                "optimizer_type": "sgd",
                "score_strategy": score_strategy,
            }
            if storage == "cache":
                options["threshold"] = 2
            cases[f"admitted-score-{storage}-{score_strategy}"] = {
                "gpus": (1, 8),
                "options": options,
            }

    cases["admitted-score-tiny-cache"] = {
        "gpus": (1,),
        "options": {
            **_ONE_TABLE,
            "num_embeddings": "20000",
            "multi_hot_sizes": "5",
            "batch_size": 256,
            "num_iterations": 25,
            "caching": True,
            "cache_capacity_ratio": 0.05,
            "threshold": 2,
            "score_strategy": "lfu",
        },
    }

    # A threshold no key can reach, so every value the forward returns comes
    # from whichever initializer owns the rows admission rejects.
    for owner, owner_options in (
        ("strategy", {"non_admitted_init_value": 0.5}),
        ("table", {"no_strategy_initializer": True}),
    ):
        for storage, storage_options in STORAGE_MODES.items():
            cases[f"reject-all-{owner}-{storage}"] = {
                "gpus": (1, 8),
                "options": {
                    **_FOUR_TABLES,
                    **storage_options,
                    **owner_options,
                    "optimizer_type": "sgd",
                    "threshold": 10**9,
                    "expect_all_rejected": True,
                },
            }

    # Rank 0 has no keys at iteration 1. With the timestamp score, only
    # admission makes index dedup send how often each key occurs.
    cases["empty-rank"] = {
        "gpus": (8,),
        "options": {
            **_FOUR_TABLES,
            "optimizer_type": "sgd",
            "score_strategy": "timestamp",
            "empty_rank_iteration": 1,
        },
    }

    # Keep the full per-key admission and frequency checks for pooled bags,
    # including the sum of rejected rows when every key misses the threshold.
    cases["pooled-admitted-score"] = {
        "gpus": (2,),
        "options": {**_FOUR_TABLES, "is_pooled": True, "score_strategy": "lfu"},
    }
    cases["pooled-reject-all"] = {
        "gpus": (2,),
        "options": {
            **_FOUR_TABLES,
            "is_pooled": True,
            "threshold": 10**9,
            "non_admitted_init_value": 0.5,
            "expect_all_rejected": True,
        },
    }

    return cases


CASES = _build_cases()


def case_names(num_gpus: Optional[int] = None) -> List[str]:
    """The cases worth running at this process count, or all of them."""
    return [
        name
        for name, case in CASES.items()
        if num_gpus is None or num_gpus in case["gpus"]
    ]


def _case_options(argv: List[str]) -> Dict[str, object]:
    """The options of the --case in argv, for click to take as defaults."""
    if "--case" not in argv:
        return {}
    name = argv[argv.index("--case") + 1]
    if name not in CASES:
        raise SystemExit(f"unknown case {name!r}; --list-cases prints them")
    return CASES[name]["options"]


if __name__ == "__main__":
    # Listing is answered before anything claims a device, so that the shell
    # driver can ask for the names without a GPU.
    if "--list-cases" in sys.argv:
        num_gpus = (
            int(sys.argv[sys.argv.index("--num-gpus") + 1])
            if "--num-gpus" in sys.argv
            else None
        )
        print("\n".join(case_names(num_gpus)))
        sys.exit(0)

    LOCAL_RANK = int(os.environ.get("LOCAL_RANK", 0))
    torch.cuda.set_device(LOCAL_RANK)

    dist.init_process_group(backend="nccl")
    test_admission_strategy_validation(default_map=_case_options(sys.argv))
    dist.barrier()
    dist.destroy_process_group()
