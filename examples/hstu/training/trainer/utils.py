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
import sys
from typing import Optional

import torch  # pylint: disable-unused-import
import torch.distributed as dist
from commons import datasets
from commons.modules.embedding import ShardedEmbeddingConfig
from commons.optimizer import OptimizerParam
from configs import (
    HSTULayerType,
    HSTUPreprocessingConfig,
    KernelBackend,
    PositionEncodingConfig,
    get_hstu_config,
)
from dynamicemb import DynamicEmbTableOptions
from utils import (
    BenchmarkDatasetArgs,
    DatasetArgs,
    DynamicEmbeddingArgs,
    EmbeddingArgs,
    MixedPrecisionArgs,
    NetworkArgs,
    OptimizerArgs,
    TensorModelParallelArgs,
    TrainerArgs,
)

_OPTIMIZER_TYPE_TO_STORAGE_MULTIPLIER = {
    "sgd": 1,
    "adam": 3,
}


def get_embedding_vector_storage_multiplier(optimizer_type: str) -> int:
    global _OPTIMIZER_TYPE_TO_STORAGE_MULTIPLIER
    return _OPTIMIZER_TYPE_TO_STORAGE_MULTIPLIER.get(optimizer_type, 1)


def create_hstu_config(
    network_args: NetworkArgs,
    tensor_model_parallel_args: TensorModelParallelArgs,
    mixed_precision_args: MixedPrecisionArgs | None = None,
):
    """Build the HSTU configuration from training and precision arguments."""
    dtype = None
    if network_args.dtype_str == "bfloat16":
        dtype = torch.bfloat16
    if network_args.dtype_str == "float16":
        dtype = torch.float16
    assert dtype is not None, "dtype not selected. Check your input."

    kernel_backend = None
    if network_args.kernel_backend == "cutlass":
        kernel_backend = KernelBackend.CUTLASS
    elif network_args.kernel_backend == "triton":
        kernel_backend = KernelBackend.TRITON
    elif network_args.kernel_backend == "pytorch":
        kernel_backend = KernelBackend.PYTORCH
    else:
        raise ValueError(
            f"Kernel backend {network_args.kernel_backend} is not supported."
        )
    layer_type = None
    if tensor_model_parallel_args.tensor_model_parallel_size == 1:
        layer_type = HSTULayerType.FUSED
    else:
        layer_type = HSTULayerType.NATIVE

    position_encoding_config = PositionEncodingConfig(
        num_position_buckets=network_args.num_position_buckets,
        num_time_buckets=2048,
        use_time_encoding=False,
    )
    if network_args.item_embedding_dim > 0 or network_args.contextual_embedding_dim > 0:
        hstu_preprocessing_config = HSTUPreprocessingConfig(
            item_embedding_dim=network_args.item_embedding_dim,
            contextual_embedding_dim=network_args.contextual_embedding_dim,
        )
    else:
        hstu_preprocessing_config = None
    if mixed_precision_args is None:
        # Export callers that omit precision args use defaults regardless of Gin bindings.
        mixed_precision_args = MixedPrecisionArgs(
            up_projection_precision=None,
            down_projection_precision=None,
            up_projection_precision_backward=None,
            down_projection_precision_backward=None,
            projection_scaling_mode="per-tensor",
            attention_quant_mode=-1,
        )
    return get_hstu_config(
        hidden_size=network_args.hidden_size,
        kv_channels=network_args.kv_channels,
        num_attention_heads=network_args.num_attention_heads,
        num_layers=network_args.num_layers,
        hidden_dropout=network_args.hidden_dropout,
        norm_epsilon=network_args.norm_epsilon,
        is_causal=network_args.is_causal,
        dtype=dtype,
        kernel_backend=kernel_backend,
        hstu_preprocessing_config=hstu_preprocessing_config,
        position_encoding_config=position_encoding_config,
        target_group_size=network_args.target_group_size,
        hstu_layer_type=layer_type,
        recompute_input_layernorm=network_args.recompute_input_layernorm,
        recompute_input_silu=network_args.recompute_input_silu,
        scaling_seqlen=network_args.scaling_seqlen,
        disable_contextual_mask=network_args.disable_contextual_mask,
        attention_quant_mode=mixed_precision_args.attention_quant_mode,
        up_projection_precision=mixed_precision_args.up_projection_precision,
        down_projection_precision=mixed_precision_args.down_projection_precision,
        up_projection_precision_backward=mixed_precision_args.up_projection_precision_backward,
        down_projection_precision_backward=mixed_precision_args.down_projection_precision_backward,
        projection_scaling_mode=mixed_precision_args.projection_scaling_mode,
    )


def get_data_loader(
    task_type: str,
    dataset_args: DatasetArgs | BenchmarkDatasetArgs,
    trainer_args: TrainerArgs,
    num_tasks: int,
):
    assert task_type in [
        "ranking",
        "retrieval",
    ], f"task type should be ranking or retrieval not {task_type}"
    train_num_workers = 0
    prefetch_factor = None
    if isinstance(dataset_args, BenchmarkDatasetArgs):
        from commons.datasets.hstu_batch import FeatureConfig

        assert (
            trainer_args.max_train_iters is not None
            and trainer_args.max_eval_iters is not None
        ), "Benchmark dataset expects max_train_iters and max_eval_iters as num_batches"
        feature_name_to_max_item_id = {}
        for e in dataset_args.embedding_args:
            for feature_name in e.feature_names:
                feature_name_to_max_item_id[feature_name] = (
                    sys.maxsize
                    if isinstance(e, DynamicEmbeddingArgs)
                    else e.item_vocab_size_or_capacity
                )
        feature_configs = []
        for f in dataset_args.feature_args:
            feature_configs.append(
                FeatureConfig(
                    feature_names=f.feature_names,
                    max_item_ids=[
                        feature_name_to_max_item_id[n] for n in f.feature_names
                    ],
                    max_sequence_length=f.max_sequence_length,
                    is_jagged=f.is_jagged,
                    seqlen_dist=f.seqlen_dist,
                    value_dists=f.value_dists,
                )
            )

        kwargs = dict(
            feature_configs=feature_configs,
            item_feature_name=dataset_args.item_feature_name,
            contextual_feature_names=dataset_args.contextual_feature_names,
            action_feature_name=dataset_args.action_feature_name,
            max_num_candidates=dataset_args.max_num_candidates,
            num_generated_batches=dataset_args.num_generated_batches,
            num_tasks=num_tasks,
        )
        train_dataset = datasets.hstu_random_dataset.HSTURandomDataset(
            batch_size=trainer_args.train_batch_size, **kwargs
        )
        test_dataset = datasets.hstu_random_dataset.HSTURandomDataset(
            batch_size=trainer_args.eval_batch_size, **kwargs
        )
    else:
        assert isinstance(dataset_args, DatasetArgs)
        train_num_workers = dataset_args.train_num_workers
        prefetch_factor = dataset_args.prefetch_factor
        (
            train_dataset,
            test_dataset,
        ) = datasets.hstu_sequence_dataset.get_dataset(
            dataset_name=dataset_args.dataset_name,
            dataset_path=dataset_args.dataset_path,
            max_history_seqlen=dataset_args.max_history_seqlen,
            max_num_candidates=dataset_args.max_num_candidates,
            num_tasks=num_tasks,
            batch_size=trainer_args.train_batch_size,
            rank=dist.get_rank(),
            world_size=dist.get_world_size(),
            shuffle=dataset_args.shuffle,
            random_seed=trainer_args.seed,
            eval_batch_size=trainer_args.eval_batch_size,
        )
    return datasets.get_data_loader(
        train_dataset,
        num_workers=train_num_workers,
        prefetch_factor=prefetch_factor,
    ), datasets.get_data_loader(test_dataset)


def get_feature_to_max_seqlen(
    dataset_args: DatasetArgs | BenchmarkDatasetArgs,
) -> dict[str, int]:
    """The most keys a sample of the dataset has of each feature, candidates
    included: the ``feature_to_max_seqlen`` of the dataset's batches."""
    if isinstance(dataset_args, BenchmarkDatasetArgs):
        # HSTUBatch.random: at most max_sequence_length keys of each feature of a
        # FeatureArgs. The candidates are the last keys of the item feature.
        return {
            name: feature_args.max_sequence_length
            for feature_args in dataset_args.feature_args
            for name in feature_args.feature_names
        }
    from commons.hstu_data_preprocessor import get_common_preprocessors

    # HSTUSequenceDataset: one key of each contextual feature, and at most
    # max_history_seqlen + max_num_candidates of the item and action features.
    dp = get_common_preprocessors(dataset_args.dataset_path)[dataset_args.dataset_name]
    max_seqlen = dataset_args.max_history_seqlen + dataset_args.max_num_candidates
    return {
        **{name: 1 for name in dp._contextual_feature_names},
        dp._item_feature_name: max_seqlen,
        dp._action_feature_name: max_seqlen,
    }


def create_optimizer_params(optimizer_args: OptimizerArgs):
    return OptimizerParam(
        optimizer_str=optimizer_args.optimizer_str,
        learning_rate=optimizer_args.learning_rate,
        adam_beta1=optimizer_args.adam_beta1,
        adam_beta2=optimizer_args.adam_beta2,
        adam_eps=optimizer_args.adam_eps,
    )


def create_embedding_config(
    hidden_size: int, embedding_args: EmbeddingArgs
) -> ShardedEmbeddingConfig:
    if isinstance(embedding_args, DynamicEmbeddingArgs):
        return ShardedEmbeddingConfig(
            feature_names=embedding_args.feature_names,
            table_name=embedding_args.table_name,
            vocab_size=embedding_args.item_vocab_size_or_capacity,
            dim=hidden_size,
            sharding_type="model_parallel",
        )
    return ShardedEmbeddingConfig(
        feature_names=embedding_args.feature_names,
        table_name=embedding_args.table_name,
        vocab_size=embedding_args.item_vocab_size_or_capacity,
        dim=hidden_size,
        sharding_type=embedding_args.sharding_type,
    )


def create_embedding_configs(
    dataset_args: DatasetArgs | BenchmarkDatasetArgs,
    network_args: NetworkArgs,
    embedding_args: list[EmbeddingArgs],
) -> list[ShardedEmbeddingConfig]:
    if (
        network_args.item_embedding_dim <= 0
        or network_args.contextual_embedding_dim <= 0
    ):
        return [
            create_embedding_config(network_args.hidden_size, arg)
            for arg in embedding_args
        ]
    if isinstance(dataset_args, DatasetArgs):
        from commons.hstu_data_preprocessor import get_common_preprocessors

        common_preprocessors = get_common_preprocessors()
        dp = common_preprocessors[dataset_args.dataset_name]
        item_feature_name = dp._item_feature_name
        contextual_feature_names = dp._contextual_feature_names
        action_feature_name = dp._action_feature_name
    elif isinstance(dataset_args, BenchmarkDatasetArgs):
        item_feature_name = dataset_args.item_feature_name
        contextual_feature_names = dataset_args.contextual_feature_names
        action_feature_name = dataset_args.action_feature_name
    else:
        raise ValueError(f"Dataset args type {type(dataset_args)} not supported")

    embedding_configs = []
    for arg in embedding_args:
        if (
            item_feature_name in arg.feature_names
            or action_feature_name in arg.feature_names
        ):
            emb_config = create_embedding_config(network_args.item_embedding_dim, arg)
        else:
            if len(set(arg.feature_names) & set(contextual_feature_names)) != len(
                arg.feature_names
            ):
                raise ValueError(
                    f"feature name {arg.feature_name} not match with contextual feature names {contextual_feature_names}"
                )
            emb_config = create_embedding_config(
                network_args.contextual_embedding_dim, arg
            )
        embedding_configs.append(emb_config)
    return embedding_configs


def get_output_dist_and_capacity(
    dynamic_embedding_args: list[DynamicEmbeddingArgs],
    world_size: int,
    batch_size: int,
    feature_to_max_seqlen: dict[str, int],
) -> tuple[str, Optional[int | dict[str, int]]]:
    """The output dist of the DynamicEmb tables, and its capacity.

    The DynamicEmb tables are one row-wise sharding, so they must all set the
    same output_dist and output_dist_capacity. Without a capacity, an output
    dist other than "torchrec" gets one that every call fits. An owner looks up
    at most every rank's keys of the sharding's features, so the capacity is
    world_size × batch_size × the most keys a sample has, summed over those
    features.
    """
    output_dist = dynamic_embedding_args[0].output_dist
    capacity = dynamic_embedding_args[0].output_dist_capacity
    for args in dynamic_embedding_args[1:]:
        if (args.output_dist, args.output_dist_capacity) != (output_dist, capacity):
            raise ValueError(
                "The DynamicEmb tables are one row-wise sharding, so they must all "
                "set the same output_dist and output_dist_capacity. Table "
                f"{dynamic_embedding_args[0].table_name!r} sets "
                f"({output_dist!r}, {capacity!r}), table {args.table_name!r} sets "
                f"({args.output_dist!r}, {args.output_dist_capacity!r})."
            )
    if output_dist == "torchrec" or capacity is not None:
        return output_dist, capacity
    keys_per_sample = sum(
        feature_to_max_seqlen[name]
        for args in dynamic_embedding_args
        for name in args.feature_names
    )
    return output_dist, world_size * batch_size * keys_per_sample


def create_dynamic_optitons_dict(
    embedding_args_list: list[EmbeddingArgs | DynamicEmbeddingArgs],
    hidden_size: int,
    training: bool = True,
    embedding_dim_multiplier: int = 1,  # for training, we store the optimizer states together with original embedding vectors.
    *,
    world_size: int,
    batch_size: int,
    feature_to_max_seqlen: dict[str, int],
) -> dict[str, DynamicEmbTableOptions]:
    """The DynamicEmbTableOptions of each DynamicEmb table, by table name.

    ``world_size``, ``batch_size`` (the local training batch size) and
    ``feature_to_max_seqlen`` (see :func:`get_feature_to_max_seqlen`) size the
    output dist's capacity when the tables set none
    (:func:`get_output_dist_and_capacity`).
    """
    dynamic_embedding_args = [
        args for args in embedding_args_list if isinstance(args, DynamicEmbeddingArgs)
    ]
    if not dynamic_embedding_args:
        return {}
    output_dist, output_dist_capacity = get_output_dist_and_capacity(
        dynamic_embedding_args, world_size, batch_size, feature_to_max_seqlen
    )
    from dynamicemb import DynamicEmbCheckMode, DynamicEmbEvictStrategy

    dynamic_options_dict: dict[str, DynamicEmbTableOptions] = {}
    for embedding_args in dynamic_embedding_args:
        embedding_args.calculate_and_reset_global_hbm_for_values(
            hidden_size, embedding_dim_multiplier
        )
        dynamic_options_dict[embedding_args.table_name] = DynamicEmbTableOptions(
            global_hbm_for_values=embedding_args.global_hbm_for_values,
            evict_strategy=DynamicEmbEvictStrategy.LRU
            if embedding_args.evict_strategy == "lru"
            else DynamicEmbEvictStrategy.LFU,
            safe_check_mode=DynamicEmbCheckMode.IGNORE,
            bucket_capacity=128,
            training=training,
            caching=embedding_args.caching,
            dist_type=embedding_args.dist_type,
            output_dist=output_dist,
            output_dist_capacity=output_dist_capacity,
        )
    return dynamic_options_dict


def get_dataset_and_embedding_args(
    caching: bool = False,
) -> tuple[
    DatasetArgs | BenchmarkDatasetArgs,
    list[DynamicEmbeddingArgs | EmbeddingArgs],
]:
    try:
        dataset_args = DatasetArgs()  # type: ignore[call-arg]
    except:
        benchmark_dataset_args = BenchmarkDatasetArgs()  # type: ignore[call-arg]
        return benchmark_dataset_args, benchmark_dataset_args.embedding_args
    assert isinstance(dataset_args, DatasetArgs)
    HASH_SIZE = 10_000_000
    if dataset_args.dataset_name == "kuairand-pure":
        return dataset_args, [
            EmbeddingArgs(
                feature_names=["user_active_degree"],
                table_name="user_active_degree",
                item_vocab_size_or_capacity=10,
                sharding_type="data_parallel",
            ),
            EmbeddingArgs(
                feature_names=["follow_user_num_range"],
                table_name="follow_user_num_range",
                item_vocab_size_or_capacity=9,
                sharding_type="data_parallel",
            ),
            EmbeddingArgs(
                feature_names=["fans_user_num_range"],
                table_name="fans_user_num_range",
                item_vocab_size_or_capacity=10,
                sharding_type="data_parallel",
            ),
            EmbeddingArgs(
                feature_names=["friend_user_num_range"],
                table_name="friend_user_num_range",
                item_vocab_size_or_capacity=8,
                sharding_type="data_parallel",
            ),
            EmbeddingArgs(
                feature_names=["register_days_range"],
                table_name="register_days_range",
                item_vocab_size_or_capacity=8,
                sharding_type="data_parallel",
            ),
            EmbeddingArgs(
                feature_names=["action_weights"],
                table_name="action_weights",
                item_vocab_size_or_capacity=226,
                sharding_type="data_parallel",
            ),
            DynamicEmbeddingArgs(
                feature_names=["video_id"],
                table_name="video_id",
                item_vocab_size_or_capacity=HASH_SIZE,
                item_vocab_gpu_capacity_ratio=0.5,
                caching=caching,
            ),
            DynamicEmbeddingArgs(
                feature_names=["user_id"],
                table_name="user_id",
                item_vocab_size_or_capacity=HASH_SIZE,
                item_vocab_gpu_capacity_ratio=0.5,
                caching=caching,
            ),
        ]
    elif dataset_args.dataset_name == "kuairand-1k":
        return dataset_args, [
            EmbeddingArgs(
                feature_names=["user_active_degree"],
                table_name="user_active_degree",
                item_vocab_size_or_capacity=8,
                sharding_type="data_parallel",
            ),
            EmbeddingArgs(
                feature_names=["follow_user_num_range"],
                table_name="follow_user_num_range",
                item_vocab_size_or_capacity=9,
                sharding_type="data_parallel",
            ),
            EmbeddingArgs(
                feature_names=["fans_user_num_range"],
                table_name="fans_user_num_range",
                item_vocab_size_or_capacity=9,
                sharding_type="data_parallel",
            ),
            EmbeddingArgs(
                feature_names=["friend_user_num_range"],
                table_name="friend_user_num_range",
                item_vocab_size_or_capacity=8,
                sharding_type="data_parallel",
            ),
            EmbeddingArgs(
                feature_names=["register_days_range"],
                table_name="register_days_range",
                item_vocab_size_or_capacity=8,
                sharding_type="data_parallel",
            ),
            EmbeddingArgs(
                feature_names=["action_weights"],
                table_name="action_weights",
                item_vocab_size_or_capacity=233,
                sharding_type="data_parallel",
            ),
            DynamicEmbeddingArgs(
                feature_names=["video_id"],
                table_name="video_id",
                item_vocab_size_or_capacity=HASH_SIZE,
                item_vocab_gpu_capacity_ratio=0.5,
                caching=caching,
            ),
            DynamicEmbeddingArgs(
                feature_names=["user_id"],
                table_name="user_id",
                item_vocab_size_or_capacity=HASH_SIZE,
                item_vocab_gpu_capacity_ratio=0.5,
                caching=caching,
            ),
        ]
    elif dataset_args.dataset_name == "kuairand-27k":
        return dataset_args, [
            EmbeddingArgs(
                feature_names=["user_active_degree"],
                table_name="user_active_degree",
                item_vocab_size_or_capacity=10,
                sharding_type="data_parallel",
            ),
            EmbeddingArgs(
                feature_names=["follow_user_num_range"],
                table_name="follow_user_num_range",
                item_vocab_size_or_capacity=9,
                sharding_type="data_parallel",
            ),
            EmbeddingArgs(
                feature_names=["fans_user_num_range"],
                table_name="fans_user_num_range",
                item_vocab_size_or_capacity=10,
                sharding_type="data_parallel",
            ),
            EmbeddingArgs(
                feature_names=["friend_user_num_range"],
                table_name="friend_user_num_range",
                item_vocab_size_or_capacity=8,
                sharding_type="data_parallel",
            ),
            EmbeddingArgs(
                feature_names=["register_days_range"],
                table_name="register_days_range",
                item_vocab_size_or_capacity=8,
                sharding_type="data_parallel",
            ),
            EmbeddingArgs(
                feature_names=["action_weights"],
                table_name="action_weights",
                item_vocab_size_or_capacity=246,
                sharding_type="data_parallel",
            ),
            DynamicEmbeddingArgs(
                feature_names=["video_id"],
                table_name="video_id",
                item_vocab_size_or_capacity=32038725,
                item_vocab_gpu_capacity_ratio=0.5,
                caching=caching,
            ),
            DynamicEmbeddingArgs(
                feature_names=["user_id"],
                table_name="user_id",
                item_vocab_size_or_capacity=HASH_SIZE,
                item_vocab_gpu_capacity_ratio=0.5,
                caching=caching,
            ),
        ]
    elif dataset_args.dataset_name == "ml-1m":
        return dataset_args, [
            EmbeddingArgs(
                feature_names=["sex"],
                table_name="sex",
                item_vocab_size_or_capacity=3,
                sharding_type="data_parallel",
            ),
            EmbeddingArgs(
                feature_names=["age_group"],
                table_name="age_group",
                item_vocab_size_or_capacity=8,
                sharding_type="data_parallel",
            ),
            EmbeddingArgs(
                feature_names=["occupation"],
                table_name="occupation",
                item_vocab_size_or_capacity=22,
                sharding_type="data_parallel",
            ),
            EmbeddingArgs(
                feature_names=["zip_code"],
                table_name="zip_code",
                item_vocab_size_or_capacity=3440,
                sharding_type="data_parallel",
            ),
            EmbeddingArgs(
                feature_names=["rating"],
                table_name="action_weights",
                item_vocab_size_or_capacity=11,
                sharding_type="data_parallel",
            ),
            DynamicEmbeddingArgs(
                feature_names=["movie_id"],
                table_name="movie_id",
                item_vocab_size_or_capacity=HASH_SIZE,
                item_vocab_gpu_capacity_ratio=0.5,
                caching=caching,
            ),
            DynamicEmbeddingArgs(
                feature_names=["user_id"],
                table_name="user_id",
                item_vocab_size_or_capacity=HASH_SIZE,
                item_vocab_gpu_capacity_ratio=0.5,
                caching=caching,
            ),
        ]
    elif dataset_args.dataset_name == "ml-20m":
        return dataset_args, [
            EmbeddingArgs(
                feature_names=["rating"],
                table_name="action_weights",
                item_vocab_size_or_capacity=11,
                sharding_type="data_parallel",
            ),
            DynamicEmbeddingArgs(
                feature_names=["movie_id"],
                table_name="movie_id",
                item_vocab_size_or_capacity=HASH_SIZE,
                item_vocab_gpu_capacity_ratio=0.5,
                caching=caching,
            ),
            DynamicEmbeddingArgs(
                feature_names=["user_id"],
                table_name="user_id",
                item_vocab_size_or_capacity=HASH_SIZE,
                item_vocab_gpu_capacity_ratio=0.5,
                caching=True,
            ),
        ]
    else:
        raise ValueError(f"dataset {dataset_args.dataset_name} is not supported")
