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
from dataclasses import dataclass
from typing import Dict, List, Literal, Optional, Tuple, Union, cast

import gin
from commons.datasets.hstu_batch import (  # noqa: F401 — registers @gin.configurable
    RandomDistribution,
)


@gin.configurable
@dataclass
class TrainerArgs:
    """Trainer Configuration.

    Training-related parameters and settings.

    Attributes:
        train_batch_size (int): **Required**. Batch size per GPU. When TP is enabled,
            the theoretical batch size is (train_batch_size × tp_size).
        eval_batch_size (int): **Required**. Evaluation batch size.
        eval_interval (int): Evaluation interval in iterations. Default: 100.
        log_interval (int): Logging interval in iterations. Default: 100.
        max_train_iters (Optional[int]): Maximum training iterations. Default: None.
        max_eval_iters (Optional[int]): Maximum evaluation iterations. Default: None.
        seed (int): Random seed. Default: 1234.
        profile (bool): Enable profiling. Default: False.
        profile_step_start (int): Profiling start step. Default: 100.
        profile_step_end (int): Profiling end step. Default: 200.
        ckpt_save_interval (int): Checkpoint save interval, -1 means no checkpoint saving.
            Default: -1.
        ckpt_save_dir (str): Checkpoint save directory. Default: "./checkpoints".
        ckpt_load_dir (str): Checkpoint load directory. Default: "".
        pipeline_type (str): Pipeline overlap type: 'none' (no overlap), 'native'
            (overlap h2d, input dist, fwd+bwd), 'prefetch' (includes prefetch overlap).
            Default: "native".
    """

    # below batchsize is batchsize_per_gpu
    # when TP is enabled, the theoratical batchsize is (train_batch_size * tp_size)
    train_batch_size: int
    eval_batch_size: int

    eval_interval: int = 100
    log_interval: int = 100
    max_train_iters: Optional[int] = None
    max_eval_iters: Optional[int] = None
    seed: int = 1234

    # ==profile args==
    profile: bool = False
    profile_step_start: int = 100
    profile_step_end: int = 200
    # ==ckpt args==
    ckpt_save_interval: int = -1  # -1 means not save ckpt
    ckpt_save_dir: str = "./checkpoints"
    ckpt_load_dir: str = ""

    # overlap pipeline type
    # - none -> no overlap
    # - native -> overlap [h2d, input dist, fwd+bwd]
    # - prefetch -> overlap [h2d, input dist, prefetch, fwd+bwd]
    pipeline_type: str = "native"  # none, native, prefetch

    # batch shuffler control
    # - True -> use balanced batch shuffler (e.g., HASTUBalancedBatchShuffler)
    # - False -> use IdentityBalancedBatchShuffler (no load balancing)
    enable_balanced_shuffler: bool = False

    def __post_init__(self):
        if isinstance(self.max_train_iters, str):
            self.max_train_iters = int(self.max_train_iters)


@dataclass
class BaseEmbeddingArgs:
    """Base Embedding Arguments.

    Base class for embedding configuration parameters.

    Attributes:
        feature_names (List[str]): List of feature names.
        table_name (str): Embedding table name.
        item_vocab_size_or_capacity (int): For dynamic embedding: capacity;
            for static embedding: vocabulary size.
    """

    # for dynamic emb, it serves as capacity, while for static emb, it serves as vocab size
    feature_names: List[str]
    table_name: str
    item_vocab_size_or_capacity: int


@gin.configurable
@dataclass
class EmbeddingArgs(BaseEmbeddingArgs):
    """Embedding Configuration.

    Base embedding layer configuration parameters.

    Attributes:
        feature_names (List[str]): **Required**. List of feature names.
        table_name (str): **Required**. Embedding table name.
        item_vocab_size_or_capacity (int): **Required**. For dynamic embedding: capacity;
            for static embedding: vocabulary size.
        sharding_type (str): Sharding type, must be "data_parallel" or "model_parallel".
            Default: "None".

    Note:
        A table could be only one of type `EmbeddingArgs` or `DynamicEmbeddingArgs`.
        When movielen* or kuairand* datasets are used, `DynamicEmbeddingArgs`/`EmbeddingArgs`
        are predefined. Setting the proper DatasetArgs.dataset_name in the gin config file will automatically set the proper EmbeddingArgs/DynamicEmbeddingArgs.
        See `examples/hstu/training/trainer/utils.py::get_dataset_and_embedding_args()` for more details.
    """

    sharding_type: str = "None"

    def __post_init__(self):
        assert self.sharding_type.lower() in [
            "data_parallel",
            "model_parallel",
        ]


@gin.configurable
@dataclass
class DynamicEmbeddingArgs(EmbeddingArgs):
    """Dynamic Embedding Configuration.

    Extends EmbeddingArgs with dynamic embedding-specific parameters.

    Attributes:
        global_hbm_for_values (Optional[int]): Global HBM size in bytes (highest priority).
            Default: None.
        item_vocab_gpu_capacity (Optional[float]): Item vocabulary GPU capacity
            (second priority). Default: None.
        item_vocab_gpu_capacity_ratio (Optional[float]): Item vocabulary GPU capacity ratio
            (lowest priority). Default: None.
        evict_strategy (str): Eviction strategy: "lru" or "lfu". Default: "lru".
        caching (bool): Enable caching on HBM. When caching is enabled, the
            global_hbm_for_values indicates the cache size. Default: False.
        dist_type (str): Input distribution policy for row-wise sharding.
            One of "continuous", "roundrobin", "hash_roundrobin". Default: "roundrobin".
        output_dist (str): How the row-wise sharding of the DynamicEmb tables moves keys
            to the ranks that own them and rows back. "torchrec": TorchRec's dists.
            "hierarchical": DynamicEmb's hierarchical dist. Inside a node, keys and rows
            move over NVLink. Between nodes, one copy of each (table, key) per node moves
            over InfiniBand. It needs DynamicEmb built against NCCL >= 2.30.7, and a
            dist_type other than "continuous". "auto": the hierarchical dist where the
            build has it, else TorchRec's dists. Default: "torchrec".
        output_dist_capacity (Optional[Union[int, Dict[str, int]]]): The capacities of
            the hierarchical dist, in keys: an int sets "lookup_keys" and "remote_keys"
            alike, a dict {"lookup_keys": ..., "remote_keys": ...} sets each. A call
            that needs more raises RuntimeError, which names the capacity to raise.
            None, with an output_dist other than "torchrec", takes a capacity that
            every call fits: world_size × train_batch_size × the most keys a sample
            has, summed over the DynamicEmb tables' features. Default: None.

    Note:
        - sharding_type is automatically set to "model_parallel".
        - The DynamicEmb tables are one row-wise sharding, so they must all set the same
          output_dist and output_dist_capacity.
        - Precedence: The first 3 params can be used for setting the HBM size for dynamic
          embedding, with precedence: `global_hbm_for_values` > `item_vocab_gpu_capacity` >
          item_vocab_gpu_capacity_ratio. When only item_vocab_gpu_capacity_ratio is given,
          `item_vocab_gpu_capacity` = `item_vocab_gpu_capacity_ratio` * `item_vocab_size_or_capacity`
          and `global_hbm_for_values` are deduced based on the optimizer and embedding dims.
    """

    # the precedence is `global_hbm_for_values` > `item_vocab_gpu_capacity` > `item_vocab_gpu_capacity_ratio`
    # without optimizer consideration
    # when caching is True, global_hbm_for_values gives the cache size
    global_hbm_for_values: Optional[int] = None
    item_vocab_gpu_capacity: Optional[float] = None
    item_vocab_gpu_capacity_ratio: Optional[float] = None

    evict_strategy: str = "lru"
    caching: bool = False
    dist_type: str = "roundrobin"
    output_dist: str = "torchrec"
    output_dist_capacity: Optional[Union[int, Dict[str, int]]] = None

    def __post_init__(self):
        self.sharding_type = "model_parallel"
        assert self.evict_strategy.lower() in ["lru", "lfu"]
        assert self.dist_type in ("continuous", "roundrobin", "hash_roundrobin"), (
            f"Invalid dist_type {self.dist_type!r}; "
            f"must be one of 'continuous', 'roundrobin', 'hash_roundrobin'"
        )
        assert self.output_dist in ("torchrec", "hierarchical", "auto"), (
            f"Invalid output_dist {self.output_dist!r}; "
            "must be one of 'torchrec', 'hierarchical', 'auto'"
        )
        capacity = self.output_dist_capacity
        if capacity is not None:
            # An int sets every capacity alike; check it as lookup_keys.
            by_name = (
                capacity if isinstance(capacity, dict) else {"lookup_keys": capacity}
            )
            assert (
                "lookup_keys" in by_name
                and set(by_name) <= {"lookup_keys", "remote_keys"}
                and all(type(value) is int and value > 0 for value in by_name.values())
            ), (
                f"Invalid output_dist_capacity {capacity!r}; must be a positive int, "
                "or a dict of positive ints with 'lookup_keys' and maybe 'remote_keys'"
            )

    def calculate_and_reset_global_hbm_for_values(self, hidden_size, multiplier=1):
        if self.global_hbm_for_values is not None:
            return
        assert (
            self.item_vocab_gpu_capacity_ratio is not None
            or self.item_vocab_gpu_capacity is not None
        ), "Please provide either item_vocab_gpu_capacity_ratio or item_vocab_gpu_capacity"
        if self.item_vocab_gpu_capacity is None:
            self.item_vocab_gpu_capacity = int(
                self.item_vocab_size_or_capacity * self.item_vocab_gpu_capacity_ratio
            )
        self.global_hbm_for_values = (
            self.item_vocab_gpu_capacity * hidden_size * 4 * multiplier
        )  # we assume the embedding vector storage precision is fp32


@gin.configurable
@dataclass
class DatasetArgs:
    """Dataset Configuration.

    Dataset-related configuration parameters.

    Attributes:
        dataset_name (str): **Required**. Dataset name.
        max_history_seqlen (int): **Required**. Maximum history sequence length.
        dataset_path (Optional[str]): Path to dataset. Default: None.
        max_num_candidates (int): Maximum number of candidates. Default: 0.
        shuffle (bool): Whether to shuffle data. Default: False.
        train_num_workers (int): CPU workers for the training DataLoader, 0 or 1.
            Default: 0.
        prefetch_factor (Optional[int]): Batches to prefetch with one worker.
            None uses the PyTorch default.

    Note:
        dataset_path could be None if your dataset is preprocessed and moved under
        <root-to-repo>/hstu/tmp_data folder or you're running with BenchmarkDatasetArgs
        which is an in-memory random data generator.
    """

    dataset_name: str
    max_history_seqlen: int
    dataset_path: Optional[str] = None
    max_num_candidates: int = 0
    shuffle: bool = False
    train_num_workers: Literal[0, 1] = 0
    prefetch_factor: Optional[int] = None

    def __post_init__(self):
        workers = self.train_num_workers
        if type(workers) is not int or workers not in (0, 1):
            raise ValueError("train_num_workers must be 0 or 1")
        if self.prefetch_factor is not None and (
            workers == 0
            or type(self.prefetch_factor) is not int
            or self.prefetch_factor <= 0
        ):
            raise ValueError(
                "prefetch_factor requires one worker and a positive integer"
            )


@gin.configurable
@dataclass
class FeatureArgs:
    """Feature Configuration (benchmark only).

    Gin-configurable entry point for defining per-feature settings when using
    ``BenchmarkDatasetArgs`` (synthetic / random data).  Each ``FeatureArgs``
    is converted to a :class:`~commons.datasets.hstu_batch.FeatureConfig` at
    runtime by ``get_data_loader``.

    .. note::
        **Benchmark only** — ``FeatureArgs`` is only consumed inside
        ``BenchmarkDatasetArgs``.  It has no effect when training with real
        datasets (e.g. MovieLens, KuaiRand).

    Attributes:
        feature_names (List[str]): **Required**. List of feature names.
        max_sequence_length (int): **Required**. Maximum sequence length.
        is_jagged (bool): Whether features are jagged (variable length). Default: False.
        seqlen_dist (Optional[RandomDistribution]): Distribution for generating random
            sequence lengths. Only effective when ``is_jagged=True``. If None, defaults to
            uniform [0, max_sequence_length).  When ``seqlen_dist.high`` is not set, it is
            automatically filled with ``max_sequence_length``; if set, it must be
            ``<= max_sequence_length``.
        value_dists (Optional[Dict[str, RandomDistribution]]): Per-feature distributions
            for generating random values, keyed by feature name. Features absent from the
            dict fall back to uniform [0, max_item_id). If None, all features use the
            default uniform.

    Example gin config::

        # Define distributions
        item_seqlen_dist/RandomDistribution.dist_type = 'zipf'
        item_seqlen_dist/RandomDistribution.alpha = 1.5
        item_seqlen_dist/RandomDistribution.low = 1
        item_seqlen_dist/RandomDistribution.high = 4096

        item_value_dist/RandomDistribution.dist_type = 'zipf'
        item_value_dist/RandomDistribution.alpha = 1.2

        # Attach distributions to FeatureArgs
        item_and_action_feature/FeatureArgs.seqlen_dist = @item_seqlen_dist/RandomDistribution()
        item_and_action_feature/FeatureArgs.value_dists = {
            'item': @item_value_dist/RandomDistribution(),
        }
    """

    feature_names: List[str]
    max_sequence_length: int
    is_jagged: bool = False
    seqlen_dist: Optional[RandomDistribution] = None
    value_dists: Optional[Dict[str, RandomDistribution]] = None

    def __post_init__(self):
        if self.seqlen_dist is not None:
            if self.seqlen_dist.high is None:
                # Auto-fill high with max_sequence_length when not specified
                self.seqlen_dist.high = self.max_sequence_length
            else:
                assert self.seqlen_dist.high <= self.max_sequence_length, (
                    f"seqlen_dist.high ({self.seqlen_dist.high}) must be "
                    f"<= max_sequence_length ({self.max_sequence_length})"
                )


@gin.configurable
@dataclass
class BenchmarkDatasetArgs:
    """Benchmark Dataset Configuration (benchmark only).

    Gin-configurable top-level entry for synthetic / random data generation used in
    benchmarking and testing.  When this class is used as the dataset argument (instead
    of :class:`DatasetArgs`), the training script generates random batches via
    :class:`~commons.datasets.hstu_random_dataset.HSTURandomDataset` rather than
    loading data from disk.

    .. note::
        **Benchmark only** — This class (together with :class:`FeatureArgs`) is not
        used when training with real datasets (e.g. MovieLens, KuaiRand), which use
        :class:`DatasetArgs` instead.

    Attributes:
        feature_args (List[FeatureArgs]): **Required**. List of feature arguments.
        embedding_args (List[Union[EmbeddingArgs, DynamicEmbeddingArgs]]): **Required**.
            List of embedding arguments.
        item_feature_name (str): **Required**. Item feature name.
        contextual_feature_names (List[str]): **Required**. List of contextual feature names.
        action_feature_name (Optional[str]): Action feature name. Default: None.
        max_num_candidates (int): Maximum number of candidates. Default: 0.
        num_generated_batches (int): Number of random batches to pre-generate. Default: 100.
    """

    feature_args: List[FeatureArgs]
    embedding_args: List[Union[EmbeddingArgs, DynamicEmbeddingArgs]]
    item_feature_name: str
    contextual_feature_names: List[str]
    action_feature_name: Optional[str] = None
    max_num_candidates: int = 0
    num_generated_batches: int = 100


@gin.configurable
@dataclass
class NetworkArgs:
    """Network Architecture Configuration.

    Neural network architecture parameters.

    Attributes:
        num_layers (int): **Required**. Number of layers.
        hidden_size (int): **Required**. Hidden layer size.
        num_attention_heads (int): **Required**. Number of attention heads.
        kv_channels (int): **Required**. Key-value channels.
        hidden_dropout (float): Hidden layer dropout rate. Default: 0.2.
        norm_epsilon (float): Normalization epsilon. Default: 1e-5.
        is_causal (bool): Use causal attention mask. Default: True.
        dtype_str (str): Data type: "bfloat16" or "float16". Default: "bfloat16".
        kernel_backend (str): Kernel backend: "cutlass", "triton", or "pytorch".
            Default: "cutlass".
        target_group_size (int): Target group size. Default: 1.
        num_position_buckets (int): Number of position buckets. Default: 8192.
        recompute_input_layernorm (bool): Recompute input layer normalization. Default: False.
        recompute_input_silu (bool): Recompute input SiLU activation. Default: False.
        item_embedding_dim (int): Item embedding dimension. Default: -1.
        contextual_embedding_dim (int): Contextual embedding dimension. Default: -1.
        scaling_seqlen (int): Scaling sequence length. By default, the max sequence length in the batch is used. Default: -1.
        embedding_backend (str): Embedding backend. Default: None.
        disable_contextual_mask (bool): Whether to disable contextual mask. Default: False.
    """

    num_layers: int
    hidden_size: int
    num_attention_heads: int
    kv_channels: int

    hidden_dropout: float = 0.2
    norm_epsilon: float = 1e-5
    is_causal: bool = True

    dtype_str: str = "bfloat16"

    kernel_backend: str = "cutlass"
    target_group_size: int = 1

    num_position_buckets: int = 8192

    recompute_input_layernorm: bool = False
    recompute_input_silu: bool = False

    item_embedding_dim: int = -1
    contextual_embedding_dim: int = -1

    scaling_seqlen: int = -1
    embedding_backend: Optional[str] = None

    disable_contextual_mask: bool = False

    # Inference backbone. Training examples continue to construct HSTU models.
    backbone: str = "hstu"
    transformer_ffn_dim: Optional[int] = None
    # Run the Transformer projections as FP8 DeepGEMM GEMMs (needs bf16, no export).
    transformer_fp8_linear: bool = False
    # Transformer attention: "sdpa" (padded reference) or "fa4" (FlashAttention 4).
    transformer_attention: str = "sdpa"

    def __post_init__(self):
        assert self.dtype_str in [
            "bfloat16",
            "float16",
        ], "Only support bfloat16 and float16 precision for Network."

        assert self.kernel_backend.lower() in ["cutlass", "triton", "pytorch"]
        if self.backbone not in ("hstu", "transformer"):
            raise ValueError(f"Unknown inference backbone: {self.backbone}")
        if self.transformer_fp8_linear and self.backbone != "transformer":
            raise ValueError("transformer_fp8_linear requires the transformer backbone")
        if self.transformer_attention not in ("sdpa", "fa4"):
            raise ValueError(
                f"Unknown transformer attention: {self.transformer_attention}"
            )
        if self.transformer_attention != "sdpa" and self.backbone != "transformer":
            raise ValueError("transformer_attention requires the transformer backbone")


@gin.configurable
@dataclass
class MixedPrecisionArgs:
    """Optional Hopper FP8 settings for HSTU training and inference."""

    up_projection_precision: Literal["fp8"] | None = None
    down_projection_precision: Literal["fp8"] | None = None
    projection_scaling_mode: Literal["row-wise"] = "row-wise"
    attention_quant_mode: int = -1

    def __post_init__(self) -> None:
        if self.projection_scaling_mode != "row-wise":
            raise ValueError('projection_scaling_mode must be "row-wise"')


@gin.configurable
@dataclass
class OptimizerArgs:
    """Optimizer Configuration.

    Optimizer-related parameters.

    Attributes:
        optimizer_str (str): **Required**. Optimizer name.
        learning_rate (float): **Required**. Learning rate.
        adam_beta1 (float): Adam optimizer beta1 parameter. Default: 0.9.
        adam_beta2 (float): Adam optimizer beta2 parameter. Default: 0.999.
        adam_eps (float): Adam optimizer epsilon parameter. Default: 1e-8.
    """

    optimizer_str: str
    learning_rate: float
    adam_beta1: float = 0.9
    adam_beta2: float = 0.999
    adam_eps: float = 1e-8


@gin.configurable
@dataclass
class TensorModelParallelArgs:
    """Tensor Model Parallelism Configuration.

    Tensor model parallelism settings.

    Attributes:
        tensor_model_parallel_size (int): Tensor model parallel size (number of GPUs
            for model sharding). Default: 1.

    Note:
        The data parallel size is deduced based on the world_size and
        tensor_model_parallel_size.
    """

    tensor_model_parallel_size: int = 1


@gin.configurable
@dataclass
class RankingArgs:
    """Ranking Task Configuration.

    Configuration specific to ranking tasks.

    Attributes:
        prediction_head_arch (List[int]): **Required**. Prediction head architecture
            (list of layer sizes). Default: None.
        prediction_head_act_type (str): Prediction head activation type: "relu" or "gelu".
            Default: "relu".
        prediction_head_bias (bool): Whether to use bias in prediction head. Default: True.
        num_tasks (int): Number of tasks (for multi-task learning). Default: 1.
        eval_metrics (Tuple[str, ...]): Evaluation metrics tuple. Default: ("AUC",).
    """

    prediction_head_arch: List[int] = cast(List[int], None)
    prediction_head_act_type: str = "relu"
    prediction_head_bias: bool = True
    num_tasks: int = 1
    eval_metrics: Tuple[str, ...] = ("AUC",)

    def __post_init__(self):
        assert (
            self.prediction_head_arch is not None
        ), "Please provide prediction head arch for ranking model"
        if isinstance(self.prediction_head_act_type, str):
            assert self.prediction_head_act_type.lower() in [
                "relu",
                "gelu",
            ], "prediction_head_act_type should be in ['relu', 'gelu']"
        self.eval_metrics = tuple(metric.upper() for metric in self.eval_metrics)
        for metric in self.eval_metrics:
            assert metric in [
                "AUC",
                "NDCG",
                "HR",
            ], "eval_metrics should be in ['AUC', 'NDCG', 'HR']"


@gin.configurable
@dataclass
class RetrievalArgs:
    """Retrieval Task Configuration.

    Configuration specific to retrieval tasks.

    Attributes:
        num_negatives (int): Number of negative samples. Default: -1.
        temperature (float): Temperature parameter for similarity scoring. Default: 0.05.
        l2_norm_eps (float): Epsilon value for L2 normalization. Default: 1e-6.
        eval_metrics (Tuple[str, ...]): Evaluation metrics tuple (Hit Rate, NDCG).
            Default: ("HR@10", "NDCG@10").
    """

    ### retrieval
    num_negatives: int = -1
    temperature = 0.05
    l2_norm_eps = 1e-6
    eval_metrics: Tuple[str, ...] = ("HR@10", "NDCG@10")
