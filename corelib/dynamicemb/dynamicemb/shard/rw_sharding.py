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

# pyre-strict

import logging
import warnings
import weakref
from dataclasses import replace
from functools import partial
from itertools import accumulate
from typing import Any, Dict, List, Optional, Tuple, Union

import torch
from fbgemm_gpu.split_table_batched_embeddings_ops_training import (
    SplitTableBatchedEmbeddingBagsCodegen,
)
from fbgemm_gpu.tbe.ssd.training import SSDTableBatchedEmbeddingBags
from packaging.version import Version
from torch import distributed as dist
from torchrec.distributed.embedding_kernel import BaseEmbedding
from torchrec.distributed.embedding_lookup import (
    GroupedEmbeddingsLookup as _GroupedEmbeddingsLookup,
)
from torchrec.distributed.embedding_lookup import (
    GroupedPooledEmbeddingsLookup as _GroupedPooledEmbeddingsLookup,
)
from torchrec.distributed.embedding_sharding import (
    BaseSparseFeaturesDist,
    EmbeddingShardingInfo,
)
from torchrec.distributed.embedding_types import (
    BaseEmbeddingLookup,
    BaseGroupedFeatureProcessor,
    EmbeddingComputeKernel,
    GroupedEmbeddingConfig,
)
from torchrec.distributed.sharding.rw_sequence_sharding import (
    RwSequenceEmbeddingDist,
    RwSequenceEmbeddingSharding,
)
from torchrec.distributed.sharding.rw_sharding import RwPooledEmbeddingSharding
from torchrec.distributed.types import QuantizedCommCodecs, ShardingEnv, ShardingType
from torchrec.sparse.jagged_tensor import KeyedJaggedTensor

import torchrec

from ..batched_dynamicemb_compute_kernel import (
    BatchedDynamicEmbedding,
    BatchedDynamicEmbeddingBag,
)
from ..batched_dynamicemb_tables import BatchedDynamicEmbeddingTablesV2
from ..dynamicemb_config import (
    AUTO_OUTPUT_DIST,
    HIERARCHICAL_OUTPUT_DIST,
    TORCHREC_OUTPUT_DIST,
    DynamicEmbScoreStrategy,
    DynamicEmbTableOptions,
    get_eviction_score_strategy,
)
from ..score.kjt import get_scores
from .hier_output_dist import (
    HierDist,
    RwRequesterPooledEmbeddingDist,
    RwSequenceHierEmbeddingDist,
)
from .input_dist import RwRequesterPooledInputDist, RwSparseFeaturesDist
from .resolved_input import ResolvedEmbeddingInput


def dist_type_per_feature(
    sharding_infos: List[EmbeddingShardingInfo],
) -> Dict[str, str]:
    """The key -> rank rule each feature's keys are distributed by.

    Per feature, not per sharding, because the bucketize kernel reads it per
    feature (``dist_type_per_feature[t]`` in
    ``src/sparse_block_bucketize_features.cu``). Two tables grouped into one
    sharding may legitimately pick different rules, and nothing downstream
    needs them to agree.

    A DynamicEmb table always carries its rule, inside the
    ``DynamicEmbTableOptions`` the planner puts into ``fused_params`` (via
    ``DynamicEmbParameterSharding.get_additional_fused_params``). A plain
    TorchRec table carries none and gets ``continuous``, which is what TorchRec's
    own bucketizer does -- but a DynamicEmb table must never land there, so one
    arriving without options raises instead. ``continuous`` places a key by range
    and rewrites the index on the way in (``new_idx = idx % blk_size``), so what
    the table stores is not a global key; `incremental_dump`, `replay_increment`
    and the checkpoint loader all refuse such a table. Falling back to it would
    turn a missing setting into a table that silently cannot be dumped
    incrementally or reloaded.
    """
    per_feature: Dict[str, str] = {}
    for info in sharding_infos:
        fused_params = info.fused_params
        options = fused_params.get("dynamicemb_options") if fused_params else None
        if options is not None:
            dist_type = options.dist_type
        elif (
            info.param_sharding.compute_kernel
            == EmbeddingComputeKernel.CUSTOMIZED_KERNEL.value
        ):
            raise ValueError(
                f"DynamicEmb table {info.embedding_config.name!r} reached "
                "sharding without DynamicEmbTableOptions, so its dist_type is "
                "unknown. DynamicEmbeddingShardingPlanner puts the options on "
                "the DynamicEmbParameterSharding it builds; a plan built "
                "another way has to carry them too. dist_type must be "
                "'roundrobin', 'hash_roundrobin' or 'hash_bucket'."
            )
        else:
            dist_type = "continuous"
        for feature_name in info.embedding_config.feature_names:
            per_feature[feature_name] = dist_type
    return per_feature


def routing_params_per_feature(
    sharding_infos: List[EmbeddingShardingInfo],
) -> Dict[str, Tuple[int, int, int]]:
    """Per feature, the ``(global_capacity, bucket_capacity, max_capacity)`` of its rule.

    The ``hash_bucket`` rule sends a key to the shard holding its global
    bucket, ``(hash % global_capacity) // shard_capacity``
    (:func:`~dynamicemb.key_ownership.owning_shard`), so the kernel needs
    ``global_capacity`` and ``shard_capacity`` per feature, next to
    ``dist_type_per_feature``. The first two numbers here are what
    :func:`~dynamicemb.shard.input_dist.routing_param_tensors` derives the shard
    capacity from -- the way the host rule does -- and ``max_capacity`` (this
    shard's size at plan time) is what it checks that derivation against. All
    three come from the ``DynamicEmbTableOptions`` the planner put into
    ``fused_params``. A feature under any other rule gets ``(0, 0, 0)``, which the
    kernel never reads.

    A ``hash_bucket`` table without those options has no rule to
    route by -- a plan built without ``DynamicEmbeddingShardingPlanner`` -- and
    raises rather than route by a modulus the table does not hash with.
    """
    per_feature: Dict[str, Tuple[int, int, int]] = {}
    for info in sharding_infos:
        fused_params = info.fused_params
        options = fused_params.get("dynamicemb_options") if fused_params else None
        params = (0, 0, 0)
        if options is not None and options.dist_type == "hash_bucket":
            if (
                options.global_capacity is None
                or options.bucket_capacity is None
                or options.max_capacity is None
            ):
                raise ValueError(
                    f"DynamicEmb table {info.embedding_config.name!r} uses "
                    "dist_type 'hash_bucket' but its options carry no "
                    "global_capacity / bucket_capacity / max_capacity. "
                    "DynamicEmbeddingShardingPlanner sets all three from "
                    "num_embeddings and bucket_capacity; a plan built another "
                    "way has to (see get_global_table_capacity)."
                )
            params = (
                int(options.global_capacity),
                int(options.bucket_capacity),
                int(options.max_capacity),
            )
        for feature_name in info.embedding_config.feature_names:
            per_feature[feature_name] = params
    return per_feature


def sharding_takes_scores(sharding_infos: List[EmbeddingShardingInfo]) -> bool:
    """Whether the tables of one sharding take a score per key.

    The collection has settled that its DynamicEmb tables all do or none does
    (:func:`~dynamicemb.shard.per_key_score.collect_per_key_score`), so any one
    table that does says the sharding's input carries scores. A table that is
    not DynamicEmb's has no options, and no say.
    """
    for info in sharding_infos:
        options = (info.fused_params or {}).get("dynamicemb_options")
        if options is not None and options.takes_score_per_key:
            return True
    return False


def sharding_has_dynamic_tables(sharding_infos: List[EmbeddingShardingInfo]) -> bool:
    return any(
        info.param_sharding.compute_kernel
        == EmbeddingComputeKernel.CUSTOMIZED_KERNEL.value
        for info in sharding_infos
    )


class _DynamicLookupMixin(torch.nn.Module):
    _emb_modules: torch.nn.ModuleList
    _feature_splits: List[int]
    _feature_processor: Optional[BaseGroupedFeatureProcessor]

    def _prefetch_raw(self, features, forward_stream):
        raise NotImplementedError

    def register_optim_state_tracker_fn(self, record_fn):
        if record_fn is None:
            self.optim_state_tracker_fn = None
            return

        def track(features, values, emb_op):
            if isinstance(features, ResolvedEmbeddingInput):
                features = features.original_features()
            return record_fn(features, values, emb_op)

        self.optim_state_tracker_fn = track

    def __init__(self, grouped_configs, *args, **kwargs) -> None:
        processor = kwargs.get("feature_processor")
        self._input_processor_flags = [
            config.compute_kernel == EmbeddingComputeKernel.CUSTOMIZED_KERNEL
            and config.has_feature_processor
            and isinstance(processor, BaseGroupedFeatureProcessor)
            for config in grouped_configs
        ]
        lookup_configs = [
            replace(config, has_feature_processor=False) if flag else config
            for config, flag in zip(grouped_configs, self._input_processor_flags)
        ]
        super().__init__(lookup_configs, *args, **kwargs)
        self._per_key_score: bool = any(
            isinstance(emb_op, (BatchedDynamicEmbedding, BatchedDynamicEmbeddingBag))
            and emb_op.emb_module.per_key_score
            for emb_op in self._emb_modules
        )

    @property
    def resolves_input_dist(self) -> bool:
        return any(
            isinstance(emb, (BatchedDynamicEmbedding, BatchedDynamicEmbeddingBag))
            and emb.resolves_input_dist
            for emb in self._emb_modules
        )

    def resolve_input(self, features: KeyedJaggedTensor) -> KeyedJaggedTensor:
        groups = features.split(self._feature_splits)
        resolved = []
        try:
            for emb, group, processed in zip(
                self._emb_modules, groups, self._input_processor_flags
            ):
                if processed:
                    assert self._feature_processor is not None
                    group = self._feature_processor(group)
                    weights = group.weights_or_none()
                    if (
                        torch.is_grad_enabled()
                        and self.training
                        and emb._config.is_weighted
                        and weights is not None
                        and weights.requires_grad
                    ):
                        raise ValueError(
                            "pooling_weights with requires_grad=True is not supported"
                        )
                with torch.no_grad():
                    resolved.append(
                        emb.resolve_input(group)
                        if isinstance(
                            emb, (BatchedDynamicEmbedding, BatchedDynamicEmbeddingBag)
                        )
                        else group
                    )
            if not any(isinstance(group, ResolvedEmbeddingInput) for group in resolved):
                return features
            if len(resolved) == 1:
                return resolved[0]
            return ResolvedEmbeddingInput.from_groups(
                features,
                resolved,
                self._feature_splits,
                recompute_lengths=any(self._input_processor_flags),
            )
        except BaseException:
            for group in resolved:
                state = getattr(group, "prefetch_state", None)
                if state is not None:
                    state.release()
            raise

    def prefetch(
        self,
        sparse_features: KeyedJaggedTensor,
        forward_stream: Optional[torch.cuda.Stream] = None,
    ) -> None:
        if not self._per_key_score and not isinstance(
            sparse_features, ResolvedEmbeddingInput
        ):
            return self._prefetch_raw(sparse_features, forward_stream)
        features_by_group = sparse_features.split(self._feature_splits)
        for emb_op, features in zip(self._emb_modules, features_by_group):
            if isinstance(
                emb_op, (BatchedDynamicEmbedding, BatchedDynamicEmbeddingBag)
            ):
                emb_op.prefetch(features, forward_stream)
            elif hasattr(emb_op.emb_module, "prefetch"):
                emb_op.emb_module.prefetch(
                    indices=features.values(),
                    offsets=features.offsets(),
                    forward_stream=forward_stream,
                )


def built_output_dist(kind: str) -> str:
    """Output dist ``kind`` as this build of DynamicEmb runs it: ``"auto"`` is
    ``"hierarchical"`` when the build has it (``HierOutputDist``, which needs
    NCCL >= 2.30.7), else TorchRec's dists (with a warning);
    ``"hierarchical"`` raises ``ImportError`` when it does not."""
    import dynamicemb_extensions

    built = hasattr(dynamicemb_extensions, "HierOutputDist")
    if kind == AUTO_OUTPUT_DIST:
        if built:
            return HIERARCHICAL_OUTPUT_DIST
        warnings.warn(
            'output_dist="auto": DynamicEmb was built without NCCL >= 2.30.7, so '
            "without its hierarchical dist; using TorchRec's dists"
        )
        return TORCHREC_OUTPUT_DIST
    if kind == HIERARCHICAL_OUTPUT_DIST and not built:
        raise ImportError(
            'output_dist="hierarchical" needs dynamicemb built against NCCL >= 2.30.7 '
            "(this build has no hierarchical dist; set NCCL_HOME to a newer NCCL "
            'and rebuild, or use "auto")'
        )
    return kind


def output_dist_options(
    sharding_infos: List[EmbeddingShardingInfo],
) -> Optional[DynamicEmbTableOptions]:
    """The options of the sharding's DynamicEmb tables, which must agree on
    ``output_dist``, ``output_dist_capacity`` and ``node_dedup``: one output
    dist serves the whole sharding. None when the sharding has no DynamicEmb
    table (plain TorchRec tables do not vote)."""
    voters = [
        info.fused_params["dynamicemb_options"]
        for info in sharding_infos
        if (info.fused_params or {}).get("dynamicemb_options") is not None
    ]
    choices = [
        (options.output_dist, options.output_dist_capacity, options.node_dedup)
        for options in voters
    ]
    for choice in choices[1:]:
        if choice != choices[0]:
            raise ValueError(
                "The DynamicEmb tables of one row-wise sharding must agree on "
                "output_dist, output_dist_capacity and node_dedup; one table has "
                f"{choices[0]}, another {choice}."
            )
    return voters[0] if voters else None


class GroupedEmbeddingsLookup(_DynamicLookupMixin, _GroupedEmbeddingsLookup):
    def _create_embedding_kernel(
        self,
        config: GroupedEmbeddingConfig,
        pg: Optional[dist.ProcessGroup],
        device: Optional[torch.device],
        env: Optional[ShardingEnv] = None,
    ) -> BaseEmbedding:
        if config.compute_kernel is not EmbeddingComputeKernel.CUSTOMIZED_KERNEL:
            """
            fallback to base class
            """
            if Version(torchrec.__version__) < Version("1.5.0"):
                return super()._create_embedding_kernel(
                    config=config, pg=pg, device=device
                )
            return super()._create_embedding_kernel(
                config=config, pg=pg, device=device, env=env
            )
        else:
            self._need_prefetch = True
            return BatchedDynamicEmbedding(
                config=config,
                pg=pg,
                device=device,
            )

    def _prefetch_raw(
        self,
        sparse_features: KeyedJaggedTensor,
        forward_stream: Optional[torch.cuda.Stream] = None,
    ) -> None:
        """TorchRec's, but a DynamicEmb group's tables also get its keys'
        weights, their frequency counters, and the keys' scores where the
        tables take a score per key, as its forward gives them. TorchRec
        passes keys and offsets alone. Under the prefetch pipelines the LFU
        scores and admission counters would then differ from the plain loop's
        wherever weights count occurrences: index dedup's (whatever the
        output dist); and tables that take a score per key refuse a prefetch
        without the scores."""
        if not self._need_prefetch:
            return
        for emb_op, features in zip(
            self._emb_modules, self._group_features(sparse_features)
        ):
            emb = emb_op.emb_module
            if isinstance(emb, BatchedDynamicEmbeddingTablesV2):
                emb.prefetch(
                    features.values().to(emb.index_type),
                    features.offsets().long(),
                    forward_stream=forward_stream,
                    frequency_counters=features.weights_or_none(),
                    scores=get_scores(features) if emb.per_key_score else None,
                )
                continue
            if (
                isinstance(
                    emb,
                    (
                        SplitTableBatchedEmbeddingBagsCodegen,
                        SSDTableBatchedEmbeddingBags,
                    ),
                )
                and not emb.prefetch_pipeline
            ):
                logging.error(
                    f"Invalid setting on {type(emb)} modules. prefetch_pipeline must "
                    "be set to True.\nIf you don't turn on prefetch_pipeline, cache "
                    "locations might be wrong in backward and can cause wrong results.\n"
                )
            if hasattr(emb, "prefetch"):
                emb.prefetch(
                    indices=features.values(),
                    offsets=features.offsets(),
                    forward_stream=forward_stream,
                )

    def _group_features(
        self, sparse_features: KeyedJaggedTensor
    ) -> List[KeyedJaggedTensor]:
        """The features of each lookup group."""
        return sparse_features.split(self._feature_splits)


class HierGroupedEmbeddingsLookup(GroupedEmbeddingsLookup):
    """The lookup of a sharding on the hierarchical dist. A call takes that
    path when its KJT is the one its input dist returned, whatever the
    module's mode. For such a call each group writes its rows straight into
    the call's rows of ``op.lookup_rows``, through the tables'
    ``output_alloc``. The groups' outputs come back as those rows, without a
    copy (``HierDist.lookup``). See docs/hier_output_dist.md, section
    7.4.
    """

    def __init__(
        self,
        grouped_configs: List[GroupedEmbeddingConfig],
        hier: HierDist,
        pg: Optional[dist.ProcessGroup] = None,
        device: Optional[torch.device] = None,
    ) -> None:
        super().__init__(grouped_configs=grouped_configs, pg=pg, device=device)
        self._hier = hier
        for module in self._emb_modules:
            emb = module.emb_module
            if emb.output_dtype != hier.dtype:
                raise ValueError(
                    f"A lookup group outputs {emb.output_dtype} and the "
                    f"hierarchical dist's rows are {hier.dtype}: give the tables "
                    "of the sharding one output_dtype."
                )
            emb.output_alloc = hier.lookup_buffer

    def forward(self, sparse_features: KeyedJaggedTensor) -> torch.Tensor:
        if not self._hier.owns(sparse_features):
            return super().forward(sparse_features)
        look_ups = [
            partial(self._look_up, emb_op, features)
            for emb_op, features in zip(
                self._emb_modules, self._group_features(sparse_features)
            )
        ]
        return self._hier.lookup(sparse_features, look_ups)

    def _look_up(self, emb_op, features: KeyedJaggedTensor) -> torch.Tensor:
        lookup = emb_op(features)
        # TorchRec's model delta tracker, from TorchRec 1.5 on. It reads the
        # rows in the keys' order.
        tracker = getattr(self, "optim_state_tracker_fn", None)
        if tracker is not None:
            tracker(features, self._hier.in_key_order(lookup).view(-1), emb_op)
        return lookup


class _HierRowWiseSharding:
    def _init_customized_distributor(
        self, sharding_infos: List[EmbeddingShardingInfo], *, enable_hier: bool = True
    ) -> None:
        self._dist_type_per_feature: Dict[str, str] = dist_type_per_feature(
            sharding_infos
        )
        self._routing_params_per_feature: Dict[
            str, Tuple[int, int, int]
        ] = routing_params_per_feature(sharding_infos)
        self._per_key_score: bool = sharding_takes_scores(sharding_infos)
        self._has_dynamic_tables: bool = sharding_has_dynamic_tables(sharding_infos)
        self._input_postprocessor = None
        self._hier: Optional[HierDist] = None
        if not enable_hier:
            return
        options = output_dist_options(sharding_infos)
        if (
            options is None
            or built_output_dist(options.output_dist) != HIERARCHICAL_OUTPUT_DIST
        ):
            return
        if options.output_dist_capacity is None:
            # "auto" alone gets here without one: "hierarchical" needs it
            # (DynamicEmbTableOptions).
            warnings.warn(
                f'output_dist="{options.output_dist}" without output_dist_capacity; '
                "using TorchRec's dists"
            )
            return
        self._hier = self._hier_dist(sharding_infos, options)

    def _postprocess_input(self, features: KeyedJaggedTensor) -> KeyedJaggedTensor:
        if self._input_postprocessor is None:
            return features
        return self._input_postprocessor(features)

    def _hier_dist(
        self,
        sharding_infos: List[EmbeddingShardingInfo],
        options: DynamicEmbTableOptions,
    ) -> Optional[HierDist]:
        """The hierarchical dist of ``output_dist="hierarchical"`` (or
        ``"auto"``), or None (with a warning) where it does not apply and the
        sharding stays on TorchRec's dists. Tables that take a score per key
        (``PRECISE_CUSTOMIZED``) raise ValueError under ``"hierarchical"`` and
        stay on TorchRec's dists under ``"auto"``. Decided from the sharding
        alone, so the same on every rank."""
        asked = options.output_dist
        why = None
        if self._pg.size() == 1:
            why = "the sharding has one rank"
        elif len({info.embedding_config.embedding_dim for info in sharding_infos}) != 1:
            why = "the sharding has multiple embedding dimensions"
        elif self._has_feature_processor:
            why = "the sharding has feature processors"
        elif any(
            info.param_sharding.compute_kernel
            != EmbeddingComputeKernel.CUSTOMIZED_KERNEL.value
            for info in sharding_infos
        ):
            why = "the sharding has tables that are not DynamicEmb tables"
        if why is not None:
            warnings.warn(
                f'output_dist="{asked}" does not apply here ({why}); '
                "using TorchRec's dists"
            )
            return None
        if self._per_key_score:
            # A key crosses it with one float32 weight, which a proxy adds up
            # over the key's occurrences, and nothing beside it: an int64
            # score, the largest of the key's occurrences', has no way through.
            refusal = (
                "it does not carry a score per key (the tables' score_strategy "
                "PRECISE_CUSTOMIZED)"
            )
            if asked == HIERARCHICAL_OUTPUT_DIST:
                raise ValueError(
                    f'output_dist="{asked}": {refusal}; use '
                    f'output_dist="{TORCHREC_OUTPUT_DIST}"'
                )
            warnings.warn(f'output_dist="{asked}": {refusal}; using TorchRec\'s dists')
            return None
        # The rows of the lookup output: an EmbeddingCollection's tables share
        # one dim, and the lookup casts to the sharder's output_dtype (fp32 by
        # default).
        info = sharding_infos[0]
        output_dtype = (info.fused_params or {}).get("output_dtype", torch.float32)
        if hasattr(output_dtype, "as_dtype"):  # an fbgemm SparseType
            output_dtype = output_dtype.as_dtype()
        # The table of each feature, in the sharding's feature order: across
        # nodes a key is its table and value.
        tables = [
            table_idx
            for table_idx, table in enumerate(self.embedding_tables())
            for _ in table.feature_names
        ]
        # A clipping table clamps each looked-up row's gradient before the
        # per-key sum, so every row TorchRec's dists send must cross on its
        # own: node dedup off, and the sharder's index dedup on (HierDist.setup).
        clipping = any(
            (sharding_info.fused_params or {}).get("gradient_clipping", False)
            for sharding_info in sharding_infos
        )
        return HierDist(
            self._pg,
            self._get_num_features(),
            info.embedding_config.embedding_dim,
            output_dtype,
            options.output_dist_capacity,
            asked=asked,
            tables=tables,
            node_dedup=options.node_dedup and not clipping,
            # the lookup groups (HierGroupedEmbeddingsLookup's), in the
            # sharding's feature order
            groups=[
                config.num_features() for config in self._grouped_embedding_configs
            ],
            clipping=clipping,
        )


class RwSequenceDynamicEmbeddingSharding(
    _HierRowWiseSharding, RwSequenceEmbeddingSharding
):
    """
    Shards sequence (unpooled) row-wise, i.e.. a given embedding table is evenly
    distributed by rows and table slices are placed on all ranks.
    """

    def __init__(
        self,
        sharding_infos: List[EmbeddingShardingInfo],
        env: ShardingEnv,
        device: Optional[torch.device] = None,
        need_pos: bool = False,
        qcomm_codecs_registry: Optional[Dict[str, QuantizedCommCodecs]] = None,
        device_type_from_sharding_infos: Optional[Union[str, Tuple[str, ...]]] = None,
    ) -> None:
        super().__init__(
            sharding_infos=sharding_infos,
            env=env,
            device=device,
            need_pos=need_pos,
            qcomm_codecs_registry=qcomm_codecs_registry,
            device_type_from_sharding_infos=device_type_from_sharding_infos,
        )

        self._init_customized_distributor(sharding_infos)

    def create_input_dist(
        self,
        device: Optional[torch.device] = None,
    ) -> BaseSparseFeaturesDist[KeyedJaggedTensor]:
        num_features = self._get_num_features()
        feature_hash_sizes = self._get_feature_hash_sizes()
        return RwSparseFeaturesDist(
            pg=self._pg,
            num_features=num_features,
            feature_hash_sizes=feature_hash_sizes,
            device=device if device is not None else self._device,
            is_sequence=True,
            has_feature_processor=self._has_feature_processor,
            need_pos=False,
            dist_types=[
                self._dist_type_per_feature[name] for name in self.feature_names()
            ],
            routing_params=[
                self._routing_params_per_feature[name] for name in self.feature_names()
            ],
            per_key_score=self._per_key_score,
            input_postprocessor=(
                self._postprocess_input if self._has_dynamic_tables else None
            ),
            hier=self._hier,
        )

    def create_lookup(
        self,
        device: Optional[torch.device] = None,
        fused_params: Optional[Dict[str, Any]] = None,
        feature_processor: Optional[BaseGroupedFeatureProcessor] = None,
    ) -> BaseEmbeddingLookup:
        device = device if device is not None else self._device
        if self._hier is not None:
            lookup = HierGroupedEmbeddingsLookup(
                self._grouped_embedding_configs, self._hier, self._pg, device
            )
        else:
            lookup = GroupedEmbeddingsLookup(
                grouped_configs=self._grouped_embedding_configs,
                pg=self._pg,
                device=device,
            )
        self._input_postprocessor = lookup.resolve_input
        return lookup

    def create_output_dist(
        self,
        device: Optional[torch.device] = None,
    ):
        if self._hier is not None:
            return RwSequenceHierEmbeddingDist(
                self._hier,
                self._pg,
                self._get_num_features(),
                device if device is not None else self._device,
                qcomm_codecs_registry=self.qcomm_codecs_registry,
            )
        return super().create_output_dist(device)


class GroupedPooledEmbeddingsLookup(
    _DynamicLookupMixin, _GroupedPooledEmbeddingsLookup
):
    def _prefetch_raw(self, features, forward_stream):
        return _GroupedPooledEmbeddingsLookup.prefetch(self, features, forward_stream)
    def _create_embedding_kernel(
        self,
        config: GroupedEmbeddingConfig,
        device: Optional[torch.device],
        pg: Optional[dist.ProcessGroup],
        sharding_type: Optional[ShardingType],
        env: Optional[ShardingEnv] = None,
    ) -> BaseEmbedding:
        if config.compute_kernel is not EmbeddingComputeKernel.CUSTOMIZED_KERNEL:
            """
            fallback to base class
            """
            if Version(torchrec.__version__) < Version("1.5.0"):
                return super()._create_embedding_kernel(
                    config, device, pg, sharding_type
                )
            return super()._create_embedding_kernel(
                config, device, pg, sharding_type, env
            )
        else:
            return BatchedDynamicEmbeddingBag(
                config=config,
                pg=pg,
                device=device,
                sharding_type=sharding_type,
            )


class RequesterPooledEmbeddingsLookup(GroupedPooledEmbeddingsLookup):
    """Use the same tables and optimizer for owner-row and owner-pooled calls."""

    def __init__(self, hier, lookup_by_features, **kwargs):
        # TorchRec's pooled lookup receives no requester frequency counters.
        # An LFU group still needs occurrence counts after the requester
        # deduplicates. An admission-only group counts each owner-unique key.
        for config in kwargs["grouped_configs"]:
            config.fused_params["admission_counts_occurrences"] = False
        super().__init__(**kwargs)
        self._lookup_by_features = lookup_by_features
        if hier is not None:
            for module in self._emb_modules:
                emb = module.emb_module
                if emb.output_dtype != hier.dtype:
                    raise ValueError(
                        "Hierarchical pooling requires one lookup output dtype"
                    )
                emb.output_alloc = hier.lookup_buffer

    def forward(self, features):
        lookup_rows = self._lookup_by_features.get(features)
        if lookup_rows is None:
            return super().forward(features)
        groups = (
            [features]
            if len(self._emb_modules) == 1
            else features.split(self._feature_splits)
        )
        lookups = [
            partial(
                module.emb_module,
                indices=group.values().long(),
                offsets=group.offsets().long(),
                frequency_counters=group.weights_or_none(),
                unpooled=True,
                prefetch_state=getattr(group, "prefetch_state", None),
            )
            for module, group in zip(self._emb_modules, groups)
        ]
        return lookup_rows(features, lookups)


class RwPooledDynamicEmbeddingSharding(_HierRowWiseSharding, RwPooledEmbeddingSharding):
    def __init__(
        self,
        sharding_infos: List[EmbeddingShardingInfo],
        env: ShardingEnv,
        device: Optional[torch.device] = None,
        need_pos: bool = False,
        qcomm_codecs_registry: Optional[Dict[str, QuantizedCommCodecs]] = None,
        device_type_from_sharding_infos: Optional[Union[str, Tuple[str, ...]]] = None,
        local_pooling: bool = False,
    ) -> None:
        super().__init__(
            sharding_infos=sharding_infos,
            env=env,
            device=device,
            need_pos=need_pos,
            qcomm_codecs_registry=qcomm_codecs_registry,
            device_type_from_sharding_infos=device_type_from_sharding_infos,
        )

        self._local_pooling = False
        self._init_customized_distributor(sharding_infos, enable_hier=local_pooling)
        if not local_pooling:
            return
        dims = {info.embedding_config.embedding_dim for info in sharding_infos}
        self._local_pooling = (
            len(dims) == 1
            and not self._per_key_score
            and not self._has_feature_processor
            and all(
                info.param_sharding.compute_kernel
                == EmbeddingComputeKernel.CUSTOMIZED_KERNEL.value
                and not (info.fused_params or {}).get("gradient_clipping", False)
                for info in sharding_infos
            )
        )
        if not self._local_pooling:
            warnings.warn(
                "Requester-side pooling requires uniform dimensions, DynamicEmb kernels, "
                "and tables without feature processors, per-key scores or gradient clipping; "
                "using owner-pooled distribution."
            )
            self._hier = None
            return
        self._dim = next(iter(dims))
        self._lookup_by_features = weakref.WeakKeyDictionary()

        options = [
            (info.fused_params or {}).get("dynamicemb_options")
            for info in sharding_infos
        ]
        self._frequency_counters = any(
            option
            and option.score_strategy is not None
            and get_eviction_score_strategy(option.score_strategy)
            == DynamicEmbScoreStrategy.LFU
            for option in options
        )

    def create_input_dist(
        self,
        device: Optional[torch.device] = None,
    ) -> BaseSparseFeaturesDist[KeyedJaggedTensor]:
        num_features = self._get_num_features()
        feature_hash_sizes = self._get_feature_hash_sizes()
        distributor = RwSparseFeaturesDist
        kwargs = {}
        if self._local_pooling:
            distributor = RwRequesterPooledInputDist
            kwargs = dict(
                table_offsets=torch.tensor(
                    [0, *accumulate(t.num_features() for t in self.embedding_tables())],
                    device=device if device is not None else self._device,
                    dtype=torch.int64,
                ),
                is_weighted=self._grouped_embedding_configs[0].is_weighted,
                frequency_counters=self._frequency_counters,
                hier=self._hier,
                lookup_by_features=self._lookup_by_features,
            )
        return distributor(
            pg=self._pg,
            num_features=num_features,
            feature_hash_sizes=feature_hash_sizes,
            device=device if device is not None else self._device,
            is_sequence=self._local_pooling,
            has_feature_processor=self._has_feature_processor,
            need_pos=self._need_pos,
            dist_types=[
                self._dist_type_per_feature[name] for name in self.feature_names()
            ],
            routing_params=[
                self._routing_params_per_feature[name] for name in self.feature_names()
            ],
            per_key_score=self._per_key_score,
            input_postprocessor=(
                self._postprocess_input
                if self._has_dynamic_tables and not self._local_pooling
                else None
            ),
            **kwargs,
        )

    def create_lookup(
        self,
        device: Optional[torch.device] = None,
        fused_params: Optional[Dict[str, Any]] = None,
        feature_processor: Optional[BaseGroupedFeatureProcessor] = None,
    ) -> BaseEmbeddingLookup:
        if self._local_pooling:
            lookup = RequesterPooledEmbeddingsLookup(
                self._hier,
                self._lookup_by_features,
                grouped_configs=self._grouped_embedding_configs,
                pg=self._pg,
                device=device if device is not None else self._device,
                sharding_type=ShardingType.ROW_WISE,
            )
        else:
            lookup = GroupedPooledEmbeddingsLookup(
                grouped_configs=self._grouped_embedding_configs,
                pg=self._pg,
                device=device if device is not None else self._device,
                feature_processor=feature_processor,
                sharding_type=ShardingType.ROW_WISE,
            )
        self._input_postprocessor = lookup.resolve_input
        return lookup

    def create_output_dist(self, device=None):
        output = super().create_output_dist(device)
        if not self._local_pooling:
            return output
        sequence = RwSequenceEmbeddingDist(
            self._pg,
            self._get_num_features(),
            device if device is not None else self._device,
            qcomm_codecs_registry=self.qcomm_codecs_registry,
        )
        return RwRequesterPooledEmbeddingDist(self._hier, output, sequence, self._dim)
