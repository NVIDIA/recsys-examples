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

"""A kernel group takes frequency counters only if it evicts by LFU or admits.

The counters ride the KJT weights channel of a whole sharding, so every group of
the sharding is handed the slice for its own features -- including a group that
has no use for it, such as CUSTOMIZED tables next to LFU ones.
``BatchedDynamicEmbeddingTablesV2`` must drop them there, or a table that never
asked for frequencies would have them misread as scores.
"""

import logging
from unittest.mock import Mock, patch

import dynamicemb.batched_dynamicemb_tables as tables_module
import pytest
import torch
from dynamicemb import (
    DynamicEmbCheckMode,
    DynamicEmbPoolingMode,
    DynamicEmbScoreStrategy,
    DynamicEmbTableOptions,
    ProbabilisticAdmissionStrategy,
)
from dynamicemb.batched_dynamicemb_tables import BatchedDynamicEmbeddingTablesV2
from dynamicemb.score.kjt import ScoredKeyedJaggedTensor
from dynamicemb.shard.rw_sharding import GroupedPooledEmbeddingsLookup
from fbgemm_gpu.split_embedding_configs import EmbOptimType
from fbgemm_gpu.split_table_batched_embeddings_ops_training import (
    SplitTableBatchedEmbeddingBagsCodegen,
)
from torchrec.distributed.embedding_sharding import group_tables
from torchrec.distributed.embedding_types import (
    EmbeddingComputeKernel,
    ShardedEmbeddingTable,
)
from torchrec.distributed.types import BoundsCheckMode
from torchrec.sparse.jagged_tensor import KeyedJaggedTensor

CAPACITY = 1024
DIM = 8


@pytest.fixture
def device():
    torch.cuda.set_device(0)
    return torch.cuda.current_device()


def _make_module(
    score_strategy, device, admit_strategy=None, *, safe_check_mode=DynamicEmbCheckMode.IGNORE
) -> BatchedDynamicEmbeddingTablesV2:
    option = DynamicEmbTableOptions(
        dim=DIM,
        max_capacity=CAPACITY,
        init_capacity=CAPACITY,
        index_type=torch.int64,
        embedding_dtype=torch.float32,
        device_id=device,
        bucket_capacity=128,
        safe_check_mode=safe_check_mode,
        local_hbm_for_values=1024**3,
        score_strategy=score_strategy,
        admit_strategy=admit_strategy,
    )
    return BatchedDynamicEmbeddingTablesV2(
        table_options=[option],
        table_names=["t0"],
        feature_table_map=[0],
        pooling_mode=DynamicEmbPoolingMode.NONE,
        optimizer=EmbOptimType.SGD,
        learning_rate=0.1,
        stochastic_rounding=False,
        bounds_check_mode=BoundsCheckMode.NONE,
    )


def _batch(device):
    indices = torch.tensor([3, 5, 3, 9], dtype=torch.int64, device=device)
    offsets = torch.tensor([0, 4], dtype=torch.int64, device=device)
    # What the EC dedup attaches to the sharding's weights: float32, one per key.
    counters = torch.tensor([2.0, 1.0, 2.0, 7.0], dtype=torch.float32, device=device)
    return indices, offsets, counters


def _spy_prefetch(monkeypatch):
    """Record the ``frequencies`` each ``dynamicemb_prefetch`` call gets."""
    seen = []
    real = tables_module.dynamicemb_prefetch

    def spy(input_batch, *args, **kwargs):
        seen.append(input_batch.frequencies)
        return real(input_batch, *args, **kwargs)

    monkeypatch.setattr(tables_module, "dynamicemb_prefetch", spy)
    return seen


@pytest.mark.parametrize(
    "score_strategy",
    [
        DynamicEmbScoreStrategy.LFU,
        (DynamicEmbScoreStrategy.TIMESTAMP, DynamicEmbScoreStrategy.LFU),
        (DynamicEmbScoreStrategy.LFU, DynamicEmbScoreStrategy.TIMESTAMP),
    ],
)
def test_lfu_group_receives_counters(device, monkeypatch, score_strategy):
    module = _make_module(score_strategy, device)
    indices, offsets, counters = _batch(device)
    seen = _spy_prefetch(monkeypatch)

    module(indices, offsets, frequency_counters=counters)

    assert len(seen) == 1
    assert seen[0] is not None
    assert torch.equal(seen[0].cpu(), counters.cpu())


@pytest.mark.parametrize(
    "score_strategy",
    [
        DynamicEmbScoreStrategy.TIMESTAMP,
        DynamicEmbScoreStrategy.STEP,
        DynamicEmbScoreStrategy.CUSTOMIZED,
    ],
)
def test_non_lfu_group_drops_counters(device, monkeypatch, score_strategy):
    module = _make_module(score_strategy, device)
    if score_strategy == DynamicEmbScoreStrategy.CUSTOMIZED:
        module.set_score({"t0": 5})
    indices, offsets, counters = _batch(device)
    seen = _spy_prefetch(monkeypatch)

    module(indices, offsets, frequency_counters=counters)

    assert seen == [None]


def test_counters_absent_stay_absent(device, monkeypatch):
    module = _make_module(DynamicEmbScoreStrategy.LFU, device)
    indices, offsets, _ = _batch(device)
    seen = _spy_prefetch(monkeypatch)

    module(indices, offsets)

    assert seen == [None]


def test_prefetch_entry_point_filters_too(device, monkeypatch):
    """``prefetch`` is public and called directly by pipelines, not only via forward."""
    module = _make_module(DynamicEmbScoreStrategy.TIMESTAMP, device)
    indices, offsets, counters = _batch(device)
    seen = _spy_prefetch(monkeypatch)

    module.prefetch(indices, offsets, frequency_counters=counters)

    assert seen == [None]


def test_admitting_group_receives_counters(device, monkeypatch):
    """A group that admits needs the counters even when it does not evict by LFU."""
    module = _make_module(
        DynamicEmbScoreStrategy.TIMESTAMP,
        device,
        admit_strategy=ProbabilisticAdmissionStrategy(1.0),
    )
    indices, offsets, counters = _batch(device)
    seen = _spy_prefetch(monkeypatch)

    module(indices, offsets, frequency_counters=counters)

    assert len(seen) == 1
    assert seen[0] is not None
    assert torch.equal(seen[0].cpu(), counters.cpu())


@torch.no_grad()
def test_inline_prefetch_checks_scores_once(device):
    module = _make_module(
        DynamicEmbScoreStrategy.PRECISE_CUSTOMIZED,
        device,
        safe_check_mode=DynamicEmbCheckMode.WARNING,
    )
    indices, offsets, _ = _batch(device)
    scores = torch.tensor([1, 2, 3, -1], device=device)
    with pytest.warns(UserWarning, match="scores must be non-negative") as warnings:
        module(indices, offsets, scores=scores)
    assert len(warnings) == 1


@torch.no_grad()
def test_explicit_prefetch_and_forward_validate_their_own_scores(device):
    module = _make_module(
        DynamicEmbScoreStrategy.PRECISE_CUSTOMIZED,
        device,
        safe_check_mode=DynamicEmbCheckMode.ERROR,
    )
    indices, offsets, _ = _batch(device)
    scores = torch.ones_like(indices)
    with pytest.raises(ValueError, match="scores must be non-negative"):
        module.prefetch(indices, offsets, scores=-scores)
    assert module.runtime.num_queued_batches == 0

    module.prefetch(indices, offsets, scores=scores)
    with pytest.raises(ValueError, match="scores must be non-negative"):
        module(indices, offsets, scores=-scores)
    assert module.runtime.num_queued_batches == 1
    module(indices, offsets, scores=scores)
    assert module.runtime.num_queued_batches == 0


def test_grouped_pooled_lookup_prefetch_dispatch(caplog):
    """Owner-pooled lookups prefetch DynamicEmb and UVM groups with their own features."""
    demb = Mock(spec=BatchedDynamicEmbeddingTablesV2)
    demb.per_key_score = True
    fused = Mock(spec=SplitTableBatchedEmbeddingBagsCodegen)
    fused.prefetch_pipeline = False
    uvm = Mock(spec=SplitTableBatchedEmbeddingBagsCodegen)
    uvm.prefetch_pipeline = True
    kernels = EmbeddingComputeKernel

    def make_lookup(*groups):
        configs, ops = [], []
        for kernel, backend in groups:
            table = ShardedEmbeddingTable(
                num_embeddings=16,
                embedding_dim=DIM,
                local_cols=DIM,
                feature_names=[kernel.value],
                compute_kernel=kernel,
                fused_params={"prefetch_pipeline": kernel == kernels.FUSED_UVM_CACHING},
            )
            (config,) = group_tables([[table]])[0]
            op = torch.nn.Module()
            op.config = config
            op.emb_module = backend
            configs.append(config)
            ops.append(op)
        # Only replace table allocation. Both lookup constructors calculate their
        # own feature splits and prefetch eligibility from TorchRec's groups.
        with patch.object(
            GroupedPooledEmbeddingsLookup, "_create_embedding_kernel", side_effect=ops
        ):
            return GroupedPooledEmbeddingsLookup(
                grouped_configs=configs, pg=torch.distributed.ProcessGroup(0, 1)
            )

    dynamic_group = (kernels.CUSTOMIZED_KERNEL, demb)
    fused_group = (kernels.FUSED, fused)
    uvm_group = (kernels.FUSED_UVM_CACHING, uvm)
    lookup = make_lookup(dynamic_group, fused_group, uvm_group)
    kjt = KeyedJaggedTensor.from_lengths_sync(
        keys=["f_demb", "f_fused", "f_uvm"],
        values=torch.tensor([10, 20, 30, 40, 50], dtype=torch.int32),
        lengths=torch.tensor([2, 1, 2], dtype=torch.int32),
        weights=torch.tensor([0.5, 1.5, 1.0, 2.0, 3.0]),
    )
    scored = ScoredKeyedJaggedTensor.from_kjt(
        kjt, torch.tensor([101, 102, 103, 104, 105])
    )
    stream = torch.cuda.Stream()
    with caplog.at_level(logging.ERROR):
        lookup.prefetch(scored, forward_stream=stream)
    demb.prefetch.assert_called_once()
    args = demb.prefetch.call_args.kwargs
    assert args["indices"].dtype == torch.int32
    assert args["indices"].tolist() == [10, 20]
    assert args["offsets"].tolist() == [0, 2]
    assert args["scores"].tolist() == [101, 102]
    assert args["forward_stream"] is stream
    assert "frequency_counters" not in args
    fused.prefetch.assert_not_called()
    assert not [r for r in caplog.records if r.levelno >= logging.ERROR]
    uvm.prefetch.assert_called_once()
    args = uvm.prefetch.call_args.kwargs
    assert args["indices"].tolist() == [40, 50]
    assert args["offsets"].tolist() == [0, 2]
    assert args["forward_stream"] is stream

    uvm.prefetch.reset_mock()
    uvm_features = kjt.split([2, 1])[1]
    make_lookup(uvm_group).prefetch(uvm_features, forward_stream=stream)
    uvm.prefetch.assert_called_once()
    assert uvm.prefetch.call_args.kwargs["indices"] is uvm_features.values()

    for groups in ((), (fused_group,)):
        features = Mock(spec=KeyedJaggedTensor)
        noop = make_lookup(*groups)
        assert not noop._need_prefetch
        noop.prefetch(features)
        features.split.assert_not_called()
    fused.prefetch.assert_not_called()
