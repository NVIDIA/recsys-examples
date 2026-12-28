# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch
from dynamicemb import DynamicEmbScoreStrategy, DynamicEmbTableOptions, RowMapping
from dynamicemb.key_value_table import (
    DynamicEmbStorage,
    _expand_tables_impl,
    _resolve_value_row_mapping,
    create_table_state,
    get_expand_info,
)
from dynamicemb.optimizer import AdamDynamicEmbeddingOptimizer, OptimizerArgs
from dynamicemb.scored_hashtable import ScoreArg, ScorePolicy


@pytest.mark.parametrize("on_host", [True, False])
@pytest.mark.parametrize("max_capacity", [300, 384])
@pytest.mark.parametrize(
    "score_strategy",
    [DynamicEmbScoreStrategy.TIMESTAMP, DynamicEmbScoreStrategy.STEP],
)
@pytest.mark.parametrize("ordered", [False, True])
def test_expansion_value_capacity(on_host, max_capacity, score_strategy, ordered, monkeypatch):
    """Every slot in an expanded key map must have a writable value row."""
    if ordered:
        monkeypatch.setenv("DEMB_DETERMINISM_MODE", "1")
    else:
        monkeypatch.delenv("DEMB_DETERMINISM_MODE", raising=False)
    device = torch.device("cuda", torch.cuda.current_device())
    option = DynamicEmbTableOptions(
        dim=128,
        init_capacity=256,
        max_capacity=max_capacity,
        bucket_capacity=128,
        index_type=torch.int64,
        embedding_dtype=torch.float32,
        device_id=device.index,
        score_strategy=score_strategy,
        local_hbm_for_values=0 if on_host else 1024 * 1024,
    )
    state = create_table_state([option], AdamDynamicEmbeddingOptimizer(OptimizerArgs()))
    keys = torch.tensor([11, 22, 33], device=device)
    table_ids = torch.zeros_like(keys)
    score = ScoreArg(
        name=state.score_policy.name,
        value=torch.ones_like(keys, dtype=torch.uint64),
        policy=ScorePolicy.ASSIGN,
    )
    indices = state.key_index_map.insert(keys, table_ids, score)
    values = torch.arange(3 * 384, device=device, dtype=torch.float32).view(3, 384)
    state.buffers.store(0, indices, values)

    # Exercise the max_capacity clamp, including a non-bucket-aligned target
    # as produced when HybridStorage subtracts its HBM capacity budget.
    flags, targets = get_expand_info(state, torch.tensor([128]), torch.tensor([1]))
    assert flags == [True]
    assert targets == [max_capacity]
    _expand_tables_impl(state, flags, targets)

    key_rows = state.key_index_map.per_table_capacity_[0]
    assert key_rows == 384
    assert state.buffers.num_rows(0) == key_rows

    _, found, new_indices = state.key_index_map.lookup(keys, table_ids, score)
    assert bool(found.all())
    torch.testing.assert_close(state.buffers.load(0, new_indices), values)

    # Cover the final slot, which was beyond the original value allocation.
    tail = torch.tensor([key_rows - 1], device=device)
    tail_value = torch.full((1, 384), 3.25, device=device)
    state.buffers.store(0, tail, tail_value)
    torch.testing.assert_close(state.buffers.load(0, tail), tail_value)


@pytest.mark.parametrize(
    "score_strategy",
    [DynamicEmbScoreStrategy.TIMESTAMP, DynamicEmbScoreStrategy.STEP],
)
def test_expansion_target_honors_max_load_factor(score_strategy):
    """A batch larger than the table (e.g. a checkpoint file) must land at max_load_factor, not ~1.0."""
    device = torch.device("cuda", torch.cuda.current_device())
    option = DynamicEmbTableOptions(
        dim=16,
        init_capacity=1024,
        max_capacity=1 << 20,
        bucket_capacity=128,
        max_load_factor=0.5,
        index_type=torch.int64,
        embedding_dtype=torch.float32,
        device_id=device.index,
        score_strategy=score_strategy,
        local_hbm_for_values=0,
    )
    state = create_table_state([option], AdamDynamicEmbeddingOptimizer(OptimizerArgs()))
    n_keys = 50_000
    flags, targets = get_expand_info(state, torch.tensor([0]), torch.tensor([n_keys]))
    assert flags == [True]
    assert targets[0] >= n_keys / option.max_load_factor
    _expand_tables_impl(state, flags, targets)

    generator = torch.Generator(device=device).manual_seed(0)
    keys = torch.unique(
        torch.randint(0, 1 << 62, (2 * n_keys,), device=device, generator=generator)
    )[:n_keys]
    table_ids = torch.zeros_like(keys)
    score = ScoreArg(
        name=state.score_policy.name,
        value=torch.ones_like(keys, dtype=torch.uint64),
        policy=ScorePolicy.ASSIGN,
    )
    state.key_index_map.insert(keys, table_ids, score)
    _, found, _ = state.key_index_map.lookup(keys, table_ids, score)
    assert int(found.sum()) == n_keys


def test_no_eviction_expansion_target_honors_max_load_factor():
    """NO_EVICTION sizes to max_load_factor and is not capped by max_capacity."""
    device = torch.device("cuda", torch.cuda.current_device())
    option = DynamicEmbTableOptions(
        dim=16,
        init_capacity=1024,
        max_capacity=4096,
        bucket_capacity=128,
        max_load_factor=0.5,
        index_type=torch.int64,
        embedding_dtype=torch.float32,
        device_id=device.index,
        score_strategy=DynamicEmbScoreStrategy.NO_EVICTION,
        local_hbm_for_values=0,
    )
    state = create_table_state([option], AdamDynamicEmbeddingOptimizer(OptimizerArgs()))
    n_keys = 50_000
    flags, targets = get_expand_info(state, torch.tensor([0]), torch.tensor([n_keys]))
    assert flags == [True]
    assert targets[0] >= n_keys / option.max_load_factor
    assert targets[0] > option.max_capacity


def test_row_mapping_options():
    default = DynamicEmbTableOptions()
    assert default.value_row_mapping is RowMapping.AUTO
    assert len({DynamicEmbTableOptions(value_row_mapping=m) for m in RowMapping}) == 3
    with pytest.raises(TypeError, match="value_row_mapping"):
        DynamicEmbTableOptions(value_row_mapping="indirect")


@pytest.mark.parametrize(
    "options",
    [
        dict(init_capacity=1024),
        dict(score_strategy=DynamicEmbScoreStrategy.NO_EVICTION),
    ],
)
def test_rehash_requires_indirect_rows(options):
    option = DynamicEmbTableOptions(
        dim=8,
        max_capacity=4096,
        init_capacity=options.get("init_capacity", 4096),
        score_strategy=options.get("score_strategy", DynamicEmbScoreStrategy.TIMESTAMP),
        bucket_capacity=128,
        local_hbm_for_values=1024**3,
        device_id=torch.cuda.current_device(),
    )
    for mapping in (RowMapping.AUTO, RowMapping.INDIRECT):
        option.value_row_mapping = mapping
        assert _resolve_value_row_mapping([option]) is RowMapping.INDIRECT

    option.value_row_mapping = RowMapping.SLOT
    with pytest.raises(ValueError, match="value_row_mapping=SLOT"):
        DynamicEmbStorage([option], AdamDynamicEmbeddingOptimizer(OptimizerArgs()))
