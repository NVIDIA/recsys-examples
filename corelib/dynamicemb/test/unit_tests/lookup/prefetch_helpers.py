# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0

import torch

from dynamicemb import (
    DynamicEmbInitializerArgs,
    DynamicEmbInitializerMode,
    DynamicEmbPoolingMode,
    DynamicEmbScoreStrategy,
    DynamicEmbTableOptions,
    EmbOptimType,
    EvictedItemMode,
    RowMapping,
)
from dynamicemb.batched_dynamicemb_tables import BatchedDynamicEmbeddingTablesV2
from dynamicemb.lookup.prefetch_executor import PrefetchExecutor
from dynamicemb.state.key_index_ops import _find_keys


WIDTH = 128
CAPACITY = 4096
DIM = 8
Pooling = DynamicEmbPoolingMode
Score = DynamicEmbScoreStrategy


STORAGE_CAPACITY = 1 << 16
CACHE_ROWS = 1024  # one bucket of the cache
CACHE_SLOTS = 4 * CACHE_ROWS  # the bucket and the overflow area


def make_model(
    *,
    cache=False,
    capacity=CAPACITY,
    learning_rate=0.0,
    pooling=Pooling.NONE,
    output_dtype=torch.float32,
    score=Score.TIMESTAMP,
    score_function=None,
    retain=False,
    admission=None,
    storage_width=WIDTH,
    value_row_mapping=RowMapping.AUTO,
):
    option = DynamicEmbTableOptions(
        dim=DIM,
        max_capacity=capacity,
        init_capacity=capacity,
        bucket_capacity=storage_width,
        index_type=torch.int64,
        embedding_dtype=torch.float32,
        device_id=torch.cuda.current_device(),
        local_hbm_for_values=CACHE_ROWS * DIM * 4 if cache else 1024**3,
        caching=cache,
        admit_strategy=admission,
        value_row_mapping=value_row_mapping,
        score_strategy=score,
        score_function=score_function,
        evicted_item_mode=EvictedItemMode.RETAIN_KEY if retain else EvictedItemMode.DISCARD,
        initializer_args=DynamicEmbInitializerArgs(mode=DynamicEmbInitializerMode.DEBUG),
    )
    model = BatchedDynamicEmbeddingTablesV2(
        table_options=[option],
        table_names=["t"],
        feature_table_map=[0],
        pooling_mode=pooling,
        output_dtype=output_dtype,
        optimizer=EmbOptimType.SGD,
        learning_rate=learning_rate,
    )
    assert (model.cache is not None) == cache
    return model


def make_cache_model(pooling_mode=Pooling.NONE):
    model = make_model(
        cache=True, pooling=pooling_mode, capacity=STORAGE_CAPACITY, learning_rate=0.25
    )
    cache = model._cache
    assert cache is not None
    km = cache._state.key_index_map
    # One bucket and an overflow area of three: the state's capacity counts both.
    assert km.capacity_ == CACHE_ROWS
    assert km.overflow_bucket_capacity_ == 3 * CACHE_ROWS
    assert cache._state.capacity == CACHE_SLOTS
    return model


def make_executor(model):
    return PrefetchExecutor.for_inclusive(
        model.cache, model.tables, model._initializer, model.optimizer,
        runtime=model.runtime,
        explicit_prefetch=False,
    )


def batch(keys):
    return keys, torch.arange(keys.numel() + 1, device=keys.device)


def lookup(model, keys):
    return _find_keys(model.tables._state, keys, torch.zeros_like(keys), update_scores=False)
