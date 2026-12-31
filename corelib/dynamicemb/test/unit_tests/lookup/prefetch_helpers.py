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
)
from dynamicemb.batched_dynamicemb_tables import BatchedDynamicEmbeddingTablesV2


DIM = 8
Pooling = DynamicEmbPoolingMode
Score = DynamicEmbScoreStrategy


def make_model(*, capacity, score, retain, pooling=Pooling.NONE, output_dtype=torch.float32):
    option = DynamicEmbTableOptions(
        dim=DIM,
        max_capacity=capacity,
        init_capacity=capacity,
        bucket_capacity=128,
        index_type=torch.int64,
        embedding_dtype=torch.float32,
        device_id=torch.cuda.current_device(),
        local_hbm_for_values=1024**3,
        caching=False,
        score_strategy=score,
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
        learning_rate=0.0,
    )
    assert model.cache is None
    return model


def batch(keys):
    return keys, torch.arange(keys.numel() + 1, device=keys.device)
