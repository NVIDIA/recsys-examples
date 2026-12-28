# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0


import torch
from dynamicemb import (
    DynamicEmbInitializerArgs,
    DynamicEmbInitializerMode,
    DynamicEmbPoolingMode,
    DynamicEmbScoreStrategy,
    DynamicEmbTableOptions,
    EmbOptimType,
)
from dynamicemb.batched_dynamicemb_tables import BatchedDynamicEmbeddingTablesV2
from dynamicemb.embedding_admission import FrequencyAdmissionStrategy, KVCounter


DIM = 8
CAPACITY = 4096
# Bytes of one table's values (SGD keeps no optimizer state).
TABLE_BYTES = CAPACITY * DIM * 4
# Layouts whose slots are pinned, and so have a ref counter to look at.
PINNING_LAYOUTS = ["hbm", "cache"]
ALL_LAYOUTS = ["hbm", "cache", "hybrid", "host"]


def make_model(
    pooling,
    layout,
    admit=False,
    optim=EmbOptimType.SGD,
    score_strategy=DynamicEmbScoreStrategy.TIMESTAMP,
):
    assert torch.cuda.is_available()
    caching = layout == "cache"
    # Each table's HBM budget against its bytes picks the layout.
    local_hbm = {
        "hbm": 1024**3,
        "cache": 1024 * DIM * 4,  # a cache smaller than the working set
        "hybrid": TABLE_BYTES // 2,  # half of the table in HBM
        "host": 0,
    }[layout]
    options = [
        DynamicEmbTableOptions(
            dim=DIM,
            max_capacity=CAPACITY,
            init_capacity=CAPACITY,
            bucket_capacity=128,
            device_id=torch.cuda.current_device(),
            index_type=torch.int64,
            embedding_dtype=torch.float32,
            local_hbm_for_values=local_hbm,
            caching=caching,
            score_strategy=score_strategy,
            initializer_args=DynamicEmbInitializerArgs(mode=DynamicEmbInitializerMode.DEBUG),
            # A key is rejected the first time it is seen and admitted the second.
            admit_strategy=FrequencyAdmissionStrategy(threshold=2, counter=KVCounter(CAPACITY))
            if admit
            else None,
        )
        for _ in range(2)
    ]
    model = BatchedDynamicEmbeddingTablesV2(
        table_options=options,
        table_names=["t0", "t1"],
        feature_table_map=[0, 1],
        output_dtype=torch.float32,
        pooling_mode=pooling,
        optimizer=optim,
        learning_rate=0.25,
    )
    assert model.training
    assert (model._cache is not None) == caching
    if layout in PINNING_LAYOUTS:
        owner = model._cache if caching else model._storage
        return model, owner._state.key_index_map._ref_counter
    return model, None


def batch(iteration):
    keys = torch.cat(
        [torch.arange(16) + 16 * iteration, torch.arange(16) + 10000 + 16 * iteration]
    ).cuda()
    offsets = torch.arange(0, 33, 8, dtype=torch.int64, device="cuda")
    return keys, offsets


def pins(counter):
    return counter.sum().item()


def check_values(output, keys, pooling):
    # DEBUG initializer: a row holds its key, also for a key admission rejects.
    values = (keys % 100000).float()
    if pooling == DynamicEmbPoolingMode.NONE:
        expected = values[:, None].expand(-1, DIM)
    else:
        expected = values.reshape(2, 2, DIM).sum(-1).T.repeat_interleave(DIM, dim=1)
    torch.testing.assert_close(output, expected, rtol=0, atol=0)
