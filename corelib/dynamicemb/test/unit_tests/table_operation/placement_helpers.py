# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import math

import torch
from dynamicemb import DynamicEmbScoreStrategy
from dynamicemb.score.jit import make_eviction_policy
from dynamicemb.scored_hashtable import ScoreSpec, get_scored_table
from dynamicemb_extensions import (
    ScorePolicy,
    new_placement_counts,
    storage_key_placement,
)


LRU_LFU_LFU_FIRST = (DynamicEmbScoreStrategy.LFU, DynamicEmbScoreStrategy.TIMESTAMP)


def evict_high_freq_first_lfu_first(scores, cur_timestamp):
    # Logical LFU-first order maps scores[0] to the physical frequency column.
    return -float(scores[0])


def make_lru_lfu_table(score_fn, score_strategy, bucket_capacity=128, *, use_rows=False):
    return get_scored_table(
        capacity=[bucket_capacity],
        bucket_capacity=bucket_capacity,
        use_rows=use_rows,
        key_type=torch.int64,
        score_specs=[
            ScoreSpec(name="frequency", policy=ScorePolicy.LRU_LFU, is_reduction=True)
        ],
        eviction_policy=make_eviction_policy(score_strategy, score_fn),
    )


def make_table(dtype, rows=True, bucket_capacity=128, policy=ScorePolicy.ACCUMULATE):
    return get_scored_table(
        capacity=[128],
        bucket_capacity=bucket_capacity,
        use_rows=rows,
        key_type=dtype,
        score_specs=[ScoreSpec(name="count", policy=policy)],
    )


def assert_reused_rows(table, rows_before, slots, rows):
    """Each occupied slot keeps its original row through erase or eviction."""
    assert (slots >= 0).all()
    torch.testing.assert_close(rows, rows_before[slots])
    torch.testing.assert_close(table.rows_, rows_before)


def sample_load_factor(table, native, fraction):
    # Exercise the real sampler without changing the bucket counts seen by
    # placement. The count, restore and next probe share the table's stream.
    sizes = table.bucket_sizes
    saved = sizes.clone()
    sizes.fill_(math.ceil(fraction * table.bucket_capacity_))
    native.invalidate_occupancy()
    native.cached_load_factor()
    sizes.copy_(saved)
    torch.cuda.current_stream(sizes.device).synchronize()
    return native.cached_load_factor()


def placement_table(table, load_factor):
    if load_factor is None:
        return table.key_table
    # A fresh descriptor starts at zero and also picks up injected policies.
    native = table._make_key_table()
    if load_factor:
        assert sample_load_factor(table, native, load_factor) == load_factor
    return native


def lookup_insert(
    table,
    keys,
    ids,
    four_lanes,
    *,
    policy=ScorePolicy.CONST,
    scores=None,
    counter=None,
    counter_load_factor=0.0,
    increments=None,
    mask=None,
    counts=None,
    retained=None,
    allow_eviction=True,
):
    storage = placement_table(table, four_lanes)
    if counter is not None:
        counter_table, threshold = counter
        counter = placement_table(counter_table, counter_load_factor), threshold
    return storage_key_placement(
        storage,
        keys,
        ids,
        scores,
        policy,
        counter,
        increments,
        mask,
        new_placement_counts(ids, retained is not None) if counts is None else counts,
        retained=retained,
        allow_eviction=allow_eviction,
    )


def place_cache(table, keys, tids, status, rows, counts=None, *, early_gather=False):
    """Exercise the training entry points, including the host count wait."""
    from dynamicemb_extensions import cache_key_placement, compact_placement_results

    if counts is None:
        counts = new_placement_counts(tids)
    placement = cache_key_placement(table.key_table, keys, tids, status, rows, counts)
    placement.synchronize()
    return compact_placement_results(placement, True, early_gather)
