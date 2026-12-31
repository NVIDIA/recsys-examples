# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Pins taken on one stream and released on another add up.

Under TorchRec's prefetch pipeline the prefetch of batch i+1 pins its keys on the
prefetch stream while the backward of batch i releases its own on the default
stream, and nothing orders the two: a key in both batches gets an increment and
a decrement at the same time. Here two streams pin and release the same slots
over and over with no ordering between them; every slot must end where it
started.

A call's kernel takes a small part of the GPU (one block per 256 slots), and
both streams wait before their first one, so that every launch is queued before
any runs: the GPU then runs kernels of the two streams side by side, on the same
slots.
"""

import pytest
import torch
from dynamicemb import (
    DynamicEmbInitializerArgs,
    DynamicEmbInitializerMode,
    DynamicEmbPoolingMode,
    DynamicEmbTableOptions,
    EmbOptimType,
)
from dynamicemb.batched_dynamicemb_tables import BatchedDynamicEmbeddingTablesV2

DIM = 8
CACHE_ROWS = 1 << 16
ROUNDS = 1000
# About 0.2 s on the GPU: longer than queueing the rounds takes.
STALL_CYCLES = 400_000_000


def make_cache():
    assert torch.cuda.is_available()
    options = [
        DynamicEmbTableOptions(
            dim=DIM,
            max_capacity=4 * CACHE_ROWS,
            init_capacity=4 * CACHE_ROWS,
            bucket_capacity=128,
            device_id=torch.cuda.current_device(),
            index_type=torch.int64,
            embedding_dtype=torch.float32,
            local_hbm_for_values=CACHE_ROWS * DIM * 4,
            caching=True,
            initializer_args=DynamicEmbInitializerArgs(
                mode=DynamicEmbInitializerMode.DEBUG
            ),
        )
    ]
    model = BatchedDynamicEmbeddingTablesV2(
        table_options=options,
        table_names=["t0"],
        feature_table_map=[0],
        output_dtype=torch.float32,
        pooling_mode=DynamicEmbPoolingMode.NONE,
        optimizer=EmbOptimType.SGD,
        learning_rate=0.25,
    )
    assert model._cache is not None
    assert model._cache._state.key_index_map.capacity_ == CACHE_ROWS
    return model._cache


@pytest.mark.parametrize("base", [0, 1])
def test_pins_and_releases_on_two_streams_add_up(base):
    cache = make_cache()
    counter = cache._state.key_index_map._ref_counter
    slots = torch.arange(CACHE_ROWS, dtype=torch.int64, device="cuda")
    table_ids = torch.zeros_like(slots)
    # Load the kernel first: loading a module lazily waits for the device, which
    # would run the stalled streams dry while the rounds are being queued.
    cache.increment_counter(slots, table_ids)
    cache.decrement_counter(slots, table_ids)
    for _ in range(base):
        cache.increment_counter(slots, table_ids)
    torch.cuda.synchronize()
    start = counter.clone()

    pin_stream, release_stream = torch.cuda.Stream(), torch.cuda.Stream()
    for stream in (pin_stream, release_stream):
        with torch.cuda.stream(stream):
            torch.cuda._sleep(STALL_CYCLES)
    for _ in range(ROUNDS):
        with torch.cuda.stream(pin_stream):
            cache.increment_counter(slots, table_ids)
        with torch.cuda.stream(release_stream):
            cache.decrement_counter(slots, table_ids)
    torch.cuda.synchronize()

    lost = torch.count_nonzero(counter != start).item()
    assert lost == 0, f"{lost} slots lost a pin or a release"


def test_unlocked_cache_lookup_pins_during_backward_release(monkeypatch):
    monkeypatch.setenv("DYNAMICEMB_CACHE_LOOKUP_IMPL", "sorted")
    cache = make_cache()
    keys = torch.arange(4096, device="cuda")
    tids = torch.zeros_like(keys)
    cache.insert_and_evict(keys, tids)
    _, hits, slots = cache.lookup(
        keys, tids, update_scores=True, pin=True, exclusive_unique=True
    )
    assert hits.all()

    rounds = 32
    for _ in range(rounds - 1):
        cache.increment_counter(slots, tids)
    counter = cache._state.key_index_map._ref_counter
    before = counter.clone()
    pin_stream, release_stream = torch.cuda.Stream(), torch.cuda.Stream()
    for stream in (pin_stream, release_stream):
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            torch.cuda._sleep(STALL_CYCLES)
    for _ in range(rounds):
        with torch.cuda.stream(pin_stream):
            cache.lookup(
                keys, tids, update_scores=True, pin=True, exclusive_unique=True
            )
        with torch.cuda.stream(release_stream):
            cache.decrement_counter(slots, tids)
    torch.cuda.current_stream().wait_stream(pin_stream)
    torch.cuda.current_stream().wait_stream(release_stream)
    torch.testing.assert_close(counter, before)


@pytest.mark.parametrize("path", ["sorted", "scalar", "overflow"])
def test_eviction_preserves_slots_still_pinned_during_release(monkeypatch, path):
    from dynamicemb.scored_hashtable import ScoreArg, get_scored_table
    from dynamicemb_extensions import ScorePolicy, cache_lookup_insert_evict

    monkeypatch.delenv("DEMB_DETERMINISM_MODE", raising=False)
    impl = "sorted" if path == "sorted" else "scalar"
    monkeypatch.setenv("DYNAMICEMB_CACHE_LOOKUP_IMPL", impl)
    monkeypatch.setenv("DYNAMICEMB_CACHE_EVICT_IMPL", "scan")
    width = 1024
    table = get_scored_table(
        capacity=[width], bucket_capacity=width, enable_overflow=True
    )
    overflow = path == "overflow"
    capacity = width + (table.overflow_bucket_capacity_ if overflow else 0)
    keys = torch.arange(capacity, device="cuda")
    tids = torch.zeros_like(keys)
    status = torch.ones_like(keys, dtype=torch.uint8)
    _, slots, _, refused = cache_lookup_insert_evict(
        table.key_table, keys, tids, status, True
    )
    assert refused.item() == 0

    # Keep one pin on alternate slots, and on the entire main bucket when
    # testing overflow. The choice of victim must be safe in either stream order.
    protected = slots % 2 == 0
    if overflow:
        protected |= slots < width
    table.decrement_counter(slots[~protected], tids[~protected])
    pinned_slots, pinned_tids = slots[protected], tids[protected]
    expected = table._ref_counter.clone()
    # The scalar lookup scans the full bucket before it starts evicting.
    rounds = 512 if path == "scalar" else 64
    for _ in range(rounds):
        table.increment_counter(pinned_slots, pinned_tids)

    incoming = keys[:128] + capacity
    ids = tids[: len(incoming)]
    score = ScoreArg(name="timestamp", policy=ScorePolicy.GLOBAL_TIMER)
    # Queue both streams behind one start event.
    release = torch.cuda.Stream()
    torch.cuda._sleep(STALL_CYCLES)
    release.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(release):
        for _ in range(rounds):
            table.decrement_counter(pinned_slots, pinned_tids)

    if overflow:
        # The legacy insertion kernel has a separate overflow scan.
        placed, num_evicted, *_ = table.insert_and_evict_with_counter_and_overflow(
            incoming, ids, score
        )
        assert num_evicted == len(incoming)
        assert (placed >= width).all()
    else:
        _, placed, _, refused = cache_lookup_insert_evict(
            table.key_table, incoming, ids, status[: len(incoming)], True
        )
        assert refused.item() == 0
        assert (placed < width).all()
        table.decrement_counter(placed, ids)
    torch.cuda.current_stream().wait_stream(release)
    assert (placed >= 0).all() and (placed % 2 == 1).all()
    torch.testing.assert_close(table._ref_counter, expected)
    _, hits, current = table.lookup_with_overflow(keys[protected], pinned_tids, score)
    assert hits.all()
    torch.testing.assert_close(current, pinned_slots)
