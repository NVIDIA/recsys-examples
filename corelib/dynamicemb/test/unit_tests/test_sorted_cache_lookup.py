# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A lookup of a batch sorted by bucket finds what the plain lookup finds.

For a full cache the lookup groups the keys by bucket and gives a warp each chunk
of keys of one bucket (src/table_operation/bucket_sorted_lookup.cuh). It has to
answer as the plain kernel does, key by key: found or not, and the slot. The
batches mix keys that are in the cache, keys that are not, and keys that are no
key at all (the empty key), over a cache half full and one that has evicted.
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
BUCKET = 1024  # slots of a cache bucket
EMPTY_KEY = -1  # the empty key, as an int64: not a key a table may hold
IMPL = "DYNAMICEMB_CACHE_LOOKUP_IMPL"


def make_cache(buckets):
    # The table is twice the cache, so that the cache has `buckets` buckets.
    capacity = max(1 << 19, 2 * buckets * BUCKET)
    options = [
        DynamicEmbTableOptions(
            dim=DIM,
            max_capacity=capacity,
            init_capacity=capacity,
            bucket_capacity=128,
            device_id=torch.cuda.current_device(),
            index_type=torch.int64,
            embedding_dtype=torch.float32,
            local_hbm_for_values=buckets * BUCKET * DIM * 4,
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
    cache = model._cache
    assert cache._state.key_index_map.capacity_ == buckets * BUCKET
    return cache


def lookup(cache, keys, impl, monkeypatch):
    # impl: "scalar" or "sorted" force a kernel, "" leaves it to the table.
    monkeypatch.setenv(IMPL, impl)
    _, founds, slots = cache.lookup(keys, torch.zeros_like(keys))
    torch.cuda.synchronize()
    return founds.clone(), slots.clone()


@pytest.mark.parametrize("buckets", [8, 128])
@pytest.mark.parametrize("fill", [0.5, 2.0])
def test_sorted_lookup_answers_as_the_plain_one(buckets, fill, monkeypatch):
    cache = make_cache(buckets)
    device = torch.device("cuda")
    monkeypatch.setenv("DYNAMICEMB_CACHE_EVICT_IMPL", "scan")
    inserted = torch.arange(
        1, 1 + int(fill * buckets * BUCKET), dtype=torch.int64, device=device
    )
    for chunk in inserted.split(1 << 12):
        cache.insert_and_evict(chunk, torch.zeros_like(chunk))

    generator = torch.Generator(device=device).manual_seed(0)
    count = 4 * buckets * 16
    known = inserted[torch.randperm(inserted.numel(), device=device, generator=generator)[:count]]
    new = torch.arange(10**7, 10**7 + count, dtype=torch.int64, device=device)
    nothing = torch.full((count // 8,), EMPTY_KEY, dtype=torch.int64, device=device)
    keys = torch.cat([known, new, nothing])
    keys = keys[torch.randperm(keys.numel(), device=device, generator=generator)]

    plain_found, plain_slots = lookup(cache, keys, "scalar", monkeypatch)
    sorted_found, sorted_slots = lookup(cache, keys, "sorted", monkeypatch)
    assert bool(plain_found.any()) and not bool(plain_found.all())
    assert torch.equal(plain_found, sorted_found)
    assert torch.equal(plain_slots, sorted_slots)

    # Left to the table, the lookup answers the same whichever kernel it takes:
    # the sorted one for the cache that has evicted, the plain one for the half
    # full cache.
    assert cache._state.key_index_map.wants_sorted_lookup() == (fill >= 1.0)
    auto_found, auto_slots = lookup(cache, keys, "", monkeypatch)
    assert torch.equal(plain_found, auto_found)
    assert torch.equal(plain_slots, auto_slots)


def test_the_table_follows_how_full_it_is(monkeypatch):
    buckets = 8
    cache = make_cache(buckets)
    table = cache._state.key_index_map
    monkeypatch.setenv("DYNAMICEMB_CACHE_EVICT_IMPL", "scan")
    device = torch.device("cuda")
    slots = buckets * BUCKET

    def insert(first, count):
        keys = torch.arange(first, first + count, dtype=torch.int64, device=device)
        cache.insert_and_evict(keys, torch.zeros_like(keys))

    assert not table.wants_sorted_lookup()  # read from the device: empty
    insert(1, slots // 2)
    assert table._occupied == slots // 2  # followed, not read
    assert not table.wants_sorted_lookup()
    insert(10**6, 2 * slots)  # it fills up and evicts
    assert table._occupied == slots
    assert table.wants_sorted_lookup()  # read once, as it came to look full
    assert table._full_checked
    keys = torch.arange(10**6, 10**6 + 64, dtype=torch.int64, device=device)
    table.erase(keys, torch.zeros_like(keys))
    assert table._occupied is None  # an erase makes it unknown again
    table.reset()
    assert table._occupied is None
    assert not table.wants_sorted_lookup()
