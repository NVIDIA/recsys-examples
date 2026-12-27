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
    assert not cache.key_table.has_pending_sample  # both kernels were forced
    assert not cache.key_table.nearly_full()  # unknown, schedule the first count
    torch.cuda.synchronize()
    assert cache.key_table.nearly_full() == (fill >= 1.0)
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

    assert not table.nearly_full()  # initial estimate while the count is in flight
    insert(1, slots // 2)
    assert table.key_table.estimated_size == slots // 2  # followed, not read
    assert not table.nearly_full()
    insert(10**6, 2 * slots)  # it fills up and evicts
    assert table.key_table.estimated_size == slots
    assert table.nearly_full()  # use the estimate before confirmation
    assert table.key_table.estimated_size == slots
    keys = torch.arange(10**6, 10**6 + 64, dtype=torch.int64, device=device)
    table.erase(keys, torch.zeros_like(keys))
    assert table.key_table.estimated_size == slots - keys.numel()
    assert table.nearly_full() and table.key_table.has_pending_sample
    table.reset()
    assert table.key_table.estimated_size is None
    assert not table.nearly_full()


@pytest.mark.parametrize("buckets", [1, 13])
def test_sorted_training_lookup_matches_slots_and_stored_scores(buckets, monkeypatch):
    from dynamicemb.score.args import get_find_score_arg

    cache = make_cache(buckets)
    table = cache._state.key_index_map
    device = torch.device("cuda")
    keys = torch.arange(1, 1 + buckets * BUCKET, device=device)
    for batch in keys.split(512):
        cache.insert_and_evict(batch, torch.zeros_like(batch))
    queries = torch.cat([keys, keys + 10**7, keys.new_tensor([EMPTY_KEY])])
    generator = torch.Generator(device=device).manual_seed(47)
    queries = queries[torch.randperm(len(queries), generator=generator, device=device)]
    for size in (1, 31, 32, 33, 511, queries.numel()):
        query = queries[:size]
        tids = torch.zeros_like(query)
        read_only = get_find_score_arg(cache._state, size, device, update_scores=False)
        monkeypatch.setenv(IMPL, "scalar")
        _, expected_hits, expected_slots = table.lookup_with_overflow(query, tids, read_only)
        monkeypatch.setenv(IMPL, "sorted")
        score, hits, slots = cache.lookup(query, tids, update_scores=True)
        torch.testing.assert_close(hits, expected_hits)
        torch.testing.assert_close(slots, expected_slots)

        # The global timer changes on each training lookup. Verify the returned
        # scores against a read-only lookup of the values actually stored.
        monkeypatch.setenv(IMPL, "scalar")
        stored_score = table.lookup_with_overflow(query, tids, read_only)[0]
        torch.testing.assert_close(score[hits], stored_score[hits])


def test_cache_confirmation_keeps_inserts_after_snapshot():
    cache = make_cache(1)
    native = cache.key_table
    table = cache.key_index_map
    table.bucket_sizes.fill_(900)
    assert not native.nearly_full()
    assert native.has_pending_sample
    # Simulate an overestimate from overflow entries and a capped estimate.
    native.record_cache_insert(1024, 0)
    torch.cuda.synchronize()
    assert native.nearly_full()
    assert native.has_pending_sample
    # This count sampled 900 main slots. Subsequent inserts must survive
    # correction even though the provisional estimate is already saturated.
    table.bucket_sizes.fill_(920)
    native.record_cache_insert(30, 10)
    torch.cuda.synchronize()
    assert not native.nearly_full()
    assert native.estimated_size == 920
    assert not native.has_pending_sample
    table.bucket_sizes.fill_(975)
    native.record_cache_insert(55, 0)
    assert native.nearly_full() and native.has_pending_sample
    torch.cuda.synchronize()
    assert native.nearly_full() and not native.has_pending_sample
    native.record_cache_insert(32, 32)
    assert native.nearly_full() and not native.has_pending_sample


def test_cache_discards_pre_reset_sample():
    cache = make_cache(1)
    native = cache.key_table
    cache.key_index_map.bucket_sizes.fill_(BUCKET)
    assert not native.nearly_full() and native.has_pending_sample
    cache.reset()
    torch.cuda.synchronize()
    assert not native.nearly_full() and native.has_pending_sample
    torch.cuda.synchronize()
    assert not native.nearly_full() and not native.has_pending_sample
    assert native.estimated_size == 0


def test_cache_rechecks_erase_misses_without_losing_the_sorted_hint():
    cache = make_cache(1)
    table = cache.key_index_map
    native = cache.key_table
    keys = torch.arange(BUCKET, device="cuda")
    cache.insert_and_evict(keys, torch.zeros_like(keys))
    torch.cuda.synchronize()
    assert native.nearly_full()
    # The second erase of the same key misses. The estimate only needs
    # to remain conservative until the next main-bucket count completes.
    for count in (1, 2):
        table.erase(keys[:1], torch.zeros_like(keys[:1]))
        assert native.nearly_full()
        assert native.estimated_size == BUCKET - count
        torch.cuda.synchronize()
    assert native.nearly_full()
    assert native.estimated_size == BUCKET - 1
    assert not native.has_pending_sample
    table.erase(keys[:128], torch.zeros_like(keys[:128]))
    assert not native.nearly_full()
    torch.cuda.synchronize()
    assert not native.nearly_full()
    assert native.estimated_size == BUCKET - 128
