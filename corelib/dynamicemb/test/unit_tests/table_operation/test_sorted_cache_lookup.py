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
from cache_helpers import BUCKET, make_cache
from dynamicemb.score.args import get_find_score_arg

EMPTY_KEY = -1  # the empty key, as an int64: not a key a table may hold
IMPL = "DYNAMICEMB_CACHE_LOOKUP_IMPL"


@pytest.mark.parametrize(
    "buckets,fill", [(1, 1.0), (13, 1.0), (8, 0.5), (8, 2.0), (128, 0.5), (128, 2.0)]
)
@pytest.mark.parametrize("training", [False, True], ids=["eval", "train"])
def test_sorted_lookup_matches_scalar_scores_and_slots(
    buckets, fill, training, monkeypatch
):
    cache = make_cache(buckets)
    device = torch.device("cuda")
    monkeypatch.setenv("DYNAMICEMB_CACHE_EVICT_IMPL", "scan")
    inserted = torch.arange(
        1, 1 + int(fill * buckets * BUCKET), dtype=torch.int64, device=device
    )
    for chunk in inserted.split(1 << 12):
        cache.insert_and_evict(chunk, torch.zeros_like(chunk))

    table = cache.key_index_map
    generator = torch.Generator(device=device).manual_seed(0)
    count = inserted.numel() if fill == 1.0 else 4 * buckets * 16
    sample = torch.randperm(inserted.numel(), device=device, generator=generator)[
        :count
    ]
    known = inserted[sample]
    new = torch.arange(10**7, 10**7 + count, device=device)
    nothing = torch.full((count // 8,), EMPTY_KEY, device=device)

    # Start each prefix with a resident even after the fill evicted some keys.
    resident = known[table.slots_of(known, torch.zeros_like(known)) >= 0][0]
    rest = torch.cat([known[known != resident], new, nothing])
    order = torch.randperm(rest.numel(), device=device, generator=generator)
    keys = torch.cat([resident.view(1), rest[order]])

    def probe(query, tids):
        monkeypatch.setenv(IMPL, "scalar")
        read_only = get_find_score_arg(
            cache._state, query.numel(), device, update_scores=False
        )
        return table.lookup_with_overflow(query, tids, read_only)

    for size in (1, 31, 32, 33, 511, keys.numel()):
        query = keys[:size]
        tids = torch.zeros_like(query)
        before, expected_hits, expected_slots = probe(query, tids)
        assert expected_hits[0]
        for impl in ("scalar", "sorted"):
            monkeypatch.setenv(IMPL, impl)
            scores, hits, slots = cache.lookup(query, tids, update_scores=training)
            torch.testing.assert_close(hits, expected_hits)
            torch.testing.assert_close(slots, expected_slots)
            after, _, _ = probe(query, tids)
            torch.testing.assert_close(scores[hits], after[hits])
            if training:
                assert (after[hits] > before[hits]).all()
            else:
                torch.testing.assert_close(after[hits], before[hits])
            before = after

    # Forced lookups bypass sampling. Check automatic dispatch on the full batch.
    assert not expected_hits.all()
    assert not cache.key_table.has_pending_sample
    assert not cache.key_table.nearly_full()
    torch.cuda.synchronize()
    assert cache.key_table.nearly_full() == (fill >= 1.0)
    monkeypatch.delenv(IMPL, raising=False)
    _, hits, slots = cache.lookup(keys, torch.zeros_like(keys), update_scores=training)
    torch.testing.assert_close(hits, expected_hits)
    torch.testing.assert_close(slots, expected_slots)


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
