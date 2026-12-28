# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Cache placement and compaction of exchange, initialization and victim rows."""

import pytest
import torch
from dynamicemb.scored_hashtable import ScoreArg, get_scored_table
from dynamicemb_extensions import ScorePolicy, new_placement_counts


from placement_helpers import lookup_insert, place_cache


@pytest.mark.parametrize("impl", ["sorted", "scalar"])
def test_cache_placement_keeps_batch_hits_in_main_and_overflow(impl, monkeypatch):
    from dynamicemb_extensions import cache_lookup_insert_evict

    monkeypatch.setenv("DYNAMICEMB_CACHE_LOOKUP_IMPL", impl)
    table = get_scored_table(capacity=[1024, 1024], bucket_capacity=1024, enable_overflow=True)

    def place(keys, ids, stored, admitted):
        status = stored.to(torch.uint8) + 2 * admitted.to(torch.uint8)
        result = cache_lookup_insert_evict(table.key_table, keys, ids, status, True)
        assert result[-1].item() == 0
        return result[:3]

    keys = torch.arange(1050, device="cuda").repeat_interleave(2)
    tids = torch.arange(2, device="cuda").repeat(1050)
    accepted = torch.ones_like(keys, dtype=torch.bool)
    _, original, _ = place(keys, tids, accepted, ~accepted)
    assert (original >= 1024).sum() == 52

    # One new key per table must go to overflow, and the other is rejected.
    incoming = torch.cat((keys, keys.new_tensor([2000, 2000, 2001, 2001])))
    ids = torch.cat((tids, tids[:4]))
    stored = incoming < 1050
    hits, slots, _ = place(incoming, ids, stored, incoming == 2000)
    torch.testing.assert_close(hits, stored)
    torch.testing.assert_close(slots[: len(keys)], original)
    assert (slots[-4:-2] >= 1024).all() and (slots[-2:] == -1).all()
    assert table._ref_counter.sum() == 2 * len(keys) + 2

    # Release the two batches; the next input should replace only live main
    # slots outside the hits of that same batch.
    table.decrement_counter(original, tids)
    table.decrement_counter(slots, ids)
    assert table._ref_counter.sum() == 0
    queries = torch.cat((keys[:64], keys.new_tensor([3000, 3000, 3001, 3001])))
    ids = torch.cat((tids[:64], tids[:4]))
    hit, placed, victims = place(queries, ids, queries < 100, queries >= 3000)
    assert hit[:-4].all() and not hit[-4:].any()
    assert (placed[-4:] < 1024).all()
    assert not torch.isin(victims[-4:], queries[:-4]).any()
    _, present, assigned = table.lookup_with_overflow(
        queries, ids, ScoreArg(name="timestamp", policy=ScorePolicy.CONST)
    )
    assert present.all()
    torch.testing.assert_close(assigned, placed)


def test_read_rows_only_for_storage_hits():
    table = get_scored_table(capacity=[128, 0], bucket_capacity=128, use_rows=True)
    keys = torch.arange(4, device="cuda")
    tids = keys.new_tensor([0, 0, 1, 1])
    score = ScoreArg(name="timestamp", policy=ScorePolicy.CONST)
    table.insert(keys[:1], tids[:1], score)
    status, slots, rows = lookup_insert(table, keys, tids, False, mask=keys < 3)
    assert status.tolist() == [1, 2, 5, 0]
    assert (slots[:2] >= 0).all() and slots[2:].tolist() == [-1, -1]
    assert (rows[:2] >= 0).all() and rows[2:].tolist() == [-1, -1]

    cache = get_scored_table([128, 128], 128, enable_overflow=True)
    cache_slots, miss, _, init, rejected, _, backfill, *counts = place_cache(
        cache, keys, tids, status, rows
    )
    assert counts == [0, 0, 0]
    assert not backfill
    read_rows, destinations, tables = miss
    torch.testing.assert_close(destinations, cache_slots[:3])
    assert tables.tolist() == [0, 0, 1]
    assert read_rows.tolist() == [rows[0].item(), -1, -1]
    torch.testing.assert_close(init[1], keys[1:3])
    assert rejected.tolist() == [3]


@pytest.mark.parametrize(
    "width,ordered,impl",
    [(128, False, ""), (1024, True, ""), (1024, False, "scalar"), (1024, False, "sorted")],
)
def test_fixed_cache_dispatch_skips_sampling(monkeypatch, width, ordered, impl):
    from dynamicemb_extensions import cache_key_placement

    if ordered:
        monkeypatch.setenv("DEMB_DETERMINISM_MODE", "1")
    else:
        monkeypatch.delenv("DEMB_DETERMINISM_MODE", raising=False)
    monkeypatch.setenv("DYNAMICEMB_CACHE_LOOKUP_IMPL", impl)
    table = get_scored_table(capacity=[1024], bucket_capacity=width, enable_overflow=True)
    keys = torch.arange(32, device="cuda")
    tids = torch.zeros_like(keys)
    placement = cache_key_placement(
        table.key_table,
        keys,
        tids,
        torch.ones_like(keys, dtype=torch.uint8),
        keys,
        new_placement_counts(tids),
    )
    placement.synchronize()
    assert not table.key_table.has_pending_sample
    assert table.key_table.estimated_size is None


def test_cache_rows_require_the_placement_wait_and_producer_stream(monkeypatch):
    from dynamicemb_extensions import cache_key_placement, compact_placement_results

    monkeypatch.delenv("DEMB_DETERMINISM_MODE", raising=False)
    monkeypatch.delenv("DYNAMICEMB_CACHE_LOOKUP_IMPL", raising=False)
    table = get_scored_table(capacity=[1024], bucket_capacity=1024, enable_overflow=True)
    keys = torch.arange(32, device="cuda")
    tids = torch.zeros_like(keys)
    counts = new_placement_counts(tids)
    placement = cache_key_placement(
        table.key_table,
        keys,
        tids,
        torch.ones_like(keys, dtype=torch.uint8),
        keys,
        counts,
    )
    # A later use of the device counters must not change this batch's lengths.
    counts.zero_()
    with pytest.raises(RuntimeError, match="placement.synchronize"):
        compact_placement_results(placement, False, False)
    assert table.key_table.estimated_size == 0
    placement.synchronize()
    assert table.key_table.estimated_size == keys.numel()
    placement.synchronize()
    assert table.key_table.estimated_size == keys.numel()
    with torch.cuda.stream(torch.cuda.Stream()):
        with pytest.raises(RuntimeError, match="cache_key_placement stream"):
            compact_placement_results(placement, False, False)
    slots, (reads, _, _), *_ = compact_placement_results(placement, False, False)
    torch.testing.assert_close(reads, keys)
    table.decrement_counter(slots, tids)


@pytest.mark.parametrize("n,sequence", [(0, True), (129, False), (33027, False), (33027, True)])
@pytest.mark.parametrize("ordered", [False, True])
def test_compacted_exchange_rows_stay_in_input_order(n, sequence, ordered, monkeypatch):
    if ordered:
        monkeypatch.setenv("DEMB_DETERMINISM_MODE", "")
    else:
        monkeypatch.delenv("DEMB_DETERMINISM_MODE", raising=False)

    table = get_scored_table(
        capacity=[65536, 65536],
        bucket_capacity=128,
        key_type=torch.uint64,
        enable_overflow=True,
    )
    indices = torch.arange(n, device="cuda")
    keys = ((indices // 2) ^ -(1 << 63)).view(torch.uint64)
    tids = indices % 2
    rows = indices + 17
    hit = indices % 7 == 0

    warm_keys = keys.view(torch.int64)[hit].view(torch.uint64)
    place_cache(
        table, warm_keys, tids[hit], torch.ones_like(tids[hit], dtype=torch.uint8), rows[hit]
    )
    status = (indices % 6).byte()
    slots, miss, victims, init, rejected, split, backfill, *counts = place_cache(
        table, keys, tids, status, rows, early_gather=sequence
    )
    assert counts == [0, 0, 0]
    assert backfill == bool((hit & (status >= 2)).any())
    assert all(x.numel() == 0 for x in victims)
    missing, fresh = ~hit & (status != 0), ~hit & (status >= 2)
    for actual, expected in zip(
        miss,
        (torch.where(status == 1, rows, -1)[missing], slots[missing], tids[missing]),
    ):
        torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(rejected, indices[~hit & (status == 0)])
    init_slots, init_keys, init_tids = init
    torch.testing.assert_close(init_slots, slots[fresh])
    torch.testing.assert_close(init_keys.view(torch.int64), keys.view(torch.int64)[fresh])
    torch.testing.assert_close(init_tids, tids[fresh])
    if sequence and n:
        ready = hit | fresh
        torch.testing.assert_close(split[0], torch.where(ready, slots, -1))
        torch.testing.assert_close(split[1], torch.where(ready, -1, slots))
    else:
        assert split[0].numel() == split[1].numel() == 0


@pytest.mark.parametrize("ordered", [False, True])
def test_compacted_victims_match_reused_slots_across_tables(ordered, monkeypatch):
    if ordered:
        monkeypatch.setenv("DEMB_DETERMINISM_MODE", "1")
    else:
        monkeypatch.delenv("DEMB_DETERMINISM_MODE", raising=False)
    width = 128
    table = get_scored_table([width, width], width, enable_overflow=True)
    keys = torch.arange(2 * width, device="cuda")
    tids = keys % 2
    status = torch.ones_like(keys, dtype=torch.uint8)
    slots, *_, refused, _, _ = place_cache(table, keys, tids, status, keys)
    assert refused == 0
    table.decrement_counter(slots, tids)
    previous = table.keys_.view(torch.int64).clone().reshape(2, width)

    # Interleave hits and new keys so filtering must preserve input order.
    incoming = keys[:12].clone()
    misses = incoming % 3 != 0
    incoming[misses] += 2 * width
    ids = tids[:12]
    slots, _, victims, *_, refused, _, _ = place_cache(table, incoming, ids, status[:12], incoming)
    assert refused == 0
    victim_keys, victim_slots, victim_tids = victims
    torch.testing.assert_close(victim_tids, ids[misses])
    torch.testing.assert_close(victim_slots, slots[misses])
    torch.testing.assert_close(victim_keys, previous[victim_tids, victim_slots])
    assert not torch.isin(victim_keys, incoming).any()
    table.decrement_counter(slots, ids)
