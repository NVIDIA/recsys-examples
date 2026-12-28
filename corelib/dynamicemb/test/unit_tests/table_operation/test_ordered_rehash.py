# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0
"""Deterministic growth preserves physical rows, including those left by erase."""

import pytest
import torch

from dynamicemb.key_ownership import murmur3_fmix64
from dynamicemb.scored_hashtable import ScoreArg, ScoreSpec, get_scored_table
from dynamicemb_extensions import ScorePolicy


def make_table(width, buckets, dual=False, pins=True, global_count=None):
    policy = ScorePolicy.LRU_LFU if dual else ScorePolicy.ASSIGN
    return get_scored_table(
        capacity=[width * count for count in buckets],
        bucket_capacity=width,
        score_specs=[ScoreSpec(name="score", policy=policy, is_reduction=True)],
        use_rows=True,
        use_ref_counter=pins,
        global_capacities=[global_count * width] * len(buckets)
        if global_count
        else None,
    )


def insert(table, keys, tids):
    scores = torch.arange(1, keys.numel() + 1, device="cuda").to(torch.uint64)
    policy = ScorePolicy.LRU_LFU if table.num_scores_ == 2 else ScorePolicy.ASSIGN
    return table.insert(
        keys,
        tids,
        ScoreArg(name="score", value=scores, policy=policy),
        return_slots=True,
    )


def lookup(table, keys, tids):
    _, found, rows, slots = table.lookup(
        keys, tids, ScoreArg(name="score", policy=ScorePolicy.CONST), return_slots=True
    )
    assert found.all()
    return rows, slots


@pytest.mark.parametrize("width", [16, 48, 128, 1024])
@pytest.mark.parametrize("dual,pins", [(False, True), (True, False), (True, True)])
@pytest.mark.parametrize(
    "target,global_count", [(14, None), (13, None), (14, 29), (13, 13)]
)
def test_ordered_rehash_layout(monkeypatch, width, dual, pins, target, global_count):
    # Hold the original state fixed, including arbitrary pin counts and both
    # score words. Grow table 0 too, so table 1 has a different base afterwards.
    monkeypatch.delenv("DEMB_DETERMINISM_MODE", raising=False)
    old = make_table(width, [2, 7], dual, pins, global_count)
    keys = torch.arange(2 * width, device="cuda")
    tids = torch.ones_like(keys)
    rows, slots = insert(old, keys, tids)
    assert (slots >= 0).all()
    old.erase(keys[::3].contiguous(), tids[::3].contiguous())
    live = keys % 3 != 0
    scores = old.gather_score_blocks(1, slots[live])
    if pins:
        old._ref_counter[2 * width + slots[live]] = (keys[live] % 5).int()
    monkeypatch.setenv("DEMB_DETERMINISM_MODE", "0")
    expected = None
    for _ in range(3):
        new = make_table(width, [4, target], dual, pins, global_count)
        new.rehash_ordered_from(old, 1)
        actual, dest = lookup(new, keys[live], tids[live])
        torch.testing.assert_close(actual, rows[live])
        torch.testing.assert_close(new.gather_score_blocks(1, dest), scores)
        assert new.num_rows(1) == keys.numel()
        assert new.bucket_sizes.sum() == live.sum()
        if pins:
            torch.testing.assert_close(
                new._ref_counter[4 * width + dest], (keys[live] % 5).int()
            )
        reclaimed = new.keys_.view(torch.long).flatten() == -2
        assert sorted(new.rows_[reclaimed].tolist()) == sorted(rows[~live].tolist())
        state = (new.table_storage_, new.rows_, new.bucket_sizes, new.row_counters_)
        if expected is None:
            expected = state
        else:
            for a, b in zip(state, expected):
                assert torch.equal(a, b)


def test_rehash_wraparound_and_row_reuse(monkeypatch):
    monkeypatch.delenv("DEMB_DETERMINISM_MODE", raising=False)
    width = 48
    old = make_table(width, [1])
    candidates = torch.arange(4096)
    h = murmur3_fmix64(candidates.numpy()) & ((1 << 63) - 1)
    keys = candidates[torch.from_numpy((h % (width * 2) // 16) == 2)][:48].cuda()
    tids = torch.zeros_like(keys)
    rows, _ = insert(old, keys, tids)
    old.erase(keys[:16], tids[:16])
    monkeypatch.setenv("DEMB_DETERMINISM_MODE", "1")
    new = make_table(width, [2])
    new.rehash_ordered_from(old, 0)
    live_rows, slots = lookup(new, keys[16:], tids[16:])
    assert torch.equal(live_rows, rows[16:])
    assert sorted(slots.tolist()) == [*range(16), *range(32, 48)]
    # Fill all remaining slots in this child. Every local reclaimed row
    # must be reused, while the other child's rows remain untouched.
    erased_rows = new.rows_[:width][new.keys_.view(torch.long)[0] == -2].clone()
    assert erased_rows.numel() == 8
    fresh, _ = insert(new, keys[:16], tids[:16])
    assert set(erased_rows.tolist()).issubset(fresh.tolist())
    assert new.num_rows(0) == 56


def test_rehash_refuses_overfull_destination(monkeypatch):
    monkeypatch.delenv("DEMB_DETERMINISM_MODE", raising=False)
    old = make_table(16, [2])
    candidates = torch.arange(4096)
    h = murmur3_fmix64(candidates.numpy()) & ((1 << 63) - 1)
    # All 17 keys belong to bucket 0 after a 2 -> 3 resize.
    keys = torch.cat(
        [
            candidates[torch.from_numpy(h % 96 // 16 == i)][:n]
            for i, n in ((0, 9), (3, 8))
        ]
    ).cuda()
    tids = torch.zeros_like(keys)
    rows, _ = insert(old, keys, tids)
    original = old.table_storage_.clone()
    new = make_table(16, [3])
    with pytest.raises(RuntimeError, match="overflow a destination bucket"):
        new.rehash_ordered_from(old, 0)
    assert torch.equal(old.table_storage_, original)
    assert torch.equal(lookup(old, keys, tids)[0], rows)
