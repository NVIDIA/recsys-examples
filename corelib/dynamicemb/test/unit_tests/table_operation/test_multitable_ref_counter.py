# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Reference protection must be local to the logical table being modified."""

import pytest
import torch
from dynamicemb import scored_hashtable
from dynamicemb.scored_hashtable import ScoreArg, ScoreSpec, get_scored_table
from dynamicemb_extensions import InsertResult, ScorePolicy


@pytest.mark.parametrize("bucket_capacity", [128, 1024])
@pytest.mark.parametrize("key_type", [torch.int64, torch.uint64])
@pytest.mark.parametrize("policy", [ScorePolicy.ASSIGN, ScorePolicy.LRU_LFU])
@pytest.mark.parametrize("operation", ["insert", "collect", "evict", "overflow"])
@pytest.mark.parametrize("protected_table", [0, 1])
def test_multitable_reference_protection(
    bucket_capacity, key_type, policy, operation, protected_table
):
    assert torch.cuda.is_available()
    device = torch.cuda.current_device()
    table = get_scored_table(
        capacity=[bucket_capacity, bucket_capacity],
        bucket_capacity=bucket_capacity,
        key_type=key_type,
        score_specs=[ScoreSpec(name="score", policy=policy)],
        enable_overflow=operation == "overflow",
    )

    def score(n, value=1):
        return ScoreArg(
            name="score",
            value=torch.full((n,), value, dtype=torch.uint64, device=device),
        )

    # One bucket per table makes the victim independent of the key hash. Both
    # tables are full, but only one table holds references to its resident keys.
    keys = torch.arange(1, 2 * bucket_capacity + 1, device=device).to(key_type)
    tids = torch.arange(2, device=device).repeat_interleave(bucket_capacity)
    results = torch.empty(keys.numel(), dtype=table.result_type, device=device)
    slots = table.insert(keys, tids, score(keys.numel()), results)
    assert (results == InsertResult.INSERT.value).all()
    assert ((slots >= 0) & (slots < bucket_capacity)).all()
    held = tids == protected_table
    table.increment_counter(slots[held], tids[held])
    main_counters = table._ref_counter[: 2 * bucket_capacity].reshape(2, -1)
    assert (main_counters[protected_table] == 1).all()
    assert (main_counters[1 - protected_table] == 0).all()

    new_key = torch.tensor([2 * bucket_capacity + 1], device=device).to(key_type)
    new_tid = torch.ones(1, dtype=torch.int64, device=device)
    result = torch.empty(1, dtype=table.result_type, device=device)
    if operation == "insert":
        new_slot = table.insert(new_key, new_tid, score(1, 2), result)
    elif operation == "collect":
        new_slot, count, victims, victim_tids = table.insert(
            new_key, new_tid, score(1, 2), result, collect_evicted=True
        )
        assert count.item() == (0 if protected_table == 1 else 1)
        if count.item():
            assert victim_tids[0].item() == 1
            assert bucket_capacity < victims[0].item() <= 2 * bucket_capacity
    else:
        insert = (
            table.insert_and_evict_with_counter_and_overflow
            if operation == "overflow"
            else table.insert_and_evict
        )
        new_slot, count, victims, _, _, victim_tids = insert(
            new_key, new_tid, score(1, 2), result
        )
        # The eviction API also collects rejected inputs (Busy). Only an Evict
        # result identifies a displaced resident key; count alone does not.
        if protected_table == 0:
            assert count == 1
            assert victim_tids[0].item() == 1
            assert bucket_capacity < victims[0].item() <= 2 * bucket_capacity
        elif operation == "overflow":
            assert count == 0
        else:
            assert count == 1
            assert victims[0].item() == new_key.item()

    expected = (
        InsertResult.EVICT
        if protected_table == 0
        else InsertResult.INSERT
        if operation == "overflow"
        else InsertResult.BUSY
    )
    assert result.item() == expected.value
    if expected == InsertResult.EVICT:
        assert 0 <= new_slot.item() < bucket_capacity
    elif operation == "overflow":
        assert bucket_capacity <= new_slot.item() < table.capacity(table_id=1)
    else:
        assert new_slot.item() == -1

    lookup_score = ScoreArg(name="score", policy=ScorePolicy.CONST)
    _, found, retained_slots = table.lookup(keys, tids, lookup_score)
    assert found[held].all(), "An in-use key was evicted from its own table"
    assert torch.equal(retained_slots[held], slots[held])
    assert found[:bucket_capacity].all(), "Inserting into table 1 changed table 0"
    assert found[bucket_capacity:].sum().item() == bucket_capacity - (
        protected_table == 0
    )
    assert (main_counters[protected_table] == 1).all()
    table.decrement_counter(slots[held], tids[held])
    assert (table._ref_counter == 0).all()

    # Releasing references restores the ability to evict from the main table.
    released_key = torch.tensor([2 * bucket_capacity + 2], device=device).to(key_type)
    table.insert(released_key, new_tid, score(1, 3), result)
    assert result.item() == InsertResult.EVICT.value


@pytest.mark.parametrize("impl", ["scalar", "sorted"])
@pytest.mark.parametrize("policy", [ScorePolicy.CONST, ScorePolicy.GLOBAL_TIMER])
@pytest.mark.parametrize("exclusive_unique", [False, True])
def test_lookup_pins_main_and_overflow_once_per_hit(
    impl, policy, exclusive_unique, monkeypatch
):
    monkeypatch.setenv("DYNAMICEMB_CACHE_LOOKUP_IMPL", impl)
    cap = 1024
    device = torch.device("cuda")
    table = get_scored_table(
        capacity=[cap, cap],
        bucket_capacity=cap,
        key_type=torch.int64,
        score_specs=[ScoreSpec(name="score", policy=ScorePolicy.ASSIGN)],
        enable_overflow=True,
    )
    score = ScoreArg(name="score", policy=policy)
    keys = torch.arange(1, 2 * cap + 1, device=device)
    tids = torch.arange(2, device=device).repeat_interleave(cap)
    values = ScoreArg(name="score", value=torch.ones_like(keys, dtype=torch.uint64))
    results = torch.empty_like(keys, dtype=table.result_type)
    slots = table.insert(keys, tids, values, results)
    table.increment_counter(slots, tids)

    # Both main tables are full and pinned, so one new key per table must
    # land in its own overflow bucket.
    extra = keys.new_tensor([2 * cap + 1, 2 * cap + 2])
    extra_tids = tids.new_tensor([0, 1])
    result = torch.empty_like(extra, dtype=table.result_type)
    ovf_slots, *_ = table.insert_and_evict_with_counter_and_overflow(
        extra,
        extra_tids,
        ScoreArg(name="score", value=torch.ones_like(extra, dtype=torch.uint64)),
        result,
    )
    assert (ovf_slots >= cap).all()
    q = torch.cat((keys[::cap], extra, keys.new_tensor([10**7, -1])))
    qt = tids.new_tensor([0, 1, 0, 1, 0, 1])
    before = table._ref_counter.clone()
    _, hits, expected_slots = table.lookup_with_overflow(q, qt, score)
    assert hits.tolist() == [True, True, True, True, False, False]
    torch.testing.assert_close(table._ref_counter, before)
    expected = before.clone()
    expected[qt[:2] * cap + slots[::cap]] += 1
    expected[
        2 * cap + extra_tids * table.overflow_bucket_capacity_ + ovf_slots - cap
    ] += 1
    pinned_scores, pinned_hits, pinned_slots = table.lookup_with_overflow(
        q, qt, score, pin=True, exclusive_unique=exclusive_unique
    )
    stored_scores, _, _ = table.lookup_with_overflow(
        q, qt, ScoreArg(name="score", policy=ScorePolicy.CONST)
    )
    torch.testing.assert_close(stored_scores[hits], pinned_scores[hits])
    if policy == ScorePolicy.GLOBAL_TIMER:
        assert (pinned_scores[hits] > 1).all()
    torch.testing.assert_close(pinned_hits, hits)
    torch.testing.assert_close(pinned_slots, expected_slots)
    torch.testing.assert_close(table._ref_counter, expected)
    table.decrement_counter(pinned_slots, qt)
    torch.testing.assert_close(table._ref_counter, before)


@pytest.mark.parametrize("key_type", [torch.int64, torch.uint64])
def test_deterministic_waves_preserve_slots_and_existing_pins(monkeypatch, key_type):
    monkeypatch.setenv("DEMB_DETERMINISM_MODE", "1")
    cap = 128
    table = get_scored_table(
        capacity=[cap, cap],
        bucket_capacity=cap,
        key_type=key_type,
        score_specs=[ScoreSpec(name="score", policy=ScorePolicy.ASSIGN)],
        enable_overflow=True,
    )
    insert = table.insert_and_evict_with_counter_and_overflow
    score = ScoreArg(name="score", policy=ScorePolicy.CONST)
    resident = torch.tensor([1], device="cuda").to(key_type)
    tid = torch.ones(1, dtype=torch.int64, device="cuda")
    resident_slots, *_ = insert(resident, tid, score)
    table.increment_counter(resident_slots, tid)
    before = table._ref_counter.clone()

    # Interleave tables and reverse the input order. Only table 1 needs
    # overflow, and the last few waves have no input for table 0.
    keys = torch.arange(2 * cap + 1, 1, -1, device="cuda")
    tids = keys % 2
    tids[-1] = 1
    if key_type == torch.uint64:
        keys += torch.iinfo(torch.int64).min
    keys = keys.to(key_type)
    values = torch.arange(keys.numel(), device="cuda").to(torch.uint64)
    slots, count, *_ = insert(keys, tids, ScoreArg(name="score", value=values))
    assert count == 0
    assert (slots[tids == 0] < cap).all()
    assert (slots[tids == 1] >= cap).sum().item() == 2
    scores, hits, actual = table.lookup_with_overflow(keys, tids, score)
    assert hits.all()
    assert torch.equal(scores.view(torch.int64), values.view(torch.int64))
    assert torch.equal(slots, actual)
    assert torch.equal(table._ref_counter, before)
    table.decrement_counter(resident_slots, tid)


def test_deterministic_wave_failure_releases_temporary_pins(monkeypatch):
    monkeypatch.setenv("DEMB_DETERMINISM_MODE", "1")
    table = get_scored_table(capacity=[128], bucket_capacity=128, enable_overflow=True)
    keys = torch.tensor([1, 2], device="cuda")
    tids = torch.zeros_like(keys)
    score = ScoreArg(name="timestamp", policy=ScorePolicy.CONST)

    insert = scored_hashtable.table_insert_and_evict

    def fail_second_wave(*args, **kwargs):
        if table._ref_counter.sum().item():
            raise RuntimeError("injected wave failure")
        return insert(*args, **kwargs)

    monkeypatch.setattr(scored_hashtable, "table_insert_and_evict", fail_second_wave)
    with pytest.raises(RuntimeError, match="injected wave failure"):
        table.insert_and_evict_with_counter_and_overflow(keys, tids, score)
    assert torch.count_nonzero(table._ref_counter).item() == 0
