# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import pytest
import torch
from dynamicemb.key_ownership import murmur3_fmix64
from dynamicemb.lookup.inclusive_cache_path import _table_layout
from dynamicemb.scored_hashtable import ScoreArg, ScoreSpec, get_scored_table
from dynamicemb_extensions import (
    ScorePolicy,
    evict_storage_misses,
    new_placement_counts,
    storage_lookup_admit_insert,
    undo_storage_inserts,
    undo_storage_evictions,
)


def make_table(dtype, rows=True, bucket_capacity=128):
    return get_scored_table(
        capacity=[128],
        bucket_capacity=bucket_capacity,
        use_rows=rows,
        key_type=dtype,
        score_specs=[ScoreSpec(name="count", policy=ScorePolicy.ACCUMULATE)],
    )


def lookup_insert(
    table,
    keys,
    ids,
    four_lanes,
    *,
    policy=ScorePolicy.CONST,
    scores=None,
    counter=None,
    increments=None,
    mask=None,
    insert_policy=ScorePolicy.CONST,
    insert_scores=None,
    counts=None
):
    return storage_lookup_admit_insert(
        keys,
        ids,
        _table_layout(table),
        table.rows_,
        scores,
        policy,
        counter,
        increments,
        mask,
        four_lanes,
        table.bucket_sizes,
        table.row_counters_,
        table.row_limits_,
        insert_policy,
        insert_scores,
        False,
        new_placement_counts(ids) if counts is None else counts,
    )


def undo(table, ids, journal):
    undo_storage_inserts(
        _table_layout(table),
        table.bucket_sizes,
        table.rows_,
        table.row_counters_,
        ids,
        journal,
    )


@pytest.mark.parametrize("four_lanes", [False, True])
def test_colliding_storage_misses_wrap_to_first_segment(four_lanes):
    table = make_table(torch.int64)
    candidates = torch.arange(4096, device="cpu")
    # Every key starts in the last 16-slot segment of the same 128-slot bucket.
    home_slots = murmur3_fmix64(candidates.numpy()) % 128
    keys = candidates[torch.from_numpy(home_slots >= 112)].cuda()
    residents, incoming = keys[:12], keys[12:268]
    ids = torch.zeros_like(incoming)
    table.insert(residents, ids[:12], ScoreArg(name="count", value=ids[:12]))
    table.erase(residents[:4], ids[:4])

    _, _, _, _, journal, writes, pending, _ = lookup_insert(
        table, incoming, ids, four_lanes
    )
    placed = journal >= 0
    assert placed.sum().item() == 120
    assert ((journal[placed] & 2) != 0).sum().item() == 4
    full = (journal == -2).nonzero().flatten()
    assert full.numel() == incoming.numel() - 120
    torch.testing.assert_close(pending[: full.numel()].sort().values, full)
    _, found, rows = table.lookup(
        incoming, ids, ScoreArg(name="count", policy=ScorePolicy.CONST)
    )
    torch.testing.assert_close(found, placed)
    torch.testing.assert_close(rows[placed], writes[placed])
    assert writes[placed].unique().numel() == 120


@pytest.mark.parametrize("four_lanes", [False, True])
def test_storage_publication_preserves_neighbor_digests(four_lanes):
    table = get_scored_table(capacity=[8192], bucket_capacity=128, use_rows=True)
    initial = torch.arange(4096, device="cuda")
    ids = torch.zeros_like(initial)
    score = ScoreArg(name="timestamp", policy=ScorePolicy.CONST)
    table.insert(initial, ids, score)
    table.erase(initial[::4].contiguous(), ids[:1024])
    residents = initial[initial % 4 != 0]
    keys = torch.stack((residents, residents + 8192), dim=1).flatten()
    ids = torch.zeros_like(keys)
    before = table.digests_.clone()

    stored, _, _, _, journal, _, _, _ = lookup_insert(table, keys, ids, four_lanes)
    torch.testing.assert_close(stored, keys < 8192)
    assert torch.all(journal[1::2] >= 0)
    # Check every physical byte, including unchanged residents and sentinels.
    physical_keys = table.keys_.view(torch.int64).cpu().numpy()
    expected = (murmur3_fmix64(physical_keys) >> 32).astype("uint8")
    torch.testing.assert_close(table.digests_.cpu(), torch.from_numpy(expected))
    undo(table, ids, journal)
    torch.testing.assert_close(table.digests_, before)


@pytest.mark.parametrize("dtype", [torch.int64, torch.uint64])
@pytest.mark.parametrize("four_lanes", [False, True])
def test_reclaimed_reservations_and_full_bucket(dtype, four_lanes):
    table = make_table(dtype)
    keys = torch.arange(128, device="cuda").to(dtype)
    tids = torch.zeros_like(keys, dtype=torch.long)
    ones = torch.ones_like(tids)
    table.insert(keys, tids, ScoreArg(name="count", value=ones))
    table.erase(keys[:3], tids[:3])
    incoming = torch.arange(200, 220, device="cuda").to(dtype)
    ids = tids[: len(incoming)]
    layout = _table_layout(table)

    scores = torch.full_like(ids, 10)

    def place():
        return lookup_insert(
            table,
            incoming,
            ids,
            four_lanes,
            insert_policy=ScorePolicy.ASSIGN,
            insert_scores=scores,
        )

    previous = table.keys_.clone()
    _, _, _, _, journal, _, _, _ = place()
    undo(table, ids, journal)
    torch.testing.assert_close(table.keys_, previous)
    hits, rows, admitted, _, journal, writes, pending, initial = place()
    assert not hits.any() and (rows == -1).all() and admitted.all()
    claimed = journal[journal >= 0]
    assert len(claimed.unique()) == 3 and (claimed & 2).all()
    n_full = int((journal == -2).sum())
    assert n_full == len(incoming) - 3
    # Ordinary lookup already sees exactly the successful inserts, with rows.
    _, present, assigned = table.lookup(
        incoming, ids, ScoreArg(name="count", policy=ScorePolicy.CONST)
    )
    torch.testing.assert_close(present, journal >= 0)
    torch.testing.assert_close(assigned[present], writes[present])
    n, victims, _, _ = evict_storage_misses(
        layout,
        table.bucket_sizes,
        table.rows_,
        incoming,
        ids,
        initial,
        journal,
        writes,
        torch.arange(len(incoming), device=ids.device),
        pending[:n_full],
        True,
    )
    slots = writes
    assert slots.unique().numel() == len(incoming)
    assert table.bucket_sizes.item() == 128 and n.item() == len(incoming) - 3
    assert set(victims[: n.item()].tolist()).issubset(set(range(3, 128)))
    result, found, _, actual = table.lookup(
        incoming,
        ids,
        ScoreArg(name="count", policy=ScorePolicy.CONST),
        return_slots=True,
    )
    assert found.all()
    torch.testing.assert_close(result.long(), scores)
    torch.testing.assert_close(table._rows_of(actual, ids, False), writes)


@pytest.mark.parametrize("four_lanes", [False, True])
@pytest.mark.parametrize("counter_width", [48, 128])
def test_frequency_counter_pending_insert_and_resident_bypass(
    four_lanes, counter_width
):
    table = make_table(torch.int64)
    counters = make_table(torch.int64, rows=False, bucket_capacity=counter_width)
    keys = torch.arange(100, device="cuda")
    ids = torch.zeros_like(keys)
    ones = torch.ones_like(keys)
    table.insert(keys[:10], ids[:10], ScoreArg(name="count", value=ones[:10]))
    counter = (_table_layout(counters), counters.bucket_sizes, 3)
    const = ScoreArg(name="count", policy=ScorePolicy.CONST)
    for delta in (1, 2):
        values = torch.full_like(keys, delta)
        stored, _, admitted, totals, journal, _, _, _ = lookup_insert(
            table,
            keys,
            ids,
            four_lanes,
            policy=ScorePolicy.ACCUMULATE,
            scores=values,
            counter=counter,
            increments=values,
        )
        torch.testing.assert_close(stored, keys < 10)
        torch.testing.assert_close(admitted, (keys >= 10) & (delta == 2))
        assert (totals[~stored] == (1 if delta == 1 else 3)).all()
        _, pending, _ = counters.lookup(keys, ids, const)
        torch.testing.assert_close(pending, (keys >= 10) & (delta == 1))
        undo(table, ids, journal)
    actual, _, _ = table.lookup(keys[:10], ids[:10], const)
    assert (actual == 4).all()


@pytest.mark.parametrize("impl", ["sorted", "scalar"])
def test_cache_placement_keeps_batch_hits_in_main_and_overflow(impl, monkeypatch):
    from dynamicemb_extensions import (
        cache_lookup_and_insert_and_evict,
        finish_cache_insert,
    )

    monkeypatch.setenv("DYNAMICEMB_CACHE_LOOKUP_IMPL", impl)
    table = get_scored_table(
        capacity=[1024, 1024], bucket_capacity=1024, enable_overflow=True
    )
    layout = (
        _table_layout(table),
        table.overflow_table_storage_,
        table.overflow_bucket_capacity_,
        table.overflow_output_offsets_,
        table._ref_counter,
    )

    def place(keys, ids, stored, admitted):
        args = (layout, table.bucket_sizes, table.overflow_bucket_sizes, keys, ids)
        result = cache_lookup_and_insert_and_evict(*args, stored, admitted, True)
        assert result[-1].item() == 0
        finish_cache_insert(*args, *result, True)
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


@pytest.mark.parametrize("four_lanes", [False, True])
def test_reservation_prefers_reclaimed_before_first_empty(four_lanes):
    import numpy as np
    from dynamicemb.key_ownership import murmur3_fmix64

    table = make_table(torch.int64)
    # Wrap around from the last aligned segment to the first.
    group = np.flatnonzero((murmur3_fmix64(np.arange(4096)) & 112) == 112)
    keys = torch.as_tensor(group[:21], device="cuda")
    ids = torch.zeros_like(keys)
    single_score = ScoreArg(name="count", value=torch.ones_like(keys[:1]))
    for i in range(20):
        table.insert(keys[i : i + 1], ids[:1], single_score)
    _, _, _, previous = table.lookup(
        keys[2:3],
        ids[:1],
        ScoreArg(name="count", policy=ScorePolicy.CONST),
        return_slots=True,
    )
    table.erase(keys[2:3], ids[:1])
    hits, _, admitted, _, journal, _, _, _ = lookup_insert(
        table, keys[-1:], ids[:1], four_lanes
    )
    assert not hits.item() and admitted.item()
    assert journal.item() // 4 == previous.item() and journal.item() & 2
    undo(table, ids[:1], journal)


@pytest.mark.parametrize("four_lanes", [False, True])
def test_pending_counter_insert_reuses_slot_freed_by_admission(four_lanes):
    table, counter = make_table(torch.int64), make_table(torch.int64, rows=False)
    resident = torch.arange(128, device="cuda")
    values = torch.ones_like(resident)
    values[0] = 2
    ids = torch.zeros_like(resident)
    counter.insert(resident, ids, ScoreArg(name="count", value=values))
    # The first key needs a counter in a full bucket. The second releases one
    # this batch. The third passes on first sight and needs no counter slot.
    keys = resident.new_tensor([999, 0, 777])
    delta = resident.new_tensor([1, 1, 3])
    _, _, admitted, totals, journal, _, _, _ = lookup_insert(
        table,
        keys,
        ids[:3],
        four_lanes,
        counter=(_table_layout(counter), counter.bucket_sizes, 3),
        increments=delta,
    )
    assert admitted.tolist() == [False, True, True]
    assert totals.tolist() == [1, 3, 3]
    undo(table, ids[:3], journal)
    const = ScoreArg(name="count", policy=ScorePolicy.CONST)
    counts, found, _ = counter.lookup(keys, ids[:3], const)
    assert found.tolist() == [True, False, False]
    assert counts[0].item() == 1 and counter.bucket_sizes.item() == 128
    assert counter.lookup(resident[1:], ids[1:], const)[1].all()


@pytest.mark.parametrize("four_lanes", [False, True])
def test_storage_probability_reserves_only_accepted_misses(four_lanes):
    table = make_table(torch.int64)
    keys = torch.arange(65, device="cuda")
    ids = torch.zeros_like(keys)
    table.insert(keys[:16], ids[:16], ScoreArg(name="count", value=keys[:16]))
    decisions = keys.remainder(2) == 0
    hits, _, accepted, totals, journal, _, _, _ = lookup_insert(
        table,
        keys,
        ids,
        four_lanes,
        mask=decisions,
    )
    torch.testing.assert_close(hits, keys < 16)
    torch.testing.assert_close(accepted, decisions & ~hits)
    torch.testing.assert_close(journal >= 0, accepted)
    assert totals is None
    undo(table, ids, journal)


def test_placement_uses_its_own_cutoff_on_the_same_completed_count():
    from dynamicemb.lookup.inclusive_placement import _FOUR_LANE_PLACEMENT_LOAD

    table = make_table(torch.int64)
    keys = torch.arange(128, device="cuda")
    ids = torch.zeros_like(keys)
    score = torch.ones_like(keys)
    table.insert(keys[:-1], ids[:-1], ScoreArg(name="count", value=score[:-1]))
    assert not table._prefer_four_lane_lookup(_FOUR_LANE_PLACEMENT_LOAD)
    torch.cuda.synchronize()
    assert table._prefer_four_lane_lookup()
    assert not table._prefer_four_lane_lookup(_FOUR_LANE_PLACEMENT_LOAD)
    assert table._pending_storage_load is None

    table.insert(keys[-1:], ids[-1:], ScoreArg(name="count", value=score[-1:]))
    assert not table._prefer_four_lane_lookup(_FOUR_LANE_PLACEMENT_LOAD)
    torch.cuda.synchronize()
    assert table._prefer_four_lane_lookup(_FOUR_LANE_PLACEMENT_LOAD)


@pytest.mark.parametrize("vacancies", [0, 5, 16])
@pytest.mark.parametrize("four_lanes", [False, True])
def test_eviction_count_and_launch_for_full_mixed_and_reserved_batches(
    vacancies, four_lanes
):
    from dynamicemb_extensions import compact_placement, new_placement_counts

    table = make_table(torch.int64)
    residents = torch.arange(128 - vacancies, device="cuda")
    table.insert(
        residents, torch.zeros_like(residents), ScoreArg(name="count", value=residents)
    )
    keys = torch.arange(200, 216, device="cuda")
    tids = torch.zeros_like(keys)
    layout = _table_layout(table)
    counts = new_placement_counts(tids)
    previous_counts = table.row_counters_.clone()
    previous_rows = table.rows_.clone()
    stored, _, admitted, _, journal, writes, pending, initial = lookup_insert(
        table,
        keys,
        tids,
        four_lanes,
        counts=counts,
    )
    work, refused, n_full = compact_placement(
        torch.zeros_like(stored),
        stored,
        admitted,
        torch.full_like(keys, -1),
        tids.new_zeros(1),
        False,
        counts,
    )
    assert refused == 0 and n_full == len(keys) - vacancies
    assert work[1].numel() == len(keys)
    _, before, direct_rows = table.lookup(
        keys, tids, ScoreArg(name="count", policy=ScorePolicy.CONST)
    )
    torch.testing.assert_close(before, journal >= 0)
    torch.testing.assert_close(direct_rows[before], writes[before])
    if n_full:
        count, victims, _, replacements = evict_storage_misses(
            layout,
            table.bucket_sizes,
            table.rows_,
            keys,
            tids,
            initial,
            journal,
            writes,
            work[1],
            pending[:n_full],
            True,
        )
        assert count.item() == n_full and torch.isin(victims[:n_full], residents).all()
    assert writes.unique().numel() == len(keys) and (writes >= 0).all()
    _, found, actual_rows = table.lookup(
        keys, tids, ScoreArg(name="count", policy=ScorePolicy.CONST)
    )
    assert found.all()
    torch.testing.assert_close(actual_rows, writes)
    if n_full:
        undo_storage_evictions(layout, replacements)
    undo(table, tids, journal)
    torch.testing.assert_close(table.rows_, previous_rows)
    torch.testing.assert_close(table.row_counters_, previous_counts)
    assert not table.lookup(
        keys, tids, ScoreArg(name="count", policy=ScorePolicy.CONST)
    )[1].any()
    restored_scores, restored, _ = table.lookup(
        residents,
        torch.zeros_like(residents),
        ScoreArg(name="count", policy=ScorePolicy.CONST),
    )
    assert restored.all()
    torch.testing.assert_close(restored_scores.long(), residents)
