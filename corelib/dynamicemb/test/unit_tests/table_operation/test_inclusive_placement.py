# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import pytest
import torch
from dynamicemb.key_ownership import murmur3_fmix64
from dynamicemb.lookup.inclusive_cache_path import _table_layout
from dynamicemb.scored_hashtable import ScoreArg, ScoreSpec, get_scored_table
from dynamicemb_extensions import (
    ScorePolicy,
    new_placement_counts,
    storage_lookup_admit_insert,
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
    counts=None,
    retain_keys=False,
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
        retain_keys=retain_keys,
    )


@pytest.mark.parametrize("width,four_lanes", [(64, False), (128, False), (128, True)])
def test_protected_bucket_scores_and_unplaced_miss(width, four_lanes):
    table = make_table(torch.int64, bucket_capacity=width)
    candidates = torch.arange(2048)
    buckets = murmur3_fmix64(candidates.numpy()) % 128 // width
    # Exercise the last bucket, including bucket zero for the 128-slot layout.
    bucket = 128 // width - 1
    colliding = candidates[torch.from_numpy(buckets == bucket)][: width + 2].cuda()
    existing = colliding[:width]
    ids = torch.zeros_like(colliding)
    original = torch.arange(width, device=ids.device)
    original[-1] = -1  # A real UINT64_MAX score is already ineligible.
    table.insert(existing, ids[:width], ScoreArg(name="count", value=original))
    mask = torch.ones_like(ids, dtype=torch.bool)
    mask[-1] = False
    delta = torch.ones_like(ids)
    delta[width - 1] = 0
    result = lookup_insert(
        table, colliding, ids, four_lanes, policy=ScorePolicy.ACCUMULATE,
        scores=delta, mask=mask, insert_policy=ScorePolicy.ASSIGN,
        insert_scores=delta,
    )
    hits, _, _, _, status, writes, pending, victim_keys, slots, saved = result
    assert status.tolist() == [1] * width + [4, 0]
    assert slots[-2:].tolist() == [-(bucket + 1), -1]
    assert writes[-2:].tolist() == [-1, -1]
    assert pending[0].item() == width and victim_keys is None
    assert saved[-2:].tolist() == [1, 0]
    assert hits[:width].all() and slots[:width].unique().numel() == width
    torch.testing.assert_close(table.keys_.view(torch.long).flatten()[slots[:width]], existing)
    expected = original + delta[:width]
    torch.testing.assert_close(saved[:width].long(), expected)
    scores, found, _ = table.lookup(existing, ids[:width], ScoreArg(name="count", policy=ScorePolicy.CONST))
    assert found.all()
    torch.testing.assert_close(scores.long(), expected)


@pytest.mark.parametrize("four_lanes", [False, True])
def test_concurrent_warps_take_lowest_unprotected_scores(four_lanes):
    table = make_table(torch.int64)
    residents = torch.arange(128, device="cuda")
    ids = torch.zeros_like(residents)
    scores = residents.clone()
    scores[1] = -1  # Unqueried resident with a genuine UINT64_MAX score.
    table.insert(residents, ids, ScoreArg(name="count", value=scores))
    before = table.keys_.clone()
    keys = torch.cat((residents[:1], residents[:80] + 128))
    counts = new_placement_counts(ids)
    result = lookup_insert(
        table, keys, ids[:len(keys)], four_lanes, counts=counts,
        retain_keys=True,
    )
    _, _, _, _, status, writes, positions, victim_keys, slots, _ = result
    assert status.tolist() == [1] + [4] * 80
    assert slots.unique().numel() == 81 and (slots >= 0).all()
    assert (writes[1:] >= 0).all()
    torch.testing.assert_close(before.view(torch.long).flatten()[slots[positions[:80]]], victim_keys[:80].long())
    torch.testing.assert_close(victim_keys[:80].long().sort().values, residents[2:82])
    remaining_scores, found, _ = table.lookup(
        residents, ids, ScoreArg(name="count", policy=ScorePolicy.CONST)
    )
    torch.testing.assert_close(found, (residents < 2) | (residents >= 82))
    torch.testing.assert_close(remaining_scores.long()[found], scores[found])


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

    _, _, _, _, status, writes, pending, _, slots, _ = lookup_insert(
        table, incoming, ids, four_lanes
    )
    placed = (status == 2) | (status == 3)
    assert placed.sum().item() == 120
    full = (status == 4).nonzero().flatten()
    assert full.numel() == incoming.numel() - 120
    torch.testing.assert_close(pending[: full.numel()].sort().values, full)
    _, found, rows = table.lookup(
        incoming, ids, ScoreArg(name="count", policy=ScorePolicy.CONST)
    )
    # Direct inserts remain protected while the other inputs compete for the
    # eight original residents. Once every victim is reserved, misses stay -1.
    torch.testing.assert_close(found, writes >= 0)
    assert found[placed].all() and int(found.sum()) == 128
    torch.testing.assert_close(rows[found], writes[found])
    assert writes[placed].unique().numel() == 120
    assert int((status == 2).sum()) == 116
    assert int((status == 3).sum()) == 4
    assert (status[full] == 4).all()
    assert slots[found].unique().numel() == 128
    assert (slots[~found] == -1).all()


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

    stored, _, _, _, status, *_ = lookup_insert(table, keys, ids, four_lanes)
    torch.testing.assert_close(stored, keys < 8192)
    assert torch.all((status[1::2] == 2) | (status[1::2] == 3))
    # Check every physical byte, including unchanged residents and sentinels.
    physical_keys = table.keys_.view(torch.int64).cpu().numpy()
    expected = (murmur3_fmix64(physical_keys) >> 32).astype("uint8")
    torch.testing.assert_close(table.digests_.cpu(), torch.from_numpy(expected))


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

    scores = torch.full_like(ids, 10)

    counts = new_placement_counts(ids)
    rows_before = table.row_counters_.clone()
    hits, rows, admitted, _, status, writes, inputs, victims, slots, _ = lookup_insert(
        table, incoming, ids, four_lanes, insert_policy=ScorePolicy.ASSIGN,
        insert_scores=scores, counts=counts, retain_keys=True,
    )
    assert not hits.any() and (rows == -1).all() and admitted.all()
    assert slots[status == 3].unique().numel() == 3
    n_full = int((status == 4).sum())
    assert n_full == len(incoming) - 3
    torch.testing.assert_close(table.row_counters_, rows_before)
    assert (slots[inputs[:n_full]] >= 0).all()
    assert writes.unique().numel() == len(incoming)
    assert table.bucket_sizes.item() == 128
    assert set(victims[:n_full].tolist()).issubset(set(range(3, 128)))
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
        stored, _, admitted, totals, *_ = lookup_insert(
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
    hits, _, admitted, _, status, _, _, _, slots, _ = lookup_insert(
        table, keys[-1:], ids[:1], four_lanes
    )
    assert not hits.item() and admitted.item()
    assert slots.item() == previous.item() and status.item() == 3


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
    _, _, admitted, totals, *_ = lookup_insert(
        table,
        keys,
        ids[:3],
        four_lanes,
        counter=(_table_layout(counter), counter.bucket_sizes, 3),
        increments=delta,
    )
    assert admitted.tolist() == [False, True, True]
    assert totals.tolist() == [1, 3, 3]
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
    hits, _, accepted, totals, status, *_ = lookup_insert(
        table,
        keys,
        ids,
        four_lanes,
        mask=decisions,
    )
    torch.testing.assert_close(hits, keys < 16)
    torch.testing.assert_close(accepted, decisions & ~hits)
    torch.testing.assert_close(status == 2, accepted)
    assert totals is None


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
    counts = new_placement_counts(tids)
    previous_counts = table.row_counters_.clone()
    stored, _, admitted, _, _, writes, inputs, victims, slots, _ = lookup_insert(
        table,
        keys,
        tids,
        four_lanes,
        counts=counts,
        retain_keys=True,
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
    torch.testing.assert_close(table.row_counters_, previous_counts + vacancies)
    assert refused == 0 and n_full == len(keys) - vacancies
    assert work[1].numel() == len(keys)
    if n_full:
        assert (slots[inputs[:n_full]] >= 0).all()
        assert torch.isin(victims[:n_full].long(), residents).all()
    assert writes.unique().numel() == len(keys) and (writes >= 0).all()
    _, found, actual_rows = table.lookup(
        keys, tids, ScoreArg(name="count", policy=ScorePolicy.CONST)
    )
    assert found.all()
    torch.testing.assert_close(actual_rows, writes)
    kept_scores, kept, _ = table.lookup(
        residents, torch.zeros_like(residents), ScoreArg(name="count", policy=ScorePolicy.CONST)
    )
    assert int((~kept).sum()) == n_full
    torch.testing.assert_close(kept_scores.long()[kept], residents[kept])
