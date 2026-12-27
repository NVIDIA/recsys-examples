# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import math

import pytest
import torch
from dynamicemb.key_ownership import murmur3_fmix64
from dynamicemb.scored_hashtable import ScoreArg, ScoreSpec, get_scored_table
from dynamicemb_extensions import (
    ScorePolicy,
    new_placement_counts,
    storage_key_placement,
)


def make_table(dtype, rows=True, bucket_capacity=128, policy=ScorePolicy.ACCUMULATE):
    return get_scored_table(
        capacity=[128],
        bucket_capacity=bucket_capacity,
        use_rows=rows,
        key_type=dtype,
        score_specs=[ScoreSpec(name="count", policy=policy)],
    )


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
        scores=delta, mask=mask,
    )
    status, slots, rows = result
    assert status.tolist() == [1] * width + [4, 0]
    assert slots[-2:].tolist() == [-(bucket + 1), -1]
    assert rows[-2:].tolist() == [-1, -1]
    assert (rows[:width] >= 0).all() and slots[:width].unique().numel() == width
    torch.testing.assert_close(table.keys_.view(torch.long).flatten()[slots[:width]], existing)
    expected = original + delta[:width]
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
    retained = (torch.empty_like(keys), torch.empty_like(keys))
    counts = new_placement_counts(ids, True)
    result = lookup_insert(
        table, keys, ids[:len(keys)], four_lanes, counts=counts,
        retained=retained,
    )
    status, slots, writes = result
    victim_keys, victim_tids = retained
    assert status.tolist() == [1] + [4] * 80
    assert slots.unique().numel() == 81 and (slots >= 0).all()
    assert (writes[1:] >= 0).all()
    torch.testing.assert_close(before.view(torch.long).flatten()[slots[1:]], victim_keys[:80])
    assert (victim_tids[:80] == 0).all()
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

    retained = (torch.empty_like(ids), torch.empty_like(ids))
    counts = new_placement_counts(ids, True)
    status, slots, writes = lookup_insert(
        table, incoming, ids, four_lanes, counts=counts, retained=retained
    )
    placed = (status == 2) | (status == 3)
    assert placed.sum().item() == 120
    eviction_positions = (status == 4).nonzero().flatten()
    assert eviction_positions.numel() == incoming.numel() - 120
    # Eight unprotected residents can be replaced. Filter only the failed jobs.
    from dynamicemb.lookup.key_placement import _retained_victims
    from dynamicemb_extensions import compact_placement

    _, _, num_eviction_requests, num_failed_evictions = compact_placement(
        torch.zeros_like(ids, dtype=torch.bool), status, torch.full_like(ids, -1),
        ids.new_zeros(1), False, counts,
    )
    assert num_eviction_requests == eviction_positions.numel()
    assert num_eviction_requests - num_failed_evictions == 8
    evicted_keys, evicted_tids = _retained_victims(
        retained, incoming.dtype, num_eviction_requests, num_failed_evictions
    )
    torch.testing.assert_close(evicted_keys.sort().values, residents[4:].sort().values)
    assert (evicted_tids == 0).all()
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
    assert (status[eviction_positions] == 4).all()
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

    status, _, _ = lookup_insert(table, keys, ids, four_lanes)
    torch.testing.assert_close(status == 1, keys < 8192)
    assert torch.all((status[1::2] == 2) | (status[1::2] == 3))
    # Check every physical byte, including unchanged residents and sentinels.
    physical_keys = table.keys_.view(torch.int64).cpu().numpy()
    expected = (murmur3_fmix64(physical_keys) >> 32).astype("uint8")
    torch.testing.assert_close(table.digests_.cpu(), torch.from_numpy(expected))


@pytest.mark.parametrize("dtype", [torch.int64, torch.uint64])
@pytest.mark.parametrize("four_lanes", [False, True])
@pytest.mark.parametrize("policy", [ScorePolicy.ASSIGN, ScorePolicy.LRU_LFU])
def test_reclaimed_reservations_and_full_bucket(dtype, four_lanes, policy):
    table = make_table(dtype, policy=policy)
    keys = torch.arange(128, device="cuda").to(dtype)
    tids = torch.zeros_like(keys, dtype=torch.long)
    ones = torch.ones_like(tids)
    table.insert(keys, tids, ScoreArg(name="count", value=ones))
    table.erase(keys[:3], tids[:3])
    incoming = torch.arange(200, 220, device="cuda").to(dtype)
    ids = tids[: len(incoming)]

    scores = torch.full_like(ids, 10)

    counts = new_placement_counts(ids, True)
    retained = (torch.empty_like(ids), torch.empty_like(ids))
    rows_before = table.row_counters_.clone()
    status, slots, writes = lookup_insert(
        table, incoming, ids, four_lanes, policy=policy,
        scores=scores, counts=counts, retained=retained,
    )
    victims, victim_tids = retained
    assert (status >= 2).all()
    assert slots[status == 3].unique().numel() == 3
    num_eviction_requests = int((status == 4).sum())
    assert num_eviction_requests == len(incoming) - 3
    torch.testing.assert_close(table.row_counters_, rows_before)
    assert (slots[status == 4] >= 0).all()
    assert (victim_tids[:num_eviction_requests] == 0).all()
    assert writes.unique().numel() == len(incoming)
    assert table.bucket_sizes.item() == 128
    assert set(victims[:num_eviction_requests].tolist()).issubset(set(range(3, 128)))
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
@pytest.mark.parametrize(
    "policy",
    [
        ScorePolicy.ACCUMULATE,
        ScorePolicy.LRU_LFU,
        ScorePolicy.CONST,
        ScorePolicy.ASSIGN,
        ScorePolicy.FLAG,
    ],
)
@pytest.mark.parametrize("ordered", [False, True])
def test_frequency_counter_pending_insert_and_resident_bypass(
    four_lanes, counter_width, policy, ordered, monkeypatch
):
    frequency = policy in (ScorePolicy.ACCUMULATE, ScorePolicy.LRU_LFU)
    table = make_table(
        torch.int64, policy=policy if frequency else ScorePolicy.ACCUMULATE
    )
    counters = make_table(torch.int64, rows=False, bucket_capacity=counter_width)
    keys = torch.arange(100, device="cuda")
    ids = torch.zeros_like(keys)
    ones = torch.ones_like(keys)
    table.insert(keys[:10], ids[:10], ScoreArg(name="count", value=ones[:10]))
    counter = (counters, 3)
    const = ScoreArg(name="count", policy=ScorePolicy.CONST)
    if ordered:
        monkeypatch.setenv("DEMB_DETERMINISM_MODE", "1")
    for delta in (1, 2):
        values = torch.full_like(keys, delta)
        status, _, _ = lookup_insert(
            table,
            keys,
            ids,
            four_lanes,
            policy=policy,
            scores={
                ScorePolicy.ACCUMULATE: values,
                ScorePolicy.LRU_LFU: values,
                ScorePolicy.ASSIGN: torch.full_like(keys, 17),
            }.get(policy),
            counter=counter,
            increments=None if frequency else values,
        )
        torch.testing.assert_close(status == 1, keys < 10)
        torch.testing.assert_close(status >= 2, (keys >= 10) & (delta == 2))
        counts, pending, _ = counters.lookup(keys, ids, const)
        torch.testing.assert_close(pending, (keys >= 10) & (delta == 1))
        assert (counts.long()[pending] == 1).all()
    actual, found, _ = table.lookup(keys, ids, const)
    assert found.all()
    # Only LFU uses counter totals as initial scores. The scratch word also
    # held rejected counter totals on the first call.
    hit, inserted = {
        ScorePolicy.ACCUMULATE: (4, 3),
        ScorePolicy.LRU_LFU: (4, 3),
        ScorePolicy.CONST: (1, 0),
        ScorePolicy.ASSIGN: (17, 17),
        ScorePolicy.FLAG: (1, 1),
    }[policy]
    assert (actual[:10] == hit).all()
    assert (actual[10:] == inserted).all()


@pytest.mark.parametrize("impl", ["sorted", "scalar"])
def test_cache_placement_keeps_batch_hits_in_main_and_overflow(impl, monkeypatch):
    from dynamicemb_extensions import cache_lookup_insert_evict

    monkeypatch.setenv("DYNAMICEMB_CACHE_LOOKUP_IMPL", impl)
    table = get_scored_table(
        capacity=[1024, 1024], bucket_capacity=1024, enable_overflow=True
    )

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
    status, slots, _ = lookup_insert(
        table, keys[-1:], ids[:1], four_lanes
    )
    assert slots.item() == previous.item() and status.item() == 3


@pytest.mark.parametrize("width", [128, 272, 1024])
@pytest.mark.parametrize("four_lanes", [False, True])
def test_counter_reservations_count_once_across_retries(width, four_lanes, monkeypatch):
    monkeypatch.delenv("DEMB_DETERMINISM_MODE", raising=False)
    table = make_table(torch.int64)
    specs = [ScoreSpec(name="count", policy=ScorePolicy.ACCUMULATE)]
    counter = get_scored_table([width], width, score_specs=specs)
    # All keys start in the last segment. Direct reservations compete for
    # the same slots and retries must wrap around to fill the bucket. Width
    # 272 also leaves one last segment after the 256th digest.
    candidates = torch.arange(width * width // 8, device="cpu")
    home = murmur3_fmix64(candidates.numpy()) % width
    keys = candidates[torch.from_numpy(home >= width - 16)][:width].cuda()
    ids = torch.zeros_like(keys)
    for start, end in [(0, width - 1), (width - 1, width)]:
        lookup_insert(
            table, keys[start:end], ids[start:end], four_lanes, counter=(counter, 3)
        )
        assert counter.bucket_sizes.item() == end
        assert (counter.slots_of(keys[:end], ids[:end]) >= 0).all()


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
    status, _, _ = lookup_insert(
        table,
        keys,
        ids[:3],
        four_lanes,
        counter=(counter, 3),
        increments=delta,
    )
    assert (status >= 2).tolist() == [False, True, True]
    const = ScoreArg(name="count", policy=ScorePolicy.CONST)
    counts, found, _ = counter.lookup(keys, ids[:3], const)
    assert found.tolist() == [True, False, False]
    assert counts[0].item() == 1 and counter.bucket_sizes.item() == 128
    assert counter.lookup(resident[1:], ids[1:], const)[1].all()


@pytest.mark.parametrize("four_lanes", [False, True])
@pytest.mark.parametrize("width", [48, 128, 1024])
@pytest.mark.parametrize("extra_miss", [0, 1])
@pytest.mark.parametrize("ordered", [False, True])
def test_counter_reclaims_and_protects_hits_across_blocks(
    four_lanes, width, extra_miss, ordered, monkeypatch
):
    # Half the full bucket reaches the threshold. Even with one more miss
    # than released slots, no pending insert may evict a hit from this batch.
    specs = [ScoreSpec(name="count", policy=ScorePolicy.ACCUMULATE)]
    counter = get_scored_table(
        capacity=[width], bucket_capacity=width, score_specs=specs
    )
    table = get_scored_table(
        capacity=[max(128, 2 * width)], bucket_capacity=128, score_specs=specs
    )
    resident = torch.arange(width, device="cuda")
    fresh = torch.arange(width // 2 + extra_miss, device="cuda") + width
    keys = torch.cat((fresh, resident))
    ids = torch.zeros_like(keys)
    prior = torch.where(resident % 2 == 0, 3, 1)
    counter.insert(resident, ids[:width], ScoreArg(name="count", value=prior))
    if ordered:
        monkeypatch.setenv("DEMB_DETERMINISM_MODE", "1")
    status, _, _ = lookup_insert(
        table,
        keys,
        ids,
        four_lanes,
        policy=ScorePolicy.ACCUMULATE,
        scores=torch.ones_like(keys),
        counter=(counter, 4),
    )
    admitted = (keys < width) & (keys % 2 == 0)
    torch.testing.assert_close(status >= 2, admitted)
    const = ScoreArg(name="count", policy=ScorePolicy.CONST)
    stored_scores, stored, _ = table.lookup(keys, ids, const)
    torch.testing.assert_close(stored, admitted)
    assert (stored_scores.long()[stored] == 4).all()
    scores, found, _ = counter.lookup(keys, ids, const)
    torch.testing.assert_close(found[keys < width], resident % 2 == 1)
    assert found[keys >= width].sum().item() == width // 2
    expected = torch.where(keys >= width, 1, 2)
    torch.testing.assert_close(scores.long()[found], expected[found])
    assert counter.bucket_sizes.item() == width


@pytest.mark.parametrize("indirect", [False, True])
def test_wide_counter_reuses_released_slots(indirect, monkeypatch):
    """All misses observe a full counter before admission frees any slots."""
    monkeypatch.delenv("DEMB_DETERMINISM_MODE", raising=False)
    table = make_table(torch.int64, rows=indirect)
    specs = [ScoreSpec(name="count", policy=ScorePolicy.ACCUMULATE)]
    counter = get_scored_table([1024], 1024, score_specs=specs)
    resident = torch.arange(1024, device="cuda")
    prior = torch.where(resident < 64, 2, 1)
    counter.insert(resident, torch.zeros_like(resident), ScoreArg(name="count", value=prior))

    # Force the large-batch dispatch. The 64 new keys need exactly the slots
    # released by the first 64 residents crossing the admission threshold.
    keys = torch.cat((resident[:64] + 1024, resident))
    query = torch.nn.functional.pad(keys, (32768, 0), value=-1)
    status, slots, rows = lookup_insert(
        table, query, torch.zeros_like(query), False,
        policy=ScorePolicy.ACCUMULATE, scores=torch.ones_like(query),
        counter=(counter, 3), counter_load_factor=1.0, allow_eviction=False,
        retained=(torch.empty_like(query), torch.empty_like(query)),
    )
    admitted = (query >= 0) & (query < 64)
    torch.testing.assert_close(status >= 2, admitted)
    torch.testing.assert_close(slots >= 0, admitted)
    torch.testing.assert_close(rows >= 0, admitted)
    assert (slots[~admitted] == -1).all() and (rows[~admitted] == -1).all()
    const = ScoreArg(name="count", policy=ScorePolicy.CONST)
    scores, found, _ = counter.lookup(keys, torch.zeros_like(keys), const)
    torch.testing.assert_close(found, keys >= 64)
    expected = torch.where(keys >= 1024, 1, 2)
    torch.testing.assert_close(scores.long()[found], expected[found])
    assert counter.bucket_sizes.item() == 1024


@pytest.mark.parametrize("width", [128, 1024])
def test_counter_minima_preserve_storage_victims(width, monkeypatch):
    monkeypatch.delenv("DEMB_DETERMINISM_MODE", raising=False)
    table = make_table(torch.int64)
    counter = make_table(torch.int64, rows=False, bucket_capacity=width)
    resident = torch.arange(128, device="cuda")
    waiting = torch.arange(width, device="cuda") + 128
    table.insert(resident, torch.zeros_like(resident),
                 ScoreArg(name="count", value=resident + 1))
    # Many equal minima, including a protected hit and higher-score neighbors.
    prior = torch.where(waiting % 2 == 0, 1, 2)
    counter.insert(waiting, torch.zeros_like(waiting),
                   ScoreArg(name="count", value=prior))

    fresh = torch.arange(64, device="cuda") + 128 + width
    keys = torch.cat((fresh, waiting[:1]))
    tids = torch.zeros_like(keys)
    retained = (torch.empty_like(keys), torch.empty_like(tids))
    status, _, _ = lookup_insert(
        table, keys, tids, False,
        counter=(counter, 3),
        increments=torch.where(keys % 2 == 0, 1, 3),
        retained=retained,
    )
    torch.testing.assert_close(status >= 2, keys % 2 != 0)
    torch.testing.assert_close(retained[0][:32].sort().values, resident[:32])
    assert (retained[1][:32] == 0).all()
    torch.testing.assert_close(counter.slots_of(keys, tids) >= 0, keys % 2 == 0)
    keep = waiting[1::2].contiguous()
    assert (counter.slots_of(keep, torch.zeros_like(keep)) >= 0).all()


@pytest.mark.parametrize("width", [48, 128, 256, 1024, 1040])
@pytest.mark.parametrize("four_lanes", [False, True])
def test_counter_victims_by_bucket(width, four_lanes, monkeypatch):
    """Small, large, oversubscribed and inactive buckets in one placement."""
    monkeypatch.delenv("DEMB_DETERMINISM_MODE", raising=False)
    specs = [ScoreSpec(name="count", policy=ScorePolicy.ACCUMULATE)]
    table = get_scored_table([128] * 4, 128, score_specs=specs)
    counter = get_scored_table([width] * 4, width, score_specs=specs)
    resident = torch.arange(width, device="cuda").repeat_interleave(4)
    tids = torch.arange(4, device="cuda").repeat(width)
    counter.insert(resident, tids, ScoreArg(name="count", value=resident + 1))

    # Key zero is the lowest score but must survive as a hit in each table.
    requests = [3, width // 2, width + 7, 0]
    fresh = torch.cat([torch.arange(n, device="cuda") for n in requests]) + width
    fresh_tids = torch.cat(
        [torch.full((n,), t, device="cuda") for t, n in enumerate(requests)]
    )
    keys = torch.cat((fresh, resident[:4]))
    ids = torch.cat((fresh_tids, tids[:4]))
    status, _, _ = lookup_insert(
        table, keys, ids, four_lanes,
        counter=(counter, width + 3),
    )
    assert (status == 0).all()
    const = ScoreArg(name="count", policy=ScorePolicy.CONST)
    old_counts, found, _ = counter.lookup(resident, tids, const)
    new_counts, inserted, _ = counter.lookup(fresh, fresh_tids, const)
    assert (old_counts.long()[resident == 0] == 2).all()
    assert (new_counts.long()[inserted] == 1).all()
    for tid, n in enumerate(requests):
        expected = (resident == 0) | (resident > n)
        torch.testing.assert_close(found[tids == tid], expected[tids == tid])
        assert inserted[fresh_tids == tid].sum().item() == min(n, width - 1)
    assert counter.bucket_sizes.tolist() == [width] * 4


@pytest.mark.parametrize("four_lanes", [False, True])
def test_storage_probability_reserves_only_accepted_misses(four_lanes):
    table = make_table(torch.int64)
    keys = torch.arange(65, device="cuda")
    ids = torch.zeros_like(keys)
    table.insert(keys[:16], ids[:16], ScoreArg(name="count", value=keys[:16]))
    decisions = keys.remainder(2) == 0
    status, _, _ = lookup_insert(
        table,
        keys,
        ids,
        four_lanes,
        mask=decisions,
    )
    torch.testing.assert_close(status == 1, keys < 16)
    torch.testing.assert_close(status == 2, decisions & (keys >= 16))


def test_read_rows_only_for_storage_hits():
    from dynamicemb_extensions import compact_placement, gather_cache_miss_rows

    table = get_scored_table(capacity=[128, 0], bucket_capacity=128, use_rows=True)
    keys = torch.arange(4, device="cuda")
    tids = keys.new_tensor([0, 0, 1, 1])
    score = ScoreArg(name="timestamp", policy=ScorePolicy.CONST)
    table.insert(keys[:1], tids[:1], score)
    status, slots, rows = lookup_insert(table, keys, tids, False, mask=keys < 3)
    assert status.tolist() == [1, 2, 5, 0]
    assert (slots[:2] >= 0).all() and slots[2:].tolist() == [-1, -1]
    assert (rows[:2] >= 0).all() and rows[2:].tolist() == [-1, -1]

    hits = torch.zeros_like(keys, dtype=torch.bool)
    work, refused = compact_placement(hits, status, torch.full_like(keys, -1),
                                      tids.new_zeros(1), True)
    misses, initialize, backfill, rejected, _ = work
    assert refused == 0 and misses.tolist() == [0, 1, 2]
    assert initialize.tolist() == [1, 2] and rejected.tolist() == [3]
    assert backfill.numel() == 0
    cache_slots = torch.arange(10, 14, device="cuda")
    destinations, tables, read_rows = gather_cache_miss_rows(
        misses, cache_slots, tids, rows, status
    )
    assert destinations.tolist() == [10, 11, 12] and tables.tolist() == [0, 0, 1]
    assert read_rows.tolist() == [rows[0].item(), -1, -1]


@pytest.mark.parametrize("width", [48, 128, 1024])
@pytest.mark.parametrize("indirect", [False, True])
@pytest.mark.parametrize("n", [1, 7, 8, 9, 31, 32, 33, 129, 257])
def test_cooperative_counter_mixed_warps(width, indirect, n, monkeypatch):
    """Borrow hit and tail lanes without changing the original key owner."""
    monkeypatch.delenv("DEMB_DETERMINISM_MODE", raising=False)
    specs = [ScoreSpec(name="count", policy=ScorePolicy.ACCUMULATE)]
    table = get_scored_table([512] * 3, 128, score_specs=specs, use_rows=indirect)
    counter = get_scored_table([width * 8, 0, width * 8], width, score_specs=specs)
    ids = torch.arange(n, device="cuda")
    tids = ids % 3
    keys = ids // 3
    hit = ids % 7 == 2
    existing = (~hit) & (tids != 1) & (ids % 5 == 0)
    delta = torch.where(ids % 4 == 1, 3, 1)
    if n > 2:
        table.insert(keys[hit], tids[hit], ScoreArg(name="count", value=delta[hit]))
    counter.insert(
        keys[existing],
        tids[existing],
        ScoreArg(name="count", value=torch.full_like(keys[existing], 2)),
    )
    # The mixed strategy handles large batches. Prefix whole blocks of
    # reserved keys to keep the last warp partial and its active keys unique.
    pad = (32768, 0)
    status, slots, rows = lookup_insert(
        table,
        torch.nn.functional.pad(keys, pad, value=-1),
        torch.nn.functional.pad(tids, pad),
        False,
        counter=(counter, 3),
        counter_load_factor=1.0,
        policy=ScorePolicy.ACCUMULATE,
        scores=torch.nn.functional.pad(delta, pad),
    )
    assert not status[:-n].any()
    status, slots, rows = status[-n:], slots[-n:], rows[-n:]
    admitted = ~hit & (existing | (delta == 3))
    torch.testing.assert_close(status == 1, hit)
    torch.testing.assert_close(status >= 2, admitted)
    # Placement reports flat physical slots. slots_of returns local indices.
    local = table.slots_of(keys, tids)
    base = table.table_bucket_offsets_[tids] * table.bucket_capacity_
    torch.testing.assert_close(slots, torch.where(local >= 0, base + local, -1))
    torch.testing.assert_close(rows >= 0, hit | admitted)
    const = ScoreArg(name="count", policy=ScorePolicy.CONST)
    values, found, _ = table.lookup(keys, tids, const)
    expected = delta + 2 * existing.long() + delta * hit
    torch.testing.assert_close(values.long()[found], expected[found])
    waiting = (tids != 1) & ~hit & ~admitted
    torch.testing.assert_close(counter.slots_of(keys, tids) >= 0, waiting)
    assert counter.bucket_sizes.sum().item() == waiting.sum().item()


@pytest.mark.parametrize(
    "width,n,load_factor,ordered,expected",
    [
        (64, 1, 0.0, False, []),
        (128, 1, 0.0, True, []),
        (128, 32768, 0.90, False, ["storage"]),
        (128, 32769, 0.90, False, ["storage", "counter"]),
        (128, 32769, 0.9999, False, ["storage"]),
        (128, 32768, 0.89, False, ["storage", "counter"]),
    ],
)
def test_placement_queries_only_needed_load_factors(
    width, n, load_factor, ordered, expected, monkeypatch
):
    if ordered:
        monkeypatch.setenv("DEMB_DETERMINISM_MODE", "0")
    else:
        monkeypatch.delenv("DEMB_DETERMINISM_MODE", raising=False)
    table = make_table(torch.int64, bucket_capacity=width)
    counter = make_table(torch.int64, rows=False, bucket_capacity=1024)
    sample_load_factor(table, table.key_table, load_factor)
    # Force a refresh on the next actual query. A skipped query leaves no
    # sample outstanding, even if the previous count was nonzero.
    table.invalidate_occupancy()
    keys = torch.full((n,), -1, device="cuda")
    keys[-1] = 1
    lookup_insert(
        table,
        keys,
        torch.zeros_like(keys),
        None,
        counter=(counter, 3),
        counter_load_factor=None,
    )
    assert table.key_table.has_pending_sample == ("storage" in expected)
    assert counter.key_table.has_pending_sample == ("counter" in expected)


def test_key_table_owns_tensors_without_retaining_python_table():
    import weakref

    table = make_table(torch.int64)
    native = table.key_table
    assert native is table.key_table
    owner = weakref.ref(table)
    del table
    assert owner() is None

    keys = torch.arange(8, device="cuda")
    tids = torch.zeros_like(keys)
    for expected_hit in (False, True):
        status, slots, rows = storage_key_placement(
            native, keys, tids, None, ScorePolicy.CONST, None, None, None,
            new_placement_counts(tids),
        )
        assert (slots >= 0).all() and (rows >= 0).all()
        assert ((status == 1) == expected_hit).all()


def test_key_table_rejects_incompatible_counter_before_mutation():
    table = make_table(torch.int64)
    counter = get_scored_table([128, 128], 128)
    keys = torch.arange(8, device="cuda")
    tids = torch.zeros_like(keys)
    with pytest.raises(RuntimeError, match="same number of tables"):
        storage_key_placement(
            table.key_table, keys, tids, None, ScorePolicy.CONST,
            (counter.key_table, 3), None, None, new_placement_counts(tids),
        )
    assert not table.bucket_sizes.any() and not counter.bucket_sizes.any()


def test_placement_and_lookup_share_cached_load_factor():
    table = make_table(torch.int64)
    keys = torch.arange(128, device="cuda")
    ids = torch.zeros_like(keys)
    score = torch.ones_like(keys)
    table.insert(keys[:-1], ids[:-1], ScoreArg(name="count", value=score[:-1]))
    storage = table.key_table
    assert storage.cached_load_factor() == 0
    torch.cuda.synchronize()
    assert table._prefer_four_lane_lookup()
    assert storage.cached_load_factor() == 127 / 128

    table.insert(keys[-1:], ids[-1:], ScoreArg(name="count", value=score[-1:]))
    assert storage.cached_load_factor() == 127 / 128
    torch.cuda.synchronize()
    assert storage.cached_load_factor() == 1.0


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
    counts = new_placement_counts(tids, True)
    retained = (torch.empty_like(tids), torch.empty_like(tids))
    previous_counts = table.row_counters_.clone()
    status, slots, writes = lookup_insert(
        table,
        keys,
        tids,
        four_lanes,
        counts=counts,
        retained=retained,
    )
    work, refused, num_eviction_requests, num_failed_evictions = compact_placement(
        torch.zeros_like(tids, dtype=torch.bool),
        status,
        torch.full_like(keys, -1),
        tids.new_zeros(1),
        False,
        counts,
    )
    torch.testing.assert_close(table.row_counters_, previous_counts + vacancies)
    assert (
        refused == 0
        and num_failed_evictions == 0
        and num_eviction_requests == len(keys) - vacancies
    )
    assert work[1].numel() == len(keys)
    if num_eviction_requests:
        assert (slots[status == 4] >= 0).all()
        assert torch.isin(retained[0][:num_eviction_requests], residents).all()
    assert writes.unique().numel() == len(keys) and (writes >= 0).all()
    _, found, actual_rows = table.lookup(
        keys, tids, ScoreArg(name="count", policy=ScorePolicy.CONST)
    )
    assert found.all()
    torch.testing.assert_close(actual_rows, writes)
    kept_scores, kept, _ = table.lookup(
        residents, torch.zeros_like(residents), ScoreArg(name="count", policy=ScorePolicy.CONST)
    )
    assert int((~kept).sum()) == num_eviction_requests
    torch.testing.assert_close(kept_scores.long()[kept], residents[kept])


@pytest.mark.parametrize(
    "width,ordered,impl", [(128, False, ""), (1024, True, ""),
                            (1024, False, "scalar"), (1024, False, "sorted")]
)
def test_fixed_cache_dispatch_skips_sampling(monkeypatch, width, ordered, impl):
    from dynamicemb_extensions import cache_key_placement

    if ordered:
        monkeypatch.setenv("DEMB_DETERMINISM_MODE", "1")
    else:
        monkeypatch.delenv("DEMB_DETERMINISM_MODE", raising=False)
    monkeypatch.setenv("DYNAMICEMB_CACHE_LOOKUP_IMPL", impl)
    table = get_scored_table(
        capacity=[1024], bucket_capacity=width, enable_overflow=True
    )
    keys = torch.arange(32, device="cuda")
    tids = torch.zeros_like(keys)
    placement = cache_key_placement(
        table.key_table, keys, tids, torch.ones_like(keys, dtype=torch.uint8),
        keys, new_placement_counts(tids),
    )
    placement.synchronize()
    assert not table.key_table.has_pending_sample
    assert table.key_table.estimated_size is None


def test_cache_rows_require_the_placement_wait_and_producer_stream(monkeypatch):
    from dynamicemb_extensions import cache_key_placement, compact_placement_results

    monkeypatch.delenv("DEMB_DETERMINISM_MODE", raising=False)
    monkeypatch.delenv("DYNAMICEMB_CACHE_LOOKUP_IMPL", raising=False)
    table = get_scored_table(
        capacity=[1024], bucket_capacity=1024, enable_overflow=True
    )
    keys = torch.arange(32, device="cuda")
    tids = torch.zeros_like(keys)
    counts = new_placement_counts(tids)
    placement = cache_key_placement(
        table.key_table, keys, tids,
        torch.ones_like(keys, dtype=torch.uint8), keys, counts,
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


@pytest.mark.parametrize(
    "n,sequence", [(0, True), (129, False), (33027, False), (33027, True)]
)
@pytest.mark.parametrize("ordered", [False, True])
def test_compacted_exchange_rows_stay_in_input_order(
    n, sequence, ordered, monkeypatch
):
    from dynamicemb_extensions import cache_key_placement, compact_placement_results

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

    def place(k, t, state, storage_rows):
        placement = cache_key_placement(
            table.key_table,
            k,
            t,
            state,
            storage_rows,
            new_placement_counts(t, False),
        )
        placement.synchronize()
        return compact_placement_results(placement, True, sequence)

    warm_keys = keys.view(torch.int64)[hit].view(torch.uint64)
    place(
        warm_keys, tids[hit], torch.ones_like(tids[hit], dtype=torch.uint8), rows[hit]
    )
    status = (indices % 6).byte()
    slots, miss, victims, init, rejected, split, backfill, *counts = place(
        keys, tids, status, rows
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


@pytest.mark.parametrize("four_lanes", [False, True])
def test_fixed_storage_rows_are_table_local(four_lanes):
    table = get_scored_table(
        capacity=[128, 128],
        bucket_capacity=128,
        use_rows=False,
        key_type=torch.int64,
        score_specs=[ScoreSpec(name="count", policy=ScorePolicy.ACCUMULATE)],
    )
    assert table.rows_ is table.row_counters_ is table.row_limits_ is None
    keys = torch.arange(128, device="cuda").repeat(2)
    ids = torch.arange(2, device="cuda").repeat_interleave(128)

    def check(k, t):
        status, slots, rows = lookup_insert(table, k, t, four_lanes)
        assert (rows >= 0).all() and (rows < 128).all()
        torch.testing.assert_close(slots, rows + t * 128)
        torch.testing.assert_close(table.keys_.view(torch.long).flatten()[slots], k)
        return status, slots

    _, initial = check(keys, ids)
    status, hits = check(keys, ids)
    assert (status == 1).all()
    torch.testing.assert_close(hits, initial)
    table.erase(keys[128:129], ids[128:129])
    _, reused = check(keys[128:129], ids[128:129])
    torch.testing.assert_close(reused, initial[128:129])
    check(keys[128:129] + 256, ids[128:129])
    status, hits = check(keys[:128], ids[:128])
    assert (status == 1).all()
    torch.testing.assert_close(hits, initial[:128])


@pytest.mark.parametrize(
    "four_lanes,deterministic", [(False, False), (True, False), (False, True)]
)
def test_allocate_rows_with_interleaved_tables_and_partial_warp(
    four_lanes, deterministic, monkeypatch
):
    if deterministic:
        monkeypatch.setenv("DEMB_DETERMINISM_MODE", "1")
    else:
        monkeypatch.delenv("DEMB_DETERMINISM_MODE", raising=False)
    table = get_scored_table(
        capacity=[128] * 3,
        bucket_capacity=128,
        use_rows=True,
        key_type=torch.int64,
        score_specs=[ScoreSpec(name="count", policy=ScorePolicy.ACCUMULATE)],
    )
    # Mix tables, hits, rejected keys and new rows within the same warp.
    i = torch.arange(211, device="cuda")
    ids, keys = i % 3, i // 3
    hit = i % 5 == 0

    def place(k, t, mask=None):
        return lookup_insert(table, k, t, four_lanes, mask=mask)

    _, _, initial = place(keys[hit], ids[hit])
    mask = i % 7 != 0
    status, slots, rows = place(keys, ids, mask)
    placed = hit | mask
    torch.testing.assert_close(status == 1, hit)
    torch.testing.assert_close(rows[hit], initial)
    torch.testing.assert_close(rows >= 0, placed)
    torch.testing.assert_close(rows[placed], table.rows_[slots[placed]])
    for tid in range(3):
        local = rows[placed & (ids == tid)]
        assert table.row_counters_[tid] == local.numel()
        torch.testing.assert_close(
            local.sort().values, torch.arange(local.numel(), device="cuda")
        )

    # No fresh rows on replay, including a reclaimed slot in the last table.
    before = table.row_counters_.clone()
    table.erase(keys[2:3], ids[2:3])
    _, new_slots, new_rows = place(keys, ids, mask)
    torch.testing.assert_close(new_slots, slots)
    torch.testing.assert_close(new_rows, rows)
    torch.testing.assert_close(table.row_counters_, before)


@pytest.mark.parametrize("num_tables", [128, 129])
def test_block_row_allocator_table_limit(num_tables):
    table = get_scored_table(
        capacity=[128] * num_tables, bucket_capacity=128, use_rows=True
    )
    # The final table exercises the last shared counter or the warp fallback.
    keys = torch.arange(97, device="cuda").repeat_interleave(2)
    tids = torch.tensor([0, num_tables - 1], device="cuda").repeat(97)
    _, slots, rows = lookup_insert(table, keys, tids, False)
    torch.testing.assert_close(rows, table.rows_[slots])
    for tid in (0, num_tables - 1):
        torch.testing.assert_close(
            rows[tids == tid].sort().values, torch.arange(97, device="cuda")
        )
    assert table.row_counters_.tolist() == [97] + [0] * (num_tables - 2) + [97]


def test_partial_row_allocator_is_rejected():
    table = make_table(torch.int64)
    table.row_limits_ = None
    with pytest.raises(TypeError, match="RowAllocator"):
        table._make_key_table()
    table.row_limits_ = table.row_counters_[:0]
    with pytest.raises(RuntimeError, match="row limits"):
        table._make_key_table()


def test_no_capacity_is_fatal_only_for_admitted_no_eviction_keys():
    table = get_scored_table(capacity=[128, 0], bucket_capacity=128, use_rows=True)
    key = torch.tensor([7], device="cuda")
    ids = torch.ones_like(key)
    status, _, _ = lookup_insert(
        table, key, ids, False, mask=key < 0, allow_eviction=False
    )
    assert status.item() == 0
    with pytest.raises(RuntimeError, match="NO_EVICTION"):
        lookup_insert(table, key, ids, False, allow_eviction=False)


def _prefer_frequent_victim(scores, cur_timestamp):
    # Logical order is LFU first, the physical order is timestamp first.
    return -float(scores[0])


def _ordered_rank(scores, cur_timestamp):
    # Use both logical columns. Passing a dummy timestamp reverses the ranking.
    freq = float(scores[0])
    return -freq if cur_timestamp > scores[1] else freq


def _custom_eviction_policy():
    from dynamicemb import DynamicEmbScoreStrategy as Score
    from dynamicemb.score.jit import make_eviction_policy

    return make_eviction_policy((Score.LFU, Score.TIMESTAMP), _ordered_rank)


@pytest.mark.parametrize("requests", [1, 7, 8, 9])
@pytest.mark.parametrize("width", [48, 128, 1024])
@pytest.mark.parametrize("indirect", [False, True])
def test_ordered_custom_ties_and_rows(monkeypatch, requests, width, indirect):
    # The eighth request switches from repeated minima to stable block sort.
    monkeypatch.setenv("DEMB_DETERMINISM_MODE", "0")
    policy = ScorePolicy.LRU_LFU
    table = get_scored_table(
        capacity=[width, width],
        bucket_capacity=width,
        use_rows=indirect,
        score_specs=[ScoreSpec(name="count", policy=policy)],
        eviction_policy=_custom_eviction_policy(),
    )

    def place(keys, retained=None):
        return lookup_insert(
            table,
            keys,
            torch.ones_like(keys),
            None,
            policy=policy,
            scores=torch.ones_like(keys),
            retained=retained,
        )

    keys = torch.arange(width, device="cuda")
    _, original, rows = place(keys)
    # Ties span lanes. The best candidate is pinned by the last batch input.
    frequency = (keys * 13) % 4 + 1
    table.scatter_score_blocks(1, original - width, torch.stack((keys, frequency), 1))
    positions = original.tolist()
    order = sorted(range(width), key=lambda i: (-(i * 13 % 4), positions[i]))
    incoming = torch.cat((keys[:requests] + width, keys[order[:1]]))
    retained = (torch.empty_like(incoming), torch.empty_like(incoming))
    status, slots, writes = place(incoming, retained)
    victims = order[1 : requests + 1]
    assert status.tolist() == [4] * requests + [1]
    torch.testing.assert_close(retained[0][:requests], keys[victims])
    assert retained[1][:requests].tolist() == [1] * requests
    torch.testing.assert_close(slots[:-1], original[victims])
    torch.testing.assert_close(writes[:-1], rows[victims])
    assert slots[-1] == original[order[0]]
    local = table.slots_of(incoming, torch.ones_like(incoming))
    torch.testing.assert_close(local, slots - width)


@pytest.mark.parametrize("width,four_lanes", [(48, False), (128, False), (128, True)])
@pytest.mark.parametrize("indirect", [False, True])
@pytest.mark.parametrize("custom", [False, True])
def test_dual_score_placement_victims(width, four_lanes, indirect, custom):
    eviction_policy = None
    if custom:
        from dynamicemb import DynamicEmbScoreStrategy as Score
        from dynamicemb.score.jit import make_eviction_policy

        eviction_policy = make_eviction_policy(
            (Score.LFU, Score.TIMESTAMP), _prefer_frequent_victim
        )
    policy = ScorePolicy.LRU_LFU
    table = get_scored_table(
        capacity=[width],
        bucket_capacity=width,
        use_rows=indirect,
        key_type=torch.int64,
        score_specs=[ScoreSpec(name="count", policy=policy)],
        eviction_policy=eviction_policy,
    )
    residents = torch.arange(width, device="cuda")
    ids = torch.zeros_like(residents)
    _, slots, rows = lookup_insert(
        table, residents, ids, four_lanes, policy=policy, scores=torch.ones_like(ids)
    )
    assert slots.unique().numel() == width and rows.unique().numel() == width
    # Oldest first within an LFU tie. The first candidate is also a batch hit
    # and must survive even when several warps compete for this bucket.
    freq = residents + 1 if custom else residents // (width // 2) + 1
    blocks = torch.stack((width - residents, freq), dim=1)
    table.scatter_score_blocks(0, slots, blocks)
    first = width - 1 if custom else width // 2 - 1
    count = width // 4
    keys = torch.cat((residents[[first]], residents[:count] + width))
    retained = (torch.empty_like(keys), torch.empty_like(keys))
    status, placed, writes = lookup_insert(
        table,
        keys,
        ids[: len(keys)],
        four_lanes,
        policy=policy,
        scores=torch.full_like(keys, 7),
        retained=retained,
    )
    assert status.tolist() == [1] + [4] * count
    assert placed.unique().numel() == len(keys) and (placed >= 0).all()
    victims = retained[0][:count]
    torch.testing.assert_close(victims.sort().values, residents[first - count : first])
    assert (retained[1][:count] == 0).all()
    torch.testing.assert_close(writes[1:], rows[victims])
    torch.testing.assert_close(table.slots_of(keys, ids[: len(keys)]), placed)
    after = table.gather_score_blocks(0, placed).long()
    assert (after[:, 0] > width).all()
    assert after[0, 1] == freq[first] + 7 and (after[1:, 1] == 7).all()


def test_dual_score_missing_eviction_policy_leaves_table_unlocked():
    policy = ScorePolicy.LRU_LFU
    table = make_table(torch.int64, policy=policy)
    keys = torch.arange(128, device="cuda")
    ids = torch.zeros_like(keys)
    delta = torch.ones_like(keys)
    lookup_insert(table, keys, ids, True, policy=policy, scores=delta)
    before = table.table_storage_.clone()
    table.eviction_policy_ = None
    with pytest.raises(RuntimeError, match="matching EvictionPolicy"):
        lookup_insert(table, keys, ids, True, policy=policy, scores=delta)
    torch.testing.assert_close(table.table_storage_, before)


def test_missing_eviction_policy_preserves_storage_and_counter(monkeypatch):
    policy = ScorePolicy.LRU_LFU
    table = make_table(torch.int64, policy=policy)
    table.eviction_policy_ = None
    table._key_table = table._make_key_table()
    counters = make_table(torch.int64, rows=False)
    keys = torch.arange(8, device="cuda")
    ids = torch.zeros_like(keys)
    counter = (counters, 2)
    before = [t.table_storage_.clone() for t in (table, counters)]
    for value in (None, "0", ""):
        if value is None:
            monkeypatch.delenv("DEMB_DETERMINISM_MODE", raising=False)
        else:
            monkeypatch.setenv("DEMB_DETERMINISM_MODE", value)
        with pytest.raises(RuntimeError, match="matching EvictionPolicy"):
            lookup_insert(
                table,
                keys,
                ids,
                None,
                policy=policy,
                counter=counter,
                scores=torch.ones_like(keys),
            )
        for t, snapshot in zip((table, counters), before):
            torch.testing.assert_close(t.table_storage_, snapshot)


def test_bound_eviction_policy_follows_determinism_mode(monkeypatch):
    table = make_table(torch.int64, policy=ScorePolicy.LRU_LFU)
    table.eviction_policy_ = _custom_eviction_policy()
    table._key_table = table._make_key_table()
    keys = torch.arange(8, device="cuda")
    for value in (None, "0", "", None):
        table.invalidate_occupancy()
        if value is None:
            monkeypatch.delenv("DEMB_DETERMINISM_MODE", raising=False)
        else:
            monkeypatch.setenv("DEMB_DETERMINISM_MODE", value)
        lookup_insert(
            table, keys, torch.zeros_like(keys), None,
            policy=ScorePolicy.LRU_LFU, scores=torch.ones_like(keys),
        )
        # Only ordinary placement queries the load factor.
        assert table.key_table.has_pending_sample == (value is None)
        if value is None:
            torch.cuda.synchronize()
            table.cached_load_factor()


def test_ordered_counter_uses_its_own_table_offsets(monkeypatch):
    monkeypatch.setenv("DEMB_DETERMINISM_MODE", "1")
    specs = [ScoreSpec(name="count", policy=ScorePolicy.ACCUMULATE)]
    table = get_scored_table([128, 128, 128], 128, score_specs=specs, use_rows=True)
    counter = get_scored_table([144, 0, 240], 48, score_specs=specs)
    keys = torch.arange(32, device="cuda").repeat_interleave(3)
    tids = torch.arange(3, device="cuda").repeat(32)
    layout = (counter, 3)

    def place(delta):
        return lookup_insert(
            table, keys, tids, False, policy=ScorePolicy.ACCUMULATE,
            scores=delta, counter=layout,
        )[0]

    # The middle table cannot remember counts, but can admit in one batch.
    assert (place(torch.where(tids == 2, 2, 1)) == 0).all()
    torch.testing.assert_close(counter.slots_of(keys, tids) >= 0, tids != 1)
    torch.testing.assert_close(place(torch.ones_like(keys)) >= 2, tids == 2)
    torch.testing.assert_close(counter.slots_of(keys, tids) >= 0, tids == 0)
    status = place(torch.where(tids == 1, 3, 1))
    torch.testing.assert_close(status == 1, tids == 2)
    torch.testing.assert_close(status >= 2, tids != 2)
    assert counter.bucket_sizes.sum().item() == 0
    assert table.row_counters_.tolist() == [32, 32, 32]


def test_ordered_counter_eviction_protects_late_hit_and_new_keys(monkeypatch):
    monkeypatch.setenv("DEMB_DETERMINISM_MODE", "1")
    keys = torch.arange(128, device="cuda")
    ids = torch.zeros_like(keys)
    previous = None
    for _ in range(3):
        table = make_table(torch.int64)
        counter = make_table(torch.int64, rows=False)
        layout = (counter, 5)

        def count(batch):
            status, slots, rows = lookup_insert(
                table, batch, ids[: len(batch)], False, counter=layout
            )
            assert (status == 0).all() and (slots == -1).all() and (rows == -1).all()
            return counter.slots_of(batch, ids[: len(batch)])

        # All scores tie except for one low-frequency victim. Its slot
        # must be chosen ahead of the other eligible slots.
        initial = count(keys)
        assert initial.sort().values.tolist() == list(range(128))
        by_slot = initial.argsort()
        protected = by_slot[:1]
        low = 100
        count(keys[initial != low])
        new = keys.flip(0) + 128
        batch = torch.cat((new[:-1], protected))
        slots = count(batch)
        expected = [low] + [i for i in range(1, 128) if i != low] + [0]
        assert slots.tolist() == expected
        assert counter.bucket_sizes.item() == 128
        assert (counter.slots_of(keys, ids) >= 0).sum().item() == 1
        counts = counter.gather_score_blocks(0, slots).long().flatten()
        assert counts.tolist() == [1] * 127 + [3]
        if previous is not None:
            torch.testing.assert_close((initial, slots), previous)
        previous = (initial, slots)


@pytest.mark.parametrize("policy", [ScorePolicy.ACCUMULATE, ScorePolicy.LRU_LFU])
def test_ordered_counter_totals_survive_storage_eviction(policy, monkeypatch):
    monkeypatch.setenv("DEMB_DETERMINISM_MODE", "1")
    table = make_table(torch.int64, policy=policy)
    counter = make_table(torch.int64, rows=False)
    keys = torch.arange(128, device="cuda")
    ids = torch.zeros_like(keys)
    layout = (counter, 5)

    def place(batch, delta, **kwargs):
        return lookup_insert(
            table,
            batch,
            ids[: len(batch)],
            False,
            policy=policy,
            scores=delta,
            counter=layout,
            **kwargs,
        )

    _, initial, _ = place(keys, torch.full_like(keys, 5))
    new = keys[:8] + 128
    assert (place(new, torch.full_like(new, 3))[0] == 0).all()
    residents = keys[initial.argsort()]
    batch = torch.cat((new, residents[:1]))
    delta = torch.arange(2, 2 + len(batch), device="cuda")
    retained = (torch.empty_like(batch), torch.empty_like(batch))
    status, slots, _ = place(batch, delta, retained=retained)
    assert status.tolist() == [4] * 8 + [1]
    assert slots.tolist() == list(range(1, 9)) + [0]
    torch.testing.assert_close(retained[0][:8], residents[1:9])
    assert retained[1][:8].tolist() == [0] * 8
    counts = table.gather_score_blocks(0, slots).long()[:, -1]
    torch.testing.assert_close(counts, delta + torch.where(batch >= 128, 3, 5))
    assert counter.bucket_sizes.item() == 0
    assert (counter.slots_of(new, ids[:8]) == -1).all()


@pytest.mark.parametrize("policy", [ScorePolicy.ASSIGN, ScorePolicy.LRU_LFU])
def test_ordered_mixed_bucket_evictions(policy, monkeypatch):
    monkeypatch.setenv("DEMB_DETERMINISM_MODE", "1")
    table = make_table(torch.int64, policy=policy)
    counter = make_table(torch.int64, rows=False)
    layout = (counter, 5)
    # Even keys go to the one storage bucket, odd keys to the one counter
    # bucket. The sentinel is 2 and must not alias storage bucket zero.
    keys = torch.arange(256, device="cuda")

    def place(batch, retained=None):
        delta = torch.where(batch % 2 == 0, 5, 1)
        assign = policy == ScorePolicy.ASSIGN
        return lookup_insert(
            table,
            batch,
            torch.zeros_like(batch),
            False,
            policy=policy,
            scores=torch.full_like(batch, 17) if assign else delta,
            increments=delta if assign else None,
            counter=layout,
            retained=retained,
        )

    _, original, original_rows = place(keys)
    storage_by_slot = keys[::2][original[::2].argsort()]
    waiting = keys[1::2].contiguous()
    counter_slots = counter.slots_of(waiting, torch.zeros_like(waiting))
    counter_by_slot = waiting[counter_slots.argsort()]

    # Protect slot zero in both tables with two late hits. Both buckets run
    # out of victims on their final request, with different failure semantics.
    batch = torch.cat((keys + 256, storage_by_slot[:1], counter_by_slot[:1]))
    retained = (torch.empty_like(batch), torch.empty_like(batch))
    status, slots, rows = place(batch, retained)
    assert status.tolist() == [4, 0] * 128 + [1, 0]
    assert slots[::2].tolist() == list(range(1, 128)) + [-1, 0]
    assert (slots[1::2] == -1).all() and (rows[1::2] == -1).all()
    torch.testing.assert_close(rows[:254:2], original_rows[storage_by_slot[1:]])
    torch.testing.assert_close(retained[0][:127], storage_by_slot[1:])
    assert retained[1][:128].tolist() == [0] * 127 + [-1]
    waiting = batch[1::2].contiguous()
    pending = counter.slots_of(waiting, torch.zeros_like(waiting))
    torch.testing.assert_close(pending, slots[::2])
    counts = counter.gather_score_blocks(0, pending[pending >= 0]).long()
    assert counts.flatten().tolist() == [1] * 127 + [2]
    assert table.bucket_sizes.item() == counter.bucket_sizes.item() == 128


@pytest.mark.parametrize("policy", [ScorePolicy.GLOBAL_TIMER, ScorePolicy.LRU_LFU])
@pytest.mark.parametrize("indirect", [False, True])
def test_ordered_storage_uses_one_batch_timestamp(policy, indirect, monkeypatch):
    monkeypatch.setenv("DEMB_DETERMINISM_MODE", "1")
    # Interleave two tables, each spanning many buckets and several scan tiles.
    keys = torch.arange(513, device="cuda").repeat_interleave(2)
    tids = torch.arange(2, device="cuda").repeat(513)
    previous = None
    for _ in range(3):
        table = get_scored_table(
            capacity=[2048, 2048],
            bucket_capacity=128,
            use_rows=indirect,
            key_type=torch.int64,
            score_specs=[ScoreSpec(name="count", policy=policy)],
        )

        def place(k, t):
            status, slots, rows = lookup_insert(
                table,
                k,
                t,
                False,
                policy=policy,
                scores=k + 1 if policy == ScorePolicy.LRU_LFU else None,
            )
            local = slots - t * 2048
            assert (local >= 0).all() and (local < 2048).all()
            if not indirect:
                torch.testing.assert_close(rows, local)
            blocks = torch.stack(
                [table.gather_score_blocks(j, local[t == j]).long() for j in range(2)],
                dim=1,
            ).flatten(0, 1)
            assert (blocks[:, 0] == blocks[0, 0]).all() and blocks[0, 0] > 0
            return status, slots, rows, blocks

        first, initial, initial_rows, before = place(keys, tids)
        assert (first == 2).all()
        more = keys + 256
        status, slots, rows, after = place(more, tids)
        hit = more < 513
        assert (status[hit] == 1).all() and (status[~hit] == 2).all()
        assert after[0, 0] > before[0, 0]
        torch.testing.assert_close(slots[hit], initial[512:])
        torch.testing.assert_close(rows[hit], initial_rows[512:])
        if policy == ScorePolicy.LRU_LFU:
            torch.testing.assert_close(after[:, 1], (more + 1) * (1 + hit.long()))
        if indirect:
            assert table.row_counters_.tolist() == [769, 769]
            for j in range(2):
                all_rows = torch.cat(
                    (initial_rows[tids == j], rows[~hit & (tids == j)])
                )
                torch.testing.assert_close(
                    all_rows.sort().values, torch.arange(769, device="cuda")
                )
        result = (initial, initial_rows, slots, rows)
        if previous is not None:
            torch.testing.assert_close(result, previous)
        previous = result


@pytest.mark.parametrize("width", [48, 128])
@pytest.mark.parametrize("policy", [ScorePolicy.GLOBAL_TIMER, ScorePolicy.LRU_LFU])
def test_ordered_storage_protects_late_hit_and_breaks_ties_by_slot(
    width, policy, monkeypatch
):
    monkeypatch.setenv("DEMB_DETERMINISM_MODE", "1")
    table = get_scored_table(
        capacity=[width],
        bucket_capacity=width,
        use_rows=True,
        key_type=torch.int64,
        score_specs=[ScoreSpec(name="count", policy=policy)],
    )

    def place(keys, **kwargs):
        return lookup_insert(
            table,
            keys,
            torch.zeros_like(keys),
            False,
            policy=policy,
            scores=torch.ones_like(keys) if policy == ScorePolicy.LRU_LFU else None,
            **kwargs,
        )

    residents = torch.arange(width, device="cuda")
    _, original, old_rows = place(residents)
    by_slot = original.argsort()
    # Every resident has the same timestamp and frequency. Protect slot zero
    # even though the hit is last, and do not evict any of the new arrivals.
    keys = torch.cat((residents + width, residents[by_slot[:1]]))
    retained = (torch.empty_like(keys), torch.empty_like(keys))
    status, slots, rows = place(keys, retained=retained)
    assert status.tolist() == [4] * width + [1]
    assert slots.tolist() == list(range(1, width)) + [-1, 0]
    torch.testing.assert_close(retained[0][: width - 1], residents[by_slot[1:]])
    assert retained[1][:width].tolist() == [0] * (width - 1) + [-1]
    torch.testing.assert_close(rows[: width - 1], old_rows[by_slot[1:]])
    assert rows[-2].item() == -1
    torch.testing.assert_close(table.slots_of(keys, torch.zeros_like(keys)), slots)


def test_ordered_storage_reclaim_and_no_eviction(monkeypatch):
    monkeypatch.setenv("DEMB_DETERMINISM_MODE", "1")
    table = make_table(torch.int64)
    keys = torch.arange(129, device="cuda")
    tids = torch.zeros_like(keys)
    _, initial, initial_rows = lookup_insert(table, keys[:128], tids[:128], False)
    table.erase(keys[:1], tids[:1])
    status, slots, rows = lookup_insert(
        table, keys[-1:], tids[-1:], False, allow_eviction=False
    )
    assert status.item() == 3
    torch.testing.assert_close(slots, initial[:1])
    torch.testing.assert_close(rows, initial_rows[:1])
    with pytest.raises(RuntimeError, match="NO_EVICTION"):
        lookup_insert(table, keys[:2], tids[:2], False, allow_eviction=False)
    # The hit was unlocked before reporting the failure.
    torch.testing.assert_close(table.slots_of(keys[1:2], tids[1:2]), initial[1:2])


@pytest.mark.parametrize(
    "storage_bucket_capacity,counter_bucket_capacity",
    [(128, 128), (128, 1024), (48, 256), (1024, 1024)],
)
@pytest.mark.parametrize("ranking", ["single", "dual", "custom"])
def test_ordered_full_bucket_rank_and_partial_transition(
    storage_bucket_capacity, counter_bucket_capacity, ranking, monkeypatch
):
    """Fill the last vacancy, protect late hits, then rank nonuniform scores."""
    monkeypatch.setenv("DEMB_DETERMINISM_MODE", "1")
    dual = ranking != "single"
    policy = ScorePolicy.LRU_LFU if dual else ScorePolicy.ACCUMULATE

    def make(size, score_policy):
        return get_scored_table(
            capacity=[size],
            bucket_capacity=size,
            score_specs=[ScoreSpec(name="count", policy=score_policy)],
        )

    table = make(storage_bucket_capacity, policy)
    if ranking == "custom":
        table.eviction_policy_ = _custom_eviction_policy()
    counter = make(counter_bucket_capacity, ScorePolicy.ACCUMULATE)
    layout = (counter, 5)

    def place(keys, increments, retained=None):
        return lookup_insert(
            table,
            keys,
            torch.zeros_like(keys),
            False,
            policy=policy,
            scores=increments,
            counter=layout,
            retained=retained,
        )

    resident = torch.arange(storage_bucket_capacity - 1, device="cuda")
    waiting = (
        torch.arange(counter_bucket_capacity - 1, device="cuda")
        + storage_bucket_capacity
    )
    _, slots, _ = place(resident, torch.full_like(resident, 5))
    place(waiting, torch.ones_like(waiting))
    pending = counter.slots_of(waiting, torch.zeros_like(waiting))
    freq = (resident * 13) % 7 + 1
    stamp = (resident * 11) % 19
    blocks = torch.stack((stamp, freq), dim=1) if dual else freq[:, None]
    table.scatter_score_blocks(0, slots, blocks.contiguous())
    counts = (waiting * 17) % 3 + 1
    counter.scatter_score_blocks(0, pending, counts[:, None].contiguous())

    # Reserve the first vacancy in each bucket for the first new key.
    # The last two inputs are hits and are ineligible even with a low score.
    new = torch.arange(storage_bucket_capacity, device="cuda") + 10000
    new_waiting = torch.arange(counter_bucket_capacity, device="cuda") + 20000
    batch = torch.cat((new, new_waiting, resident[:1], waiting[:1]))
    retained = (torch.empty_like(batch), torch.empty_like(batch))
    delta = torch.ones_like(batch)
    delta[:storage_bucket_capacity] = 5
    status, actual, _ = place(batch, delta, retained)

    def expected_order(values, positions):
        ranks = [
            tuple(reversed(row)) + (slot,)
            for row, slot in zip(values.tolist(), positions.tolist())
        ]
        return sorted(range(1, len(ranks)), key=ranks.__getitem__)

    if ranking == "custom":
        # The storage callback ignores timestamps when breaking frequency ties.
        # Counter eviction still uses its own ascending counts.
        blocks = -freq[:, None]
    victims = expected_order(blocks, slots)
    assert status[0].item() == 2 and (status[1:storage_bucket_capacity] == 4).all()
    assert actual[storage_bucket_capacity - 1].item() == -1
    torch.testing.assert_close(actual[1 : storage_bucket_capacity - 1], slots[victims])
    torch.testing.assert_close(
        retained[0][: storage_bucket_capacity - 2], resident[victims]
    )
    counter_order = expected_order(counts[:, None], pending)
    found = counter.slots_of(new_waiting, torch.zeros_like(new_waiting))
    torch.testing.assert_close(found[1:-1], pending[counter_order])
    assert found[0].item() >= 0 and found[-1].item() == -1
    assert table.bucket_sizes.item() == storage_bucket_capacity
    assert counter.bucket_sizes.item() == counter_bucket_capacity


@pytest.mark.parametrize("counter_width", [128, 1024])
def test_ordered_lookup_digest_collisions_and_wraparound(counter_width, monkeypatch):
    """Live keys may share the empty digest and span several probe segments."""
    monkeypatch.setenv("DEMB_DETERMINISM_MODE", "1")
    table = make_table(torch.int64)
    counter = make_table(torch.int64, rows=False, bucket_capacity=counter_width)
    layout = (counter, 3)

    # Start at the last segment of both tables. Select many matches for the
    # same digest, including keys that share a lane but have different slots.
    candidates = torch.arange(1 << 21)
    hashes = murmur3_fmix64(candidates.numpy())
    empty_digest = (int(murmur3_fmix64(-1)) >> 32) & 255
    same_digest = ((hashes >> 32) & 255) == empty_digest
    last = hashes % counter_width >= counter_width - 16
    keys = candidates[torch.from_numpy(same_digest & last)][:96].cuda()
    assert keys.numel() == 96

    def place(batch, delta):
        return lookup_insert(
            table, batch, torch.zeros_like(batch), False,
            policy=ScorePolicy.ACCUMULATE, scores=delta, counter=layout,
        )

    # Storage hits, counter hits and a reserved key share a partial warp.
    _, slots, _ = place(keys, torch.where(torch.arange(96, device="cuda") < 48, 3, 1))
    table.erase(keys[:1], torch.zeros_like(keys[:1]))
    counter.erase(keys[48:49], torch.zeros_like(keys[:1]))
    query = torch.stack((keys[1:48], keys[49:]), dim=1).flatten()
    query = torch.cat((query, query.new_tensor([-1])))
    status, actual, _ = place(query, torch.full_like(query, 2))
    torch.testing.assert_close(actual[:-1:2], slots[1:48])
    assert (status[:-1:2] == 1).all() and (status[1::2] >= 2).all()
    assert status[-1].item() == 0 and actual[-1].item() == -1
    assert counter.bucket_sizes.sum().item() == 0
    scores = table.gather_score_blocks(0, actual[1::2].contiguous())
    assert (scores.long() == 3).all()


@pytest.mark.parametrize("target", [3, 4])
def test_ordered_rehash_preserves_subsequent_victims_and_rows(monkeypatch, target):
    monkeypatch.setenv("DEMB_DETERMINISM_MODE", "1")
    width = 128
    policy = ScorePolicy.LRU_LFU

    def table(buckets):
        return get_scored_table(
            capacity=[width * buckets],
            bucket_capacity=width,
            use_rows=True,
            score_specs=[ScoreSpec(name="count", policy=policy)],
        )

    # Fill a single child. All scores tie after one ordered call, so victim
    # order is determined solely by the slots assigned during rehash.
    candidates = torch.arange(8192)
    hashes = murmur3_fmix64(candidates.numpy()) & ((1 << 63) - 1)
    group = candidates[torch.from_numpy(hashes % (target * width) < width)].cuda()
    residents = group[:width]
    ids = torch.zeros_like(residents)
    old = table(2)
    lookup_insert(old, residents, ids, None, policy=policy, scores=torch.ones_like(ids))
    queries = group[width : width + 16]
    tids = torch.zeros_like(queries)
    previous = None
    for _ in range(3):
        new = table(target)
        new.rehash_ordered_from(old, 0)
        expected = new.keys_.view(torch.long)[0, :16].clone()
        victim_rows = new.rows_[:16].clone()
        retained = (torch.empty_like(queries), torch.empty_like(tids))
        _, slots, rows = lookup_insert(
            new, queries, tids, None, policy=policy,
            scores=torch.full_like(tids, 2), retained=retained,
        )
        assert torch.equal(slots, torch.arange(16, device="cuda"))
        assert torch.equal(rows, victim_rows)
        assert torch.equal(retained[0], expected)
        if previous is not None:
            assert torch.equal(retained[0], previous)
        previous = retained[0]


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="requires two CUDA contexts")
@pytest.mark.parametrize("ordered", [False, True])
def test_eviction_policy_is_bound_to_table_device(monkeypatch, ordered):
    if ordered:
        monkeypatch.setenv("DEMB_DETERMINISM_MODE", "1")
    else:
        monkeypatch.delenv("DEMB_DETERMINISM_MODE", raising=False)
    policy = ScorePolicy.LRU_LFU
    tables = []
    for device in (0, 1):
        with torch.cuda.device(device):
            table = get_scored_table(
                capacity=[128],
                bucket_capacity=128,
                score_specs=[ScoreSpec(name="count", policy=policy)],
                eviction_policy=_custom_eviction_policy(),
            )
            assert table.eviction_policy_.device_index == device
            tables.append(table)

    for device, table in enumerate(tables):
        keys = torch.arange(128, device=f"cuda:{device}")
        ids = torch.zeros_like(keys)
        freq = keys + 1
        with torch.cuda.device(1 - device):
            def place(batch, scores):
                return lookup_insert(
                    table, batch, ids[: len(batch)], False, policy=policy, scores=scores
                )

            _, slots, _ = place(keys, freq)
            before = table.table_storage_.clone()
            with monkeypatch.context() as patch:
                patch.setattr(table, "eviction_policy_", tables[1 - device].eviction_policy_)
                with pytest.raises(RuntimeError, match="another CUDA context"):
                    place(keys, freq)
            torch.testing.assert_close(table.table_storage_, before)
            _, actual, _ = place(keys[:1] + 128, freq[:1])
            torch.testing.assert_close(actual, slots[-1:])
            assert torch.cuda.current_device() == 1 - device
