# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Frequency admission and counter placement across probe strategies."""

import pytest
import torch
from dynamicemb.key_ownership import murmur3_fmix64
from dynamicemb.scored_hashtable import ScoreArg, ScoreSpec, get_scored_table
from dynamicemb_extensions import ScorePolicy, storage_key_placement
from hash_helpers import keys_in_last_segment
from placement_helpers import lookup_insert, make_table


@pytest.fixture(params=["scalar", "cooperative", "ordered"])
def probe_mode(request, monkeypatch):
    # Ordered placement bypasses load-based kernel selection.
    if request.param == "ordered":
        monkeypatch.setenv("DEMB_DETERMINISM_MODE", "1")
    else:
        monkeypatch.delenv("DEMB_DETERMINISM_MODE", raising=False)
    return request.param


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
def test_frequency_counter_pending_insert_and_resident_bypass(
    probe_mode, counter_width, policy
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
    for delta in (1, 2):
        values = torch.full_like(keys, delta)
        status, _, _ = lookup_insert(
            table,
            keys,
            ids,
            probe_mode == "cooperative",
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
    keys = keys_in_last_segment(width, width)
    ids = torch.zeros_like(keys)
    for start, end in [(0, 1), (1, 2), (2, width - 1), (width - 1, width)]:
        status, _, _ = lookup_insert(
            table, keys[start:end], ids[start:end], four_lanes, counter=(counter, 3)
        )
        assert not status.any()
        assert counter.bucket_sizes.item() == end
        slots = counter.slots_of(keys[:end], ids[:end])
        assert (slots >= 0).all()
        assert (counter.gather_score_blocks(0, slots).long() == 1).all()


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


@pytest.mark.parametrize("width", [48, 128, 1024])
@pytest.mark.parametrize("extra_miss", [0, 1])
def test_counter_reclaims_and_protects_hits_across_blocks(
    probe_mode, width, extra_miss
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
    status, _, _ = lookup_insert(
        table,
        keys,
        ids,
        probe_mode == "cooperative",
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
    counter.insert(
        resident, torch.zeros_like(resident), ScoreArg(name="count", value=prior)
    )

    # Force the large-batch dispatch. The 64 new keys need exactly the slots
    # released by the first 64 residents crossing the admission threshold.
    keys = torch.cat((resident[:64] + 1024, resident))
    query = torch.nn.functional.pad(keys, (32768, 0), value=-1)
    status, slots, rows = lookup_insert(
        table,
        query,
        torch.zeros_like(query),
        False,
        policy=ScorePolicy.ACCUMULATE,
        scores=torch.ones_like(query),
        counter=(counter, 3),
        counter_load_factor=1.0,
        allow_eviction=False,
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
    table.insert(
        resident, torch.zeros_like(resident), ScoreArg(name="count", value=resident + 1)
    )
    # Many equal minima, including a protected hit and higher-score neighbors.
    prior = torch.where(waiting % 2 == 0, 1, 2)
    counter.insert(
        waiting, torch.zeros_like(waiting), ScoreArg(name="count", value=prior)
    )

    fresh = torch.arange(64, device="cuda") + 128 + width
    keys = torch.cat((fresh, waiting[:1]))
    tids = torch.zeros_like(keys)
    retained = (torch.empty_like(keys), torch.empty_like(tids))
    status, _, _ = lookup_insert(
        table,
        keys,
        tids,
        False,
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
        table,
        keys,
        ids,
        four_lanes,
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


def test_key_table_rejects_incompatible_counter_before_mutation():
    table = make_table(torch.int64)
    counter = get_scored_table([128, 128], 128)
    keys = torch.arange(8, device="cuda")
    tids = torch.zeros_like(keys)
    with pytest.raises(RuntimeError, match="same number of tables"):
        storage_key_placement(
            table.key_table,
            keys,
            tids,
            None,
            ScorePolicy.CONST,
            (counter.key_table, 3),
            None,
            None,
        )
    assert not table.bucket_sizes.any() and not counter.bucket_sizes.any()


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
            table,
            keys,
            tids,
            False,
            policy=ScorePolicy.ACCUMULATE,
            scores=delta,
            counter=layout,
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
            table,
            batch,
            torch.zeros_like(batch),
            False,
            policy=ScorePolicy.ACCUMULATE,
            scores=delta,
            counter=layout,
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
