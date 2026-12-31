# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Storage probes, value rows, protected batch hits and eviction policies."""

import pytest
import torch
from dynamicemb.key_ownership import murmur3_fmix64
from dynamicemb.scored_hashtable import ScoreArg, ScoreSpec, get_scored_table
from dynamicemb_extensions import ScorePolicy, storage_key_placement
from hash_helpers import keys_in_last_segment, oracle_hash
from placement_helpers import (
    LRU_LFU_LFU_FIRST,
    assert_reused_rows,
    evict_high_freq_first_lfu_first,
    lookup_insert,
    make_lru_lfu_table,
    make_table,
    place_cache,
    sample_load_factor,
)


@pytest.mark.parametrize("width,four_lanes", [(64, False), (128, False), (128, True)])
def test_protected_bucket_scores_and_unplaced_miss(width, four_lanes):
    table = make_table(torch.int64, bucket_capacity=width)
    candidates = torch.arange(2048)
    buckets = oracle_hash(candidates.numpy()) % 128 // width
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
        table,
        colliding,
        ids,
        four_lanes,
        policy=ScorePolicy.ACCUMULATE,
        scores=delta,
        mask=mask,
    )
    status, slots, rows = result
    assert status.tolist() == [1] * width + [4, 0]
    assert slots[-2:].tolist() == [-(bucket + 1), -1]
    assert rows[-2:].tolist() == [-1, -1]
    assert (rows[:width] >= 0).all() and slots[:width].unique().numel() == width
    torch.testing.assert_close(
        table.keys_.view(torch.long).flatten()[slots[:width]], existing
    )
    expected = original + delta[:width]
    scores, found, _ = table.lookup(
        existing, ids[:width], ScoreArg(name="count", policy=ScorePolicy.CONST)
    )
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
    result = lookup_insert(
        table,
        keys,
        ids[: len(keys)],
        four_lanes,
        retained=retained,
    )
    status, slots, writes = result
    victim_keys, victim_tids = retained
    assert status.tolist() == [1] + [4] * 80
    assert slots.unique().numel() == 81 and (slots >= 0).all()
    assert (writes[1:] >= 0).all()
    torch.testing.assert_close(
        before.view(torch.long).flatten()[slots[1:]], victim_keys[:80]
    )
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
    keys = keys_in_last_segment(128, 12 + 256)
    residents, incoming = keys[:12], keys[12:]
    ids = torch.zeros_like(incoming)
    table.insert(residents, ids[:12], ScoreArg(name="count", value=ids[:12]))
    table.erase(residents[:4], ids[:4])

    retained = (torch.empty_like(ids), torch.empty_like(ids))
    status, slots, writes, counts = lookup_insert(
        table, incoming, ids, four_lanes, return_counts=True, retained=retained
    )
    placed = (status == 2) | (status == 3)
    assert placed.sum().item() == 120
    eviction_positions = (status == 4).nonzero().flatten()
    assert eviction_positions.numel() == incoming.numel() - 120
    # Eight unprotected residents can be replaced. Filter only the failed jobs.
    *_, refused, num_eviction_requests, num_failed_evictions = place_cache(
        get_scored_table([1024], 1024, enable_overflow=True),
        incoming,
        ids,
        status,
        writes,
        counts,
    )
    assert refused == 0
    assert num_eviction_requests == eviction_positions.numel()
    assert num_eviction_requests - num_failed_evictions == 8
    victim_keys, victim_tids = (buf[:num_eviction_requests] for buf in retained)
    valid = victim_tids >= 0
    evicted_keys = victim_keys[valid].view(incoming.dtype)
    evicted_tids = victim_tids[valid]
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
    rows_before = table.rows_.clone()
    erased_slots = table.erase(keys[:3], tids[:3], return_indices=True)
    incoming = torch.arange(200, 220, device="cuda").to(dtype)
    ids = tids[: len(incoming)]

    scores = torch.full_like(ids, 10)

    retained = (torch.empty_like(ids), torch.empty_like(ids))
    status, slots, writes = lookup_insert(
        table,
        incoming,
        ids,
        four_lanes,
        policy=policy,
        scores=scores,
        retained=retained,
    )
    victims, victim_tids = retained
    reclaimed = status == 3
    full = status == 4
    assert (reclaimed | full).all()
    torch.testing.assert_close(
        slots[reclaimed].sort().values, erased_slots.sort().values
    )
    num_eviction_requests = int(full.sum())
    assert num_eviction_requests == len(incoming) - 3
    assert table.num_rows(0) == 128
    assert_reused_rows(table, rows_before, slots, writes)
    assert (victim_tids[:num_eviction_requests] == 0).all()
    assert writes.unique().numel() == len(incoming)
    assert table.bucket_sizes.item() == 128
    assert set(victims[:num_eviction_requests].tolist()).issubset(set(range(3, 128)))
    result, found, _, lookup_slots = table.lookup(
        incoming,
        ids,
        ScoreArg(name="count", policy=ScorePolicy.CONST),
        return_slots=True,
    )
    assert found.all()
    torch.testing.assert_close(result.long(), scores)
    torch.testing.assert_close(lookup_slots, slots)


@pytest.mark.parametrize("four_lanes", [False, True])
def test_reservation_prefers_reclaimed_before_first_empty(four_lanes):
    table = make_table(torch.int64)
    keys = keys_in_last_segment(128, 21)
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
    status, slots, _ = lookup_insert(table, keys[-1:], ids[:1], four_lanes)
    assert slots.item() == previous.item() and status.item() == 3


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
        status, slots, rows, _ = storage_key_placement(
            native,
            keys,
            tids,
            None,
            ScorePolicy.CONST,
            None,
            None,
            None,
        )
        assert (slots >= 0).all() and (rows >= 0).all()
        assert ((status == 1) == expected_hit).all()


@pytest.mark.parametrize("prime_sample", [False, True])
def test_placement_and_lookup_share_cached_load_factor(prime_sample, monkeypatch):
    monkeypatch.delenv("DEMB_DETERMINISM_MODE", raising=False)
    table = make_table(torch.int64)
    storage = table.key_table
    keys = torch.arange(128, device="cuda")
    ids = torch.zeros_like(keys)
    stream = torch.cuda.current_stream()
    if prime_sample:
        assert storage.cached_load_factor() == 0
        stream.synchronize()
        assert storage.cached_load_factor() == 0
        assert not storage.has_pending_sample

    status, slots, _ = lookup_insert(table, keys, ids, None)
    assert (status == 2).all() and slots.unique().numel() == 128
    assert table.bucket_sizes.item() == 128
    assert storage is table.key_table
    # Consume any pre-insert sample and enqueue the post-insert sample.
    assert storage.cached_load_factor() == 0
    stream.synchronize()
    assert storage.cached_load_factor() == 1.0
    assert table._prefer_four_lane_lookup()

    # The paired path can prove no growth even when every cache lookup misses.
    cache = get_scored_table([1024], 1024, enable_overflow=True)
    status, _, rows, counts = lookup_insert(table, keys, ids, None, return_counts=True)
    assert (status == 1).all()
    slots, *_, refused, _, _ = place_cache(cache, keys, ids, status, rows, counts)
    assert refused == 0
    assert storage.cached_load_factor() == 1.0
    assert not storage.has_pending_sample
    cache.decrement_counter(slots, ids)

    # A delayed wait must not cancel a newer mutation's refresh.
    status, _, rows, counts = lookup_insert(table, keys, ids, None, return_counts=True)
    table.erase(keys[:1], ids[:1])
    slots, *_, refused, _, _ = place_cache(cache, keys, ids, status, rows, counts)
    assert refused == 0
    cache.decrement_counter(slots, ids)
    storage.cached_load_factor()
    stream.synchronize()
    assert storage.cached_load_factor() == 127 / 128

    # A newly readmitted cache hit grows storage with no cache miss or init.
    status, _, rows, counts = lookup_insert(
        table, keys[:1], ids[:1], None, return_counts=True
    )
    assert status.item() == 3
    slots, miss, _, init, *_ = place_cache(
        cache, keys[:1], ids[:1], status, rows, counts
    )
    assert not miss[0].numel() and not init[0].numel()
    cache.decrement_counter(slots, ids[:1])
    storage.cached_load_factor()
    stream.synchronize()
    assert storage.cached_load_factor() == 1.0


@pytest.mark.parametrize("vacancies", [0, 5, 16])
@pytest.mark.parametrize("four_lanes", [False, True])
def test_eviction_count_and_launch_for_full_mixed_and_reserved_batches(
    vacancies, four_lanes
):
    table = make_table(torch.int64)
    residents = torch.arange(128 - vacancies, device="cuda")
    table.insert(
        residents, torch.zeros_like(residents), ScoreArg(name="count", value=residents)
    )
    keys = torch.arange(200, 216, device="cuda")
    tids = torch.zeros_like(keys)
    retained = (torch.empty_like(tids), torch.empty_like(tids))
    previous_counts = table.row_counters_.clone()
    status, slots, writes, counts = lookup_insert(
        table,
        keys,
        tids,
        four_lanes,
        retained=retained,
        return_counts=True,
    )
    (
        _,
        _,
        _,
        init,
        _,
        _,
        refused,
        num_eviction_requests,
        num_failed_evictions,
    ) = place_cache(
        get_scored_table([1024], 1024, enable_overflow=True),
        keys,
        tids,
        status,
        writes,
        counts,
    )
    torch.testing.assert_close(table.row_counters_, previous_counts + vacancies)
    assert (
        refused == 0
        and num_failed_evictions == 0
        and num_eviction_requests == len(keys) - vacancies
    )
    torch.testing.assert_close(init[1], keys)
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
        residents,
        torch.zeros_like(residents),
        ScoreArg(name="count", policy=ScorePolicy.CONST),
    )
    assert int((~kept).sum()) == num_eviction_requests
    torch.testing.assert_close(kept_scores.long()[kept], residents[kept])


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


def _make_interleaved_storage_batch(num_keys):
    table = get_scored_table(
        capacity=[128] * 3,
        bucket_capacity=128,
        use_rows=True,
        key_type=torch.int64,
        score_specs=[ScoreSpec(name="count", policy=ScorePolicy.ACCUMULATE)],
    )
    i = torch.arange(num_keys, device="cuda")
    keys, ids = i // 3, i % 3
    hit = i % 5 == 0
    mixed_mask = i % 7 != 0
    return table, keys, ids, hit, mixed_mask


@pytest.fixture(params=["scalar", "cooperative", "ordered"])
def row_probe_mode(request, monkeypatch):
    if request.param == "ordered":
        monkeypatch.setenv("DEMB_DETERMINISM_MODE", "1")
    else:
        monkeypatch.delenv("DEMB_DETERMINISM_MODE", raising=False)
    return request.param


# A 128-thread block handles 32 keys with four lanes per key, otherwise 128.
@pytest.mark.parametrize("num_keys", [31, 32, 33, 127, 128, 129])
@pytest.mark.parametrize("admission", ["all", "none", "mixed"])
def test_storage_placement_with_admission_mask(row_probe_mode, num_keys, admission):
    four_lanes = row_probe_mode == "cooperative"
    table, keys, ids, hit, mask = _make_interleaved_storage_batch(num_keys)
    if admission != "mixed":
        mask.fill_(admission == "all")
    accepted = ~hit & mask
    rejected = ~hit & ~mask
    placed = hit | accepted

    initial_rows, initial_slots = table.insert(
        keys[hit], ids[hit], ScoreArg(name="count", value=keys[hit]), return_slots=True
    )
    before = table.row_counters_.clone()
    status, slots, rows = lookup_insert(table, keys, ids, four_lanes, mask=mask)

    # All tables have spare capacity and no reclaimed slots.
    expected_status = torch.zeros_like(status)  # Skipped
    expected_status[hit] = 1  # Hit, regardless of the mask
    expected_status[accepted] = 2  # Empty
    torch.testing.assert_close(status, expected_status)
    # Placement returns flat slots. Table insert and lookup return table-local slots.
    slot_bases = table.table_bucket_offsets_[ids] * table.bucket_capacity_
    torch.testing.assert_close(slots[hit], slot_bases[hit] + initial_slots)
    torch.testing.assert_close(rows[hit], initial_rows)
    assert (slots[accepted] >= 0).all() and (rows[accepted] >= 0).all()
    assert (slots[rejected] == -1).all() and (rows[rejected] == -1).all()

    _, found, lookup_rows, lookup_slots = table.lookup(
        keys, ids, ScoreArg(name="count", policy=ScorePolicy.CONST), return_slots=True
    )
    torch.testing.assert_close(found, placed)
    torch.testing.assert_close(slots[placed], slot_bases[placed] + lookup_slots[placed])
    torch.testing.assert_close(lookup_rows[placed], rows[placed])
    torch.testing.assert_close(rows[placed], table.rows_[slots[placed]])
    num_new_rows = torch.bincount(ids[accepted], minlength=table.num_tables_)
    torch.testing.assert_close(table.row_counters_, before + num_new_rows)
    for tid in range(table.num_tables_):
        local_rows = rows[placed & (ids == tid)]
        torch.testing.assert_close(
            local_rows.sort().values, torch.arange(local_rows.numel(), device="cuda")
        )


def test_storage_placement_reuses_rows_on_replay(row_probe_mode):
    four_lanes = row_probe_mode == "cooperative"
    table, keys, ids, hit, mask = _make_interleaved_storage_batch(211)
    lookup_insert(table, keys[hit], ids[hit], four_lanes)
    _, slots, rows = lookup_insert(table, keys, ids, four_lanes, mask=mask)

    # No fresh rows on replay, including a reclaimed slot in the last table.
    before = table.row_counters_.clone()
    table.erase(keys[2:3], ids[2:3])
    _, new_slots, new_rows = lookup_insert(table, keys, ids, four_lanes, mask=mask)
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


def _ordered_rank(scores, cur_timestamp):
    # Use both logical columns. Passing a dummy timestamp reverses the ranking.
    freq = float(scores[0])
    return -freq if cur_timestamp > scores[1] else freq


def _custom_eviction_policy():
    from dynamicemb.score.jit import make_eviction_policy

    return make_eviction_policy(LRU_LFU_LFU_FIRST, _ordered_rank)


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
    policy = ScorePolicy.LRU_LFU
    table = make_lru_lfu_table(
        evict_high_freq_first_lfu_first if custom else None,
        LRU_LFU_LFU_FIRST,
        bucket_capacity=width,
        use_rows=indirect,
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
            table,
            keys,
            torch.zeros_like(keys),
            None,
            policy=ScorePolicy.LRU_LFU,
            scores=torch.ones_like(keys),
        )
        # Only ordinary placement queries the load factor.
        assert table.key_table.has_pending_sample == (value is None)
        if value is None:
            # Drain both the pre-probe sample and the refresh requested by
            # standalone storage placement before switching dispatch modes.
            stream = torch.cuda.current_stream()
            stream.synchronize()
            table.cached_load_factor()
            stream.synchronize()
            assert table.cached_load_factor() == keys.numel() / 128
            assert not table.key_table.has_pending_sample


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
            new,
            queries,
            tids,
            None,
            policy=policy,
            scores=torch.full_like(tids, 2),
            retained=retained,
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
                patch.setattr(
                    table, "eviction_policy_", tables[1 - device].eviction_policy_
                )
                with pytest.raises(RuntimeError, match="another CUDA context"):
                    place(keys, freq)
            torch.testing.assert_close(table.table_storage_, before)
            _, actual, _ = place(keys[:1] + 128, freq[:1])
            torch.testing.assert_close(actual, slots[-1:])
            assert torch.cuda.current_device() == 1 - device
