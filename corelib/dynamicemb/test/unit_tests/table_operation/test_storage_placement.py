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
    "width,n,load_factor,expected",
    [
        (64, 1, 0.0, []),
        (128, 32768, 0.90, ["storage"]),
        (128, 32769, 0.90, ["storage", "counter"]),
        (128, 32769, 0.9999, ["storage"]),
        (128, 32768, 0.89, ["storage", "counter"]),
    ],
)
def test_placement_queries_only_needed_load_factors(
    width, n, load_factor, expected, monkeypatch
):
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


# A 128-thread block handles 32 keys with four lanes per key, otherwise 128.
@pytest.mark.parametrize("four_lanes", [False, True])
@pytest.mark.parametrize("num_keys", [31, 32, 33, 127, 128, 129])
@pytest.mark.parametrize("admission", ["all", "none", "mixed"])
def test_storage_placement_with_admission_mask(
    four_lanes, num_keys, admission, monkeypatch
):
    monkeypatch.delenv("DEMB_DETERMINISM_MODE", raising=False)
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


@pytest.mark.parametrize("four_lanes", [False, True])
def test_storage_placement_reuses_rows_on_replay(four_lanes, monkeypatch):
    monkeypatch.delenv("DEMB_DETERMINISM_MODE", raising=False)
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
    monkeypatch.delenv("DEMB_DETERMINISM_MODE", raising=False)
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


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="requires two CUDA contexts")
def test_eviction_policy_is_bound_to_table_device(monkeypatch):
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
