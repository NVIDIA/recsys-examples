# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch
from dynamicemb.scored_hashtable import ScoreArg, ScoreSpec, get_scored_table
from dynamicemb_extensions import ScorePolicy, table_lookup


@pytest.mark.parametrize("dtype", [torch.int64, torch.uint64])
@pytest.mark.parametrize("fill,second", [(121, 122), (122, 122), (128, 13), (128, 128)])
def test_storage_lookup_matches_scalar_across_load_threshold(
    dtype, fill, second, monkeypatch
):
    from dynamicemb import scored_hashtable as ht

    launches = []

    def record_lookup(*args, **kwargs):
        launches.append(kwargs["four_lane_lookup"])
        return table_lookup(*args, **kwargs)

    monkeypatch.setattr(ht, "table_lookup", record_lookup)
    device = torch.device("cuda")
    table = get_scored_table(
        capacity=[128, 128, 0],
        bucket_capacity=128,
        key_type=dtype,
        use_rows=True,
        global_capacities=[512, None, None],
        score_specs=[ScoreSpec(name="score", policy=ScorePolicy.ACCUMULATE)],
    )
    resident = torch.cat([torch.arange(fill), torch.arange(second)]).to(device)
    tids = torch.cat([torch.zeros(fill), torch.ones(second)]).to(device, torch.int64)
    initial = torch.ones_like(resident, dtype=torch.uint64)
    table.insert(resident.to(dtype), tids, ScoreArg(name="score", value=initial))
    assert table.bucket_sizes.tolist() == [fill, second]

    # Interleave dense, sparse and zero-capacity tables, misses and a reserved
    # key. Include a partial last group as well as a partial last block.
    q = torch.arange(130, device=device).repeat_interleave(3)
    qt = torch.arange(3, device=device).repeat(130)
    q = torch.cat([q, q.new_tensor([-1])]).to(dtype)
    qt = torch.cat([qt, qt.new_tensor([0])])
    before, hits, slots = table_lookup(
        table.table_storage_,
        table.table_bucket_offsets_,
        128,
        q,
        qt,
        None,
        ScorePolicy.CONST,
        table_global_capacities=table.table_global_capacities_,
    )
    expected_rows = table._rows_of(slots, qt, False)
    table.lookup(q, qt, ScoreArg(name="score", policy=ScorePolicy.CONST))
    torch.cuda.synchronize()
    values = torch.full_like(qt, 3, dtype=torch.uint64)
    scores, found, rows, actual_slots = table.lookup(
        q, qt, ScoreArg(name="score", value=values), return_slots=True
    )
    assert launches == [False, fill + second >= 244]
    torch.testing.assert_close(found, hits)
    torch.testing.assert_close(actual_slots, slots)
    torch.testing.assert_close(rows, expected_rows)
    torch.testing.assert_close(scores[hits], before[hits] + 3)
    stored, _, _ = table.lookup(q, qt, ScoreArg(name="score", policy=ScorePolicy.CONST))
    torch.testing.assert_close(stored[hits], scores[hits])


def test_storage_lookup_refreshes_load_factor_after_mutations():
    table = get_scored_table(
        capacity=[128],
        bucket_capacity=128,
        use_rows=True,
        key_type=torch.int64,
        score_specs=[ScoreSpec(name="score", policy=ScorePolicy.ACCUMULATE)],
    )
    keys = torch.arange(128, device="cuda")
    tids = torch.zeros_like(keys)
    score = ScoreArg(name="score", value=torch.ones_like(keys, dtype=torch.uint64))
    table.insert(keys, tids, score)
    # The first call starts a count and uses the initial scalar choice.
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        assert not table._prefer_four_lane_lookup()
    torch.cuda.current_stream().wait_stream(stream)
    table.erase(keys[:8], tids[:8])
    torch.cuda.synchronize()
    # Consume the full-table count and issue another for the erase.
    assert table._prefer_four_lane_lookup()
    torch.cuda.synchronize()
    assert not table._prefer_four_lane_lookup()
    assert table.cached_load_factor() == 120 / 128
    _, found, _ = table.lookup(
        keys, tids, ScoreArg(name="score", policy=ScorePolicy.CONST)
    )
    assert torch.equal(found, keys >= 8)


def test_load_factor_tracker_defers_refresh_during_capture():
    table = get_scored_table(capacity=[256], bucket_capacity=128)
    sizes = table.bucket_sizes
    sizes.copy_(torch.tensor([32, 96], device="cuda", dtype=torch.int32))
    assert table.cached_load_factor() == 0.0
    torch.cuda.synchronize()
    assert table.cached_load_factor() == 0.5

    sizes.fill_(128)
    table.invalidate_occupancy()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        assert table.cached_load_factor() == 0.5
        result = sizes.clone()
    graph.replay()
    torch.cuda.synchronize()
    torch.testing.assert_close(result, sizes)
    # No copy was scheduled during capture. The first eager call starts it.
    assert table.cached_load_factor() == 0.5
    torch.cuda.synchronize()
    assert table.cached_load_factor() == 1.0


def test_load_factor_refresh_survives_mutation_before_consumption():
    table = get_scored_table(capacity=[128], bucket_capacity=128)
    native = table.key_table
    table.bucket_sizes.fill_(64)
    assert native.cached_load_factor() == 0.0
    assert native.has_pending_sample
    table.reset()
    torch.cuda.synchronize()
    assert native.cached_load_factor() == 0.5
    assert native.has_pending_sample
    torch.cuda.synchronize()
    assert native.cached_load_factor() == 0.0
    assert not native.has_pending_sample


def test_cache_nearly_full_defers_sample_during_capture():
    table = get_scored_table(capacity=[128], bucket_capacity=128, enable_overflow=True)
    table.bucket_sizes.fill_(128)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        assert not table.nearly_full()
        captured = table.bucket_sizes.clone()
    graph.replay()
    torch.testing.assert_close(captured, table.bucket_sizes)
    assert table.key_table.estimated_size is None
    assert not table.key_table.has_pending_sample
    assert not table.nearly_full() and table.key_table.has_pending_sample
    torch.cuda.synchronize()
    assert table.nearly_full() and not table.key_table.has_pending_sample


def test_load_factor_tracker_zero_capacity_and_reset():
    from dynamicemb_extensions import KeyTable

    empty = KeyTable(
        storage=torch.empty(0, device="cuda", dtype=torch.uint8),
        bucket_offsets=torch.zeros(2, device="cuda", dtype=torch.int64),
        bucket_sizes=torch.empty(0, device="cuda", dtype=torch.int32),
        bucket_capacity=128,
        num_scores=1,
    )
    assert empty.cached_load_factor() == 0.0 and not empty.has_pending_sample
    table = get_scored_table(
        capacity=[128],
        bucket_capacity=128,
        use_rows=True,
        key_type=torch.int64,
        score_specs=[ScoreSpec(name="score", policy=ScorePolicy.ACCUMULATE)],
    )
    keys = torch.arange(64, device="cuda")
    table.insert(keys, torch.zeros_like(keys), ScoreArg(name="score", value=keys + 1))
    assert table.cached_load_factor() == 0.0
    torch.cuda.synchronize()
    assert table.cached_load_factor() == 0.5
    table.reset()
    assert table.cached_load_factor() == 0.5
    torch.cuda.synchronize()
    assert table.cached_load_factor() == 0.0


PIPELINE_IMPLS = [
    f"pipeline{lanes}{suffix}"
    for lanes in (4, 8, 16)
    for suffix in ("", "_readonly_keys")
]


@pytest.mark.parametrize(
    "impl", [None, "direct", "shared32_skip_zero", *PIPELINE_IMPLS]
)
def test_storage_probe_collisions_wrap_and_segment_priority(impl, monkeypatch):
    import numpy as np
    from dynamicemb.key_ownership import murmur3_fmix64, murmur3_hash_64bits

    if impl is None:
        monkeypatch.delenv("DYNAMICEMB_STORAGE_LOOKUP_IMPL", raising=False)
    else:
        monkeypatch.setenv("DYNAMICEMB_STORAGE_LOOKUP_IMPL", impl)
    # Use the empty digest as the query digest so every slot is a candidate
    # for both tests. Start at 112 so the probe wraps between the first two lanes.
    digest = (murmur3_hash_64bits(-1) >> 32) & 255
    hashes = murmur3_fmix64(np.arange(131072))
    collisions = np.flatnonzero(((hashes >> 32) & 255) == digest)
    key = int(collisions[(hashes[collisions] & 112) == 112][0])
    decoys = collisions[collisions != key][:128]
    cases = [(i, None) for i in range(128)]
    cases.extend(
        [
            (None, None),
            (None, 127),
            (3, 0),
            (4, 3),
            (15, 12),
            (16, 15),
            (30, 21),
            (31, 16),
            (32, 31),
            (127, 123),
            (127, 124),
        ]
    )
    table = get_scored_table(capacity=[128] * len(cases), bucket_capacity=128)
    contents = np.tile(decoys, (len(cases), 1))
    expected = []
    for row, (hit, empty) in enumerate(cases):
        if hit is not None:
            contents[row, (112 + hit) % 128] = key
        if empty is not None:
            contents[row, (112 + empty) % 128] = -1
        found = hit is not None and (empty is None or hit // 16 <= empty // 16)
        expected.append((112 + hit) % 128 if found else -1)
    table.keys_.copy_(torch.as_tensor(contents))
    table.digests_.fill_(digest)
    q = torch.full((len(cases),), key, device="cuda", dtype=torch.int64)
    tids = torch.arange(len(cases), device="cuda")
    ordered_slots = torch.tensor(expected, device="cuda")
    for four_lane in (False, True) if impl is None else (True,):
        _, found, slots = table_lookup(
            table.table_storage_,
            table.table_bucket_offsets_,
            128,
            q,
            tids,
            None,
            ScorePolicy.CONST,
            four_lane_lookup=four_lane,
            exclusive_unique=bool(impl and impl.endswith("_readonly_keys")),
        )
        torch.testing.assert_close(slots, ordered_slots.to(slots.dtype))
        torch.testing.assert_close(found, ordered_slots >= 0)


@pytest.mark.parametrize(
    "impl", ["pipeline4", "pipeline8", "pipeline16", "shared32_skip_zero_unlocked"]
)
def test_pipeline_releases_locks_and_counts_successful_updates(impl, monkeypatch):
    monkeypatch.setenv("DYNAMICEMB_STORAGE_LOOKUP_IMPL", impl)
    table = get_scored_table(
        capacity=[128],
        bucket_capacity=128,
        use_rows=True,
        score_specs=[ScoreSpec(name="count", policy=ScorePolicy.ACCUMULATE)],
    )
    keys = torch.arange(13, device="cuda")
    tids = torch.zeros_like(keys)
    table.insert(
        keys, tids, ScoreArg(name="count", value=torch.ones_like(keys).to(torch.uint64))
    )
    queries = torch.arange(4099, device="cuda") % len(keys)
    ids = torch.zeros_like(queries)
    increments = torch.ones_like(ids).to(torch.uint64)
    scores, found, _ = table_lookup(
        table.table_storage_,
        table.table_bucket_offsets_,
        128,
        queries,
        ids,
        increments,
        ScorePolicy.ACCUMULATE,
        four_lane_lookup=True,
    )
    # Contending queries can miss. Each successful CAS adds once and the
    # final read finds every original key after the pipeline has drained.
    expected = torch.bincount(queries[found], minlength=len(keys)) + 1
    stored, present, _ = table_lookup(
        table.table_storage_,
        table.table_bucket_offsets_,
        128,
        keys,
        tids,
        None,
        ScorePolicy.CONST,
    )
    assert present.all()
    torch.testing.assert_close(stored, expected)
    for key in range(len(keys)):
        updated = scores[found & (queries == key)].sort().values
        torch.testing.assert_close(
            updated, torch.arange(2, 2 + len(updated), device="cuda")
        )


@pytest.mark.parametrize(
    "impl,exclusive",
    [(impl, impl.endswith("_readonly_keys")) for impl in PIPELINE_IMPLS]
    + [pytest.param("pipeline4_readonly_keys", False, id="nonexclusive-fallback")],
)
def test_pipeline_candidate_buffer_boundaries(impl, monkeypatch, exclusive):
    from dynamicemb.key_ownership import murmur3_hash_64bits

    monkeypatch.setenv("DYNAMICEMB_STORAGE_LOOKUP_IMPL", impl)
    key = 91
    digest = (murmur3_hash_64bits(key) >> 32) & 255
    counts = [0, 1, 7, 8, 9, 15, 16, 17, 32, 128] * 7
    table = get_scored_table(capacity=[128] * len(counts), bucket_capacity=128)
    # Interleave hits, LockedKey and other colliding candidates. Fill different
    # lanes first and put the target last, including past the 16-entry limit.
    lanes = int(impl.removeprefix("pipeline").split("_", 1)[0])
    slots = [(i % lanes) * (128 // lanes) + i // lanes for i in range(128)]
    table.digests_.fill_(digest ^ 1)
    table.keys_.fill_(-3)  # LockedKey
    expected = []
    for row, n in enumerate(counts):
        table.digests_[row, slots[:n]] = digest
        hit = slots[n - 1] if n and row % 3 else -1
        if hit >= 0:
            table.keys_[row, hit] = key
        expected.append(hit)
    q = torch.full((len(counts),), key, device="cuda")
    ids = torch.arange(len(q), device="cuda")
    for policy in (ScorePolicy.CONST, ScorePolicy.ACCUMULATE):
        values = (
            torch.ones_like(ids, dtype=torch.uint64)
            if policy == ScorePolicy.ACCUMULATE
            else None
        )
        _, found, actual = table_lookup(
            table.table_storage_,
            table.table_bucket_offsets_,
            128,
            q,
            ids,
            values,
            policy,
            four_lane_lookup=True,
            exclusive_unique=exclusive,
        )
        oracle = torch.tensor(expected, device="cuda", dtype=actual.dtype)
        torch.testing.assert_close(actual, oracle)
        torch.testing.assert_close(found, oracle >= 0)


@pytest.mark.parametrize(
    "impl",
    [
        "shared32",
        "shared32_skip_zero",
        "shared32_unlocked",
        "shared32_skip_zero_unlocked",
    ],
)
def test_storage_lookup_after_zero_windows(impl, monkeypatch):
    from dynamicemb.key_ownership import murmur3_hash_64bits

    monkeypatch.setenv("DYNAMICEMB_STORAGE_LOOKUP_IMPL", impl)
    key = 91
    h = murmur3_hash_64bits(key)
    digest = (h >> 32) & 255
    empty = (murmur3_hash_64bits(-1) >> 32) & 255
    filler = next(d for d in range(256) if d not in (digest, empty))
    start = h & 112
    # Each tile in a warp can terminate on a different round, or miss every round.
    offsets = [0, 33, 68, 127, None] * 13
    table = get_scored_table(
        capacity=[128] * len(offsets),
        bucket_capacity=128,
        score_specs=[ScoreSpec(name="count", policy=ScorePolicy.ACCUMULATE)],
    )
    queries = torch.full((len(offsets),), key, device="cuda", dtype=torch.int64)
    ids = torch.arange(len(queries), device="cuda")
    table.digests_.fill_(filler)
    slots = [-1 if pos is None else (start + pos) % 128 for pos in offsets]
    for row, slot in enumerate(slots):
        if slot >= 0:
            table.digests_[row, slot] = digest
            table.keys_[row, slot] = key

    def lookup(policy, value=None):
        return table_lookup(
            table.table_storage_,
            table.table_bucket_offsets_,
            128,
            queries,
            ids,
            value,
            policy,
            four_lane_lookup=True,
            exclusive_unique=True,
        )

    before, _, _ = lookup(ScorePolicy.CONST)
    scores, found, actual = lookup(
        ScorePolicy.ACCUMULATE, torch.ones_like(ids, dtype=torch.uint64)
    )
    oracle = torch.tensor(slots, dtype=actual.dtype, device="cuda")
    torch.testing.assert_close(actual, oracle)
    torch.testing.assert_close(found, oracle >= 0)
    torch.testing.assert_close(scores[found], before[found] + 1)
    after, _, _ = lookup(ScorePolicy.CONST)
    torch.testing.assert_close(after[found], scores[found])


def test_storage_insert_uses_first_empty_in_first_decisive_segment():
    import numpy as np
    from dynamicemb.key_ownership import murmur3_fmix64

    pool = np.arange(65536, dtype=np.int64)
    hashes = murmur3_fmix64(pool)
    query = int(pool[(hashes & 127) == 30][0])
    filler = pool[pool != query][:128]
    contents = np.tile(filler, (5, 1))
    # Start at 16. Row 0 must assign the hit past an earlier empty word.
    # Rows 1/2 choose the first empty, including after wrapping past 127.
    contents[0, [21, 29, 30]] = [-1, -1, query]
    contents[1, [21, 29]] = -1
    contents[2, [2, 5]] = -1
    # A reclaimed slot preserves the probe chain. A true empty stops it.
    contents[3, [21, 35]] = [-2, query]
    contents[4, [29, 32]] = [-1, query]
    tids = torch.arange(len(contents), device="cuda")
    keys = torch.full_like(tids, query)
    table = get_scored_table(capacity=[128] * len(contents), bucket_capacity=128)
    table.keys_.copy_(torch.from_numpy(contents))
    table.digests_.copy_(
        torch.from_numpy((murmur3_fmix64(contents) >> 32).astype(np.uint8))
    )
    table.bucket_sizes.copy_(torch.from_numpy((contents >= 0).sum(axis=1)))

    def lookup(four_lane):
        return table_lookup(
            table.table_storage_,
            table.table_bucket_offsets_,
            128,
            keys,
            tids,
            None,
            ScorePolicy.CONST,
            four_lane_lookup=four_lane,
        )[2].tolist()

    for four_lane in (False, True):
        assert lookup(four_lane) == [30, -1, -1, 35, -1]
    # The final row deliberately has an unreachable key; it only tests lookup.
    n = len(contents) - 1
    _, slots = table.insert(
        keys[:n], tids[:n], ScoreArg(name="timestamp"), return_slots=True
    )
    assert slots.tolist() == [30, 21, 2, 35]
    assert table.bucket_sizes.tolist()[:n] == [126, 127, 127, 127]
    for four_lane in (False, True):
        assert lookup(four_lane)[:n] == slots.tolist()
    table.erase(keys[:n], tids[:n])
    assert lookup(True) == [-1] * len(contents)
