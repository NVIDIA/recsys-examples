# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0
"""Native deterministic cache placement. Inputs are unique within each table."""

import pytest
import torch

from dynamicemb.key_ownership import murmur3_fmix64
from dynamicemb.scored_hashtable import ScoreArg, get_scored_table, table_partition
from dynamicemb.state.key_index_ops import _table_layout
from dynamicemb_extensions import ScorePolicy, cache_lookup_insert_evict


@pytest.fixture(autouse=True)
def ordered(monkeypatch):
    # Presence of the variable enables deterministic execution.
    monkeypatch.setenv("DEMB_DETERMINISM_MODE", "0")


def place(table, keys, tids=None, status=None, prefer_sorted=False):
    if tids is None:
        tids = torch.zeros_like(keys)
    if status is None:
        status = torch.ones_like(keys, dtype=torch.uint8)
    layout = (
        _table_layout(table),
        table.overflow_table_storage_,
        table.overflow_bucket_capacity_,
        table.overflow_output_offsets_,
        table._ref_counter,
    )
    return cache_lookup_insert_evict(
        layout, table.bucket_sizes, table.overflow_bucket_sizes,
        keys, tids, status, prefer_sorted,
    )


def colliding_keys(width, bucket, count):
    candidates = torch.arange(1 << 16)
    hashes = murmur3_fmix64(candidates.numpy()) & ((1 << 63) - 1)
    match = (hashes % (2 * width) // width == bucket) & (hashes % (3 * width) == 0)
    selected = candidates[torch.from_numpy(match)][:count]
    assert selected.numel() == count
    return selected.cuda()


@pytest.mark.parametrize("width", [48, 128, 1024])
@pytest.mark.parametrize("misses", [3, 17])
def test_victim_order_and_hit_protection(width, misses):
    table = get_scored_table([width], width, enable_overflow=True)
    keys = torch.arange(width, device="cuda")
    _, initial, _, refused = place(table, keys)
    assert refused.item() == 0
    table.decrement_counter(initial, torch.zeros_like(keys))
    resident = table.keys_.view(torch.long).flatten().clone()
    # All insertion timestamps tie. Slot 0 belongs to an earlier batch,
    # slot 1 will be hit by the final query despite its skipped status.
    assert table.scores_list[0].long().unique().numel() == 1
    table._ref_counter[0] = 1
    table.scores_list[0].view(torch.long).flatten()[-1] = 1
    queries = torch.cat((keys[:misses] + width, resident[1:2]))
    status = torch.ones_like(queries, dtype=torch.uint8)
    status[-1] = 0
    hits, slots, old, refused = place(table, queries, status=status, prefer_sorted=True)
    assert refused.item() == 0
    assert hits.tolist() == [False] * misses + [True]
    assert slots.tolist() == [width - 1, *range(2, misses + 1), 1]
    torch.testing.assert_close(old[:-1], resident[slots[:-1]])
    assert table.gather_score_blocks(0, slots).long().unique().numel() == 1
    assert table._ref_counter[0].item() == 1
    assert table._ref_counter.sum().item() == queries.numel() + 1


@pytest.mark.parametrize(
    "misses, candidates",
    [(8, 7), (8, 8), (23, 128), (23, 129), (256, 32), (257, 32), (1025, 32)],
)
def test_wide_bucket_victim_prefix(misses, candidates):
    width = 1024
    table = get_scored_table([width], width, enable_overflow=True)
    keys = torch.arange(width, device="cuda")
    _, initial, _, refused = place(table, keys)
    assert refused.item() == 0
    table.decrement_counter(initial, torch.zeros_like(keys))
    resident = table.keys_.view(torch.long).flatten().clone()

    # The oldest score window holds exactly 'candidates' slots, with ties.
    # Also exercise the 64-bit fallback and a protected maximum score.
    scores = [1_000_000] * width
    for slot in range(candidates):
        scores[slot] = slot % 3
    if misses > 256:
        scores[-3] = (1 << 63) + 1
    scores[-2] = (1 << 64) - 1
    table.scores_list[0].view(torch.uint64).flatten().copy_(
        torch.tensor(scores, dtype=torch.uint64, device="cuda")
    )
    table._ref_counter[width - 1] = 1
    expected = sorted(range(width - 2), key=lambda slot: (scores[slot], slot))[:misses]
    queries = torch.arange(misses, device="cuda") + width
    hits, slots, old, refused = place(table, queries)
    assert not hits.any() and refused.item() == 0
    n = len(expected)
    assert slots[:n].tolist() == expected
    torch.testing.assert_close(old[:n], resident[slots[:n]])
    assert (slots[n:] >= width).all()


def test_wide_bucket_keeps_new_reservations():
    width = 1024
    table = get_scored_table([width], width, enable_overflow=True)
    keys = torch.arange(width + 32, device="cuda")
    occupied = width - 4
    _, initial, _, refused = place(table, keys[:occupied])
    assert refused.item() == 0
    table.decrement_counter(initial, torch.zeros_like(initial))
    # Four vacancies have the lowest score, but the same batch fills them
    # before ranking the remaining requests.
    resident = table.keys_.view(torch.long).flatten().clone()
    vacant = resident == -1
    table.scores_list[0].view(torch.long).flatten().copy_((~vacant).long())
    hits, slots, old, refused = place(table, keys[occupied:])
    assert not hits.any() and refused.item() == 0
    assert (old[:4] == -1).all()
    torch.testing.assert_close(slots[4:], torch.where(~vacant)[0][:32])
    torch.testing.assert_close(old, resident[slots])


def test_overflow_uses_original_order_across_buckets_and_tables():
    width = 16
    table = get_scored_table([2 * width] * 2, width, enable_overflow=True)
    # Both buckets probe the same overflow slot. Bucket 1 precedes bucket 0
    # in the input. A traversal in sorted bucket order would reverse them.
    left, right = (colliding_keys(width, b, width + 3) for b in (0, 1))
    keys = torch.stack((right, left), 1).flatten().repeat_interleave(2)
    tids = torch.arange(keys.numel(), device="cuda") % 2
    _, slots, _, refused = place(table, keys, tids)
    assert refused.item() == 0
    assert slots[-12:].tolist() == [s for s in range(32, 38) for _ in range(2)]
    assert table.overflow_bucket_sizes.tolist() == [6, 6]
    # A rejected storage request can still hit and pin its cache entry.
    query = keys[-12:].flip(0)
    ids = tids[-12:].flip(0)
    hits, found, _, refused = place(table, query, ids, torch.zeros_like(query).byte())
    assert hits.all() and refused.item() == 0
    torch.testing.assert_close(found, slots[-12:].flip(0))
    _, _, scores = table_partition(
        table.overflow_table_storage_, table.fileds_type_,
        table.overflow_bucket_capacity_, table.overflow_num_buckets_,
    )
    assert scores.view(torch.long).reshape(2, -1)[:, :6].unique().numel() == 1
    assert (table._ovf_counter.reshape(2, -1)[:, :6] == 2).all()


def test_reclaimed_slot_and_wraparound():
    table = get_scored_table([128], 128, enable_overflow=True)
    candidates = torch.arange(4096)
    hashes = murmur3_fmix64(candidates.numpy())
    keys = candidates[torch.from_numpy((hashes & 112) == 112)][:21].cuda()
    _, slots, _, _ = place(table, keys[:20])
    assert slots.tolist() == [*range(112, 128), *range(4)]
    table.decrement_counter(slots, torch.zeros_like(slots))
    table.erase(keys[:1], torch.zeros_like(keys[:1]))
    hits, assigned, old, refused = place(table, keys[19:])
    assert refused.item() == 0
    assert hits.tolist() == [True, False]
    assert assigned.tolist() == [3, 112] and old[1].item() == -2
    _, found, actual = table.lookup_with_overflow(
        keys[1:], torch.zeros_like(keys[1:]),
        ScoreArg(name="timestamp", policy=ScorePolicy.CONST),
    )
    assert found.all() and actual[-1].item() == 112


def test_refusal_restores_pins_and_reservations_across_tables():
    table = get_scored_table([16, 16], 16, enable_overflow=True)
    # Fill table 0 and all but one of its overflow slots. Keep them pinned.
    keys = torch.arange(63, device="cuda")
    assert place(table, keys)[-1].item() == 0
    buffers = (table.table_storage_, table.overflow_table_storage_,
               table._ref_counter, table.bucket_sizes, table.overflow_bucket_sizes)
    before = [t.clone() for t in buffers]
    query = keys.new_tensor([63, 100, 64, 0, 62, 65])
    tids = keys.new_tensor([0, 1, 0, 0, 0, 0])
    hits, slots, _, refused = place(table, query, tids)
    assert refused.item() == 2
    assert hits.tolist() == [False, False, False, True, True, False]
    assert slots[0] >= 16 and slots[1] >= 0 and slots[2] == slots[-1] == -1
    for actual, expected in zip(buffers, before):
        torch.testing.assert_close(actual, expected)


def test_graph_replay_refreshes_timestamp_and_restores_input_order():
    table = get_scored_table([128], 128, enable_overflow=True)
    keys = torch.arange(149, device="cuda")
    tids = torch.zeros_like(keys)
    status = torch.ones_like(keys, dtype=torch.uint8)
    state = (table.table_storage_, table.overflow_table_storage_,
             table._ref_counter, table.bucket_sizes, table.overflow_bucket_sizes)
    pristine = [v.clone() for v in state]
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        expected = place(table, keys, tids, status)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            for dst, src in zip(state, pristine):
                dst.copy_(src)
            actual = place(table, keys, tids, status)
        previous = 0
        for _ in range(3):
            graph.replay()
            for a, b in zip(actual, expected):
                torch.testing.assert_close(a, b)
            times = table.scores_list[0].long().unique()
            assert times.numel() == 1 and times.item() > previous
            previous = times.item()
    torch.cuda.current_stream().wait_stream(stream)


def test_reserved_keys_skips_and_zero_capacity():
    table = get_scored_table([0, 128], 128, enable_overflow=True)
    keys = torch.tensor([-1, -2, -3, -4, 7, 8, 9], device="cuda")
    tids = torch.tensor([0, 1, 0, 1, 0, 0, 1], device="cuda")
    status = torch.tensor([1, 1, 1, 1, 0, 1, 1], dtype=torch.uint8, device="cuda")
    hits, slots, _, refused = place(table, keys, tids, status)
    assert not hits.any() and refused.item() == 1
    assert (slots[:-1] == -1).all() and slots[-1] >= 0
    assert not table._ref_counter.any()
    assert not table.bucket_sizes.any() and not table.overflow_bucket_sizes.any()
    status[5] = 0
    _, slots, _, refused = place(table, keys, tids, status)
    assert refused.item() == 0 and (slots[:-1] == -1).all()
    assert table._ref_counter.sum() == 1 and table.bucket_sizes.sum() == 1


def test_wide_bucket_zero_capacity():
    # The Python table constructor needs nonempty storage to partition.
    # Exercise the native layout with no main buckets and one overflow area.
    table = get_scored_table([1024], 1024, enable_overflow=True)
    storage, offsets, width, scores, _ = _table_layout(table)
    layout = (
        (storage[:0], torch.zeros_like(offsets), width, scores, None),
        table.overflow_table_storage_,
        table.overflow_bucket_capacity_,
        torch.zeros_like(table.overflow_output_offsets_),
        table._ovf_counter,
    )
    keys = torch.arange(16, device="cuda")
    hits, slots, _, refused = cache_lookup_insert_evict(
        layout, table.bucket_sizes[:0], table.overflow_bucket_sizes,
        keys, torch.zeros_like(keys), torch.ones_like(keys, dtype=torch.uint8), False,
    )
    assert not hits.any() and (slots == -1).all()
    assert refused.item() == keys.numel() and not table._ref_counter.any()
