# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Cache refusal when a batch exhausts its eligible slots.

The cache has one 1,024-slot main bucket and 3,072 overflow slots. A batch
larger than their combined capacity must raise before forward. In the reserve
path, storage keys may already be published while their values are pending.
"""

import pytest
import torch
from dynamicemb.key_value_table import get_insert_score_arg
from dynamicemb.types import CopyMode

from prefetch_helpers import DIM, CACHE_ROWS, CACHE_SLOTS, STORAGE_CAPACITY, make_cache_model

pytestmark = pytest.mark.usefixtures("nan_for_unwritten_memory")


def prefetch(model, keys):
    """The module's prefetch of one feature holding ``keys``; the state it queued."""
    offsets = torch.tensor([0, keys.numel()], dtype=torch.int64, device=keys.device)
    model.prefetch(keys, offsets)
    return model.runtime.peek_prefetch()


def test_refused_keys_stop_the_prefetch():
    model = make_cache_model()
    # More new keys than the cache's 4096 slots (bucket + overflow), all distinct.
    keys = torch.arange(1, 6001, dtype=torch.int64, device="cuda")
    with pytest.raises(RuntimeError, match="could not place"):
        prefetch(model, keys)
    torch.cuda.synchronize()

    # No pin is left behind.
    counter = model._cache._state.key_index_map._ref_counter
    assert torch.count_nonzero(counter).item() == 0

    assert model.runtime.num_queued_batches == 0


def test_a_batch_that_fits_is_not_refused():
    model = make_cache_model()
    keys = torch.arange(1, CACHE_ROWS + 1, dtype=torch.int64, device="cuda")
    state = prefetch(model, keys)
    torch.cuda.synchronize()
    assert state.placement.slots is state.placement.value_rows
    assert state.prefetched_embs is None
    assert bool((state.placement.slots >= 0).all())
    counter = model._cache._state.key_index_map._ref_counter
    assert counter.sum().item() == keys.numel()


@pytest.mark.parametrize("deterministic", [False, True])
def test_the_insert_counts_the_keys_it_refuses(monkeypatch, deterministic):
    if deterministic:
        monkeypatch.setenv("DEMB_DETERMINISM_MODE", "1")
    else:
        monkeypatch.delenv("DEMB_DETERMINISM_MODE", raising=False)
    model = make_cache_model()
    state = model._cache._state
    km = state.key_index_map
    keys = torch.arange(1, 6001, dtype=torch.int64, device="cuda")
    table_ids = torch.zeros_like(keys)
    score = get_insert_score_arg(state, keys.numel(), keys.device, None)
    (
        slots,
        num_evicted,
        evicted_keys,
        evicted_indices,
        _,
        _,
        num_refused,
    ) = km.insert_and_evict_with_counter_and_overflow(keys, table_ids, score, report_refused=True)
    # The empty cache evicts nothing: every "evicted" key is one it refused, the
    # keys past its slots, each with a negative index.
    assert num_refused == keys.numel() - CACHE_SLOTS
    assert num_evicted == num_refused
    assert int((evicted_indices < 0).sum()) == num_refused
    expected_slots = torch.arange(CACHE_SLOTS, device="cuda")
    assert torch.equal(slots[slots >= 0].sort().values, expected_slots)
    assert torch.equal(keys[slots < 0], evicted_keys.sort().values)
    assert torch.count_nonzero(km._ref_counter).item() == 0

    # Not asked for the count, the insert returns what it always did.
    more = torch.arange(10001, 10011, dtype=torch.int64, device="cuda")
    score = get_insert_score_arg(state, more.numel(), more.device, None)
    result = km.insert_and_evict_with_counter_and_overflow(more, torch.zeros_like(more), score)
    assert len(result) == 6


def test_refusal_restores_reservations_and_preserves_an_older_batch_pin():
    model = make_cache_model()
    resident = torch.arange(1, 65, device="cuda")
    prefetch(model, resident)
    cache_map = model._cache._state.key_index_map
    before = cache_map._ref_counter.clone()
    previous_keys = cache_map.keys_.clone()
    assert before.sum() == resident.numel()
    new_keys = torch.arange(2001, 2001 + CACHE_SLOTS, device="cuda")
    mixed = torch.cat((resident.flip(0), new_keys))

    with pytest.raises(RuntimeError, match="could not place"):
        prefetch(model, mixed)
    torch.testing.assert_close(cache_map.keys_, previous_keys)
    torch.testing.assert_close(cache_map._ref_counter, before)
    assert cache_map.overflow_bucket_sizes.sum() == 0


def test_cache_publishes_before_exchange_and_orders_next_prefetch(monkeypatch):
    from dynamicemb.lookup import inclusive_cache_path as placement

    model = make_cache_model()
    keys = torch.arange(1, CACHE_ROWS + 1, device="cuda")
    tids = torch.zeros_like(keys)
    offsets = torch.arange(len(keys) + 1, device="cuda")
    model(keys, offsets).sum().backward()
    cache = model._cache
    _, hits, slots = cache.lookup(keys, tids)
    assert hits.all()
    buffers = cache._state.buffers
    dirty = buffers.load_to_padded(slots, tids, CopyMode.VALUE)
    incoming = keys + CACHE_ROWS
    expected = -incoming.float()[:, None].expand(-1, DIM).contiguous()
    model._storage.insert(incoming, tids, expected)
    resolve = placement.resolve_writeback_rows
    submit = placement.PrefetchExecutor.submit
    victims_seen = []

    def record_victims(state, victims, victim_tids):
        victims_seen.append(victims)
        return resolve(state, victims, victim_tids)

    def check_then_exchange(self, *, exchange, **kwargs):
        # New owners are already searchable, but each captured victim still
        # has its original trained value at this point.
        _, found, assigned = cache.lookup(incoming, tids)
        assert found.all()
        assert assigned.unique().numel() == len(incoming)
        victims = victims_seen[-1]
        assert victims.numel() > 0
        torch.testing.assert_close(exchange.writeback.values, dirty[victims - 1])
        return submit(self, exchange=exchange, **kwargs)

    monkeypatch.setattr(placement, "resolve_writeback_rows", record_victims)
    monkeypatch.setattr(placement.PrefetchExecutor, "submit", check_then_exchange)
    first, second = torch.cuda.Stream(), torch.cuda.Stream()
    first.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(first):
        model.prefetch(incoming, offsets)
    # No explicit wait between the two prefetch streams: the table gate orders them.
    with torch.cuda.stream(second):
        model.prefetch(incoming, offsets)
        outputs = [model(incoming, offsets) for _ in range(2)]
        for output in outputs:
            torch.testing.assert_close(output, expected)
        sum(out.sum() for out in outputs).backward()
        assert cache._state.key_index_map._ref_counter.sum() == 0
        (victims,) = victims_seen
        stored = model._storage.find(victims, torch.zeros_like(victims), copy_mode=CopyMode.VALUE)
        assert stored[5].all()
        torch.testing.assert_close(stored[7].values, dirty[victims - 1])
    torch.cuda.current_stream().wait_stream(second)


def test_storage_insertion_is_visible_before_cache_lookup(monkeypatch):
    from dynamicemb.lookup import key_placement
    from dynamicemb.scored_hashtable import ScoreArg
    from dynamicemb_extensions import ScorePolicy

    model = make_cache_model()
    table = model._storage._state.key_index_map
    cache_op = key_placement.cache_key_placement
    checked = []

    def check_storage(key_table, keys, tids, status, *place_args):
        assert (status >= 2).all()
        score = ScoreArg(name=table.score_names_[0], policy=ScorePolicy.CONST)
        _, present, rows = table.lookup(keys, tids, score)
        assert present.all() and (rows >= 0).all()
        checked.append(len(keys))
        return cache_op(key_table, keys, tids, status, *place_args)

    monkeypatch.setattr(key_placement, "cache_key_placement", check_storage)
    prefetch(model, torch.arange(128, device="cuda"))
    assert checked == [128]


@pytest.mark.parametrize("cache_refuses", [False, True])
def test_early_storage_eviction_propagates_placement_failure(monkeypatch, cache_refuses):
    from dynamicemb.lookup import key_placement

    model = make_cache_model()
    backing = model._storage._state
    table = backing.key_index_map
    residents = torch.arange(2 * STORAGE_CAPACITY, device="cuda")
    for batch in residents.split(2048):
        model._storage.insert(
            batch,
            torch.zeros_like(batch),
            batch.float()[:, None].expand(-1, DIM).contiguous(),
        )
    observed = []
    cache_op = key_placement.cache_key_placement

    def check_replaced(key_table, keys, tids, status, *place_args):
        from dynamicemb.scored_hashtable import ScoreArg
        from dynamicemb_extensions import ScorePolicy

        score = ScoreArg(name=table.score_names_[0], policy=ScorePolicy.CONST)
        _, present, rows = table.lookup(keys, tids, score)
        assert (status >= 2).all() and present.all()
        # Index replacement is visible but the physical rows still hold the
        # victims' values. New keys here are all beyond the resident range.
        values = backing.buffers.load_to_padded(rows, tids, CopyMode.VALUE)
        assert (values[:, 0] < len(residents)).all()
        observed.append(keys.numel())
        return cache_op(key_table, keys, tids, status, *place_args)

    def fail_before_write(*args):
        raise MemoryError("injected cache value write failure")

    monkeypatch.setattr(key_placement, "cache_key_placement", check_replaced)
    monkeypatch.setattr(model._cache._state.buffers, "store_from_padded", fail_before_write)
    if cache_refuses:
        failure = pytest.raises(RuntimeError, match="could not place")
        count = CACHE_SLOTS + 1
    else:
        failure = pytest.raises(MemoryError, match="cache value write")
        count = 128
    keys = torch.arange(count, device="cuda") + len(residents)
    with failure:
        prefetch(model, keys)
    assert observed == [count]
    # Verify the published index without reading unfinished values or retrying training.
    assert torch.isin(keys, table.keys_.view(torch.long).flatten()).all()
    assert model.runtime.num_queued_batches == 0
    pins = model._cache._state.key_index_map._ref_counter
    assert pins.sum().item() == (0 if cache_refuses else count)


def test_placement_failure_blocks_old_work_and_maintenance(monkeypatch, tmp_path):
    from dynamicemb.lookup import inclusive_cache_path as placement

    model = make_cache_model()
    keys = torch.tensor([17], device="cuda")
    offsets = torch.arange(2, device="cuda")
    first = model(keys, offsets)
    model.prefetch(keys, offsets)

    def fail(*args, **kwargs):
        raise RuntimeError("failed after publication")

    monkeypatch.setattr(placement.PrefetchExecutor, "submit", fail)
    with pytest.raises(RuntimeError, match="failed after publication"):
        model.prefetch(keys + 1, offsets)
    for action in (
        lambda: first.sum().backward(),
        lambda: model(keys, offsets),
        model.reset_cache_states,
        lambda: model.dump(str(tmp_path)),
        lambda: model.eval()(keys, offsets),
    ):
        with pytest.raises(RuntimeError, match="failed after publication"):
            action()
    assert model.runtime.num_queued_batches == 1
    assert not list(tmp_path.iterdir())
