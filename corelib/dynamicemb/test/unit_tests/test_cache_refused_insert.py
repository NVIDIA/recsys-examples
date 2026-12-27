# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Cache refusal when a batch exhausts its eligible slots.

The cache has one 1,024-slot main bucket and 3,072 overflow slots. A batch
larger than their combined capacity must raise before forward. In the reserve
path, storage keys may already be published while their values are pending.
"""

import pytest
import torch
from dynamicemb import (
    DynamicEmbInitializerArgs,
    DynamicEmbInitializerMode,
    DynamicEmbPoolingMode,
    DynamicEmbTableOptions,
    EmbOptimType,
)
from dynamicemb.batched_dynamicemb_tables import BatchedDynamicEmbeddingTablesV2
from dynamicemb.key_value_table import get_insert_score_arg
from dynamicemb.types import CopyMode

DIM = 8
STORAGE_CAPACITY = 1 << 16
CACHE_ROWS = 1024  # one bucket of the cache
CACHE_SLOTS = 4 * CACHE_ROWS  # the bucket and the overflow area


@pytest.fixture(autouse=True)
def nan_for_unwritten_memory():
    deterministic = torch.are_deterministic_algorithms_enabled()
    warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    fill = torch.utils.deterministic.fill_uninitialized_memory
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.utils.deterministic.fill_uninitialized_memory = True
    yield
    torch.utils.deterministic.fill_uninitialized_memory = fill
    torch.use_deterministic_algorithms(deterministic, warn_only=warn_only)


def make_model(pooling_mode=DynamicEmbPoolingMode.NONE):
    assert torch.cuda.is_available()
    options = [
        DynamicEmbTableOptions(
            dim=DIM,
            max_capacity=STORAGE_CAPACITY,
            init_capacity=STORAGE_CAPACITY,
            bucket_capacity=128,
            device_id=torch.cuda.current_device(),
            index_type=torch.int64,
            embedding_dtype=torch.float32,
            # SGD keeps no optimizer state: a row is DIM floats.
            local_hbm_for_values=CACHE_ROWS * DIM * 4,
            caching=True,
            # A row holds its key: key % 100000 in every column.
            initializer_args=DynamicEmbInitializerArgs(
                mode=DynamicEmbInitializerMode.DEBUG
            ),
        )
    ]
    model = BatchedDynamicEmbeddingTablesV2(
        table_options=options,
        table_names=["t0"],
        feature_table_map=[0],
        output_dtype=torch.float32,
        pooling_mode=pooling_mode,
        optimizer=EmbOptimType.SGD,
        learning_rate=0.25,
    )
    cache = model._cache
    assert cache is not None
    km = cache._state.key_index_map
    # One bucket and an overflow area of three: the state's capacity counts both.
    assert km.capacity_ == CACHE_ROWS
    assert km.overflow_bucket_capacity_ == 3 * CACHE_ROWS
    assert cache._state.capacity == CACHE_SLOTS
    return model


def prefetch(model, keys):
    """The module's prefetch of one feature holding ``keys``; the state it queued."""
    offsets = torch.tensor([0, keys.numel()], dtype=torch.int64, device=keys.device)
    model.prefetch(keys, offsets)
    return model.runtime.peek_prefetch()


def test_refused_keys_stop_the_prefetch():
    model = make_model()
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
    model = make_model()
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
    model = make_model()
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
    ) = km.insert_and_evict_with_counter_and_overflow(
        keys, table_ids, score, report_refused=True
    )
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
    result = km.insert_and_evict_with_counter_and_overflow(
        more, torch.zeros_like(more), score
    )
    assert len(result) == 6


def test_refusal_restores_reservations_and_preserves_an_older_batch_pin():
    model = make_model()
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

    model = make_model()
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
    resolve = placement._resolve_writeback_rows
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

    monkeypatch.setattr(placement, "_resolve_writeback_rows", record_victims)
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
    from dynamicemb.lookup import inclusive_cache_path as placement
    from dynamicemb.scored_hashtable import ScoreArg
    from dynamicemb_extensions import ScorePolicy

    model = make_model()
    table = model._storage._state.key_index_map
    cache_op = placement.cache_key_placement
    checked = []

    def check_storage(
        layout, sizes, overflow_sizes, keys, tids, status, *place_args
    ):
        assert (status >= 2).all()
        score = ScoreArg(name=table.score_names_[0], policy=ScorePolicy.CONST)
        _, present, rows = table.lookup(keys, tids, score)
        assert present.all() and (rows >= 0).all()
        checked.append(len(keys))
        return cache_op(
            layout, sizes, overflow_sizes, keys, tids, status, *place_args
        )

    monkeypatch.setattr(placement, "cache_key_placement", check_storage)
    prefetch(model, torch.arange(128, device="cuda"))
    assert checked == [128]


@pytest.mark.parametrize("cache_refuses", [False, True])
def test_early_storage_eviction_propagates_placement_failure(monkeypatch, cache_refuses):
    from dynamicemb.lookup import inclusive_cache_path as placement

    model = make_model()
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
    cache_op = placement.cache_key_placement

    def check_replaced(
        layout, sizes, overflow, keys, tids, status, *place_args
    ):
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
        return cache_op(
            layout, sizes, overflow, keys, tids, status, *place_args
        )

    def fail_before_write(*args):
        raise MemoryError("injected cache value write failure")

    monkeypatch.setattr(placement, "cache_key_placement", check_replaced)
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


@pytest.mark.parametrize("pdl", ["0", "1"])
@pytest.mark.parametrize("supply_buffer", [False, True])
def test_queued_prefetch_reads_hits_after_previous_backward(monkeypatch, pdl, supply_buffer):
    monkeypatch.setenv("DYNAMICEMB_SEQUENCE_PDL", pdl)
    model = make_model()
    device = torch.device("cuda", torch.cuda.current_device())
    a = torch.tensor([37], device=device)
    b = torch.tensor([37, 53, 37], device=device)
    offsets = torch.arange(4, device=device)
    output = torch.full((3, DIM), -71.0, device=device) if supply_buffer else None
    previous = model(a, offsets[:2])
    if supply_buffer:
        model.output_alloc = lambda *args: (output, None)

    reader = torch.cuda.Stream()
    producer = torch.cuda.current_stream()
    reader.wait_stream(producer)
    with torch.cuda.stream(reader):
        model.prefetch(b, offsets)
    producer.wait_stream(reader)
    if supply_buffer:
        assert (output == -71.0).all()

    previous.backward(torch.ones_like(previous))
    with torch.no_grad():
        actual = model(b, offsets)
    if supply_buffer:
        assert actual.data_ptr() == output.data_ptr()
    expected = torch.tensor([36.75, 53.0, 36.75], device=device)
    torch.testing.assert_close(actual, expected[:, None].expand(-1, DIM), rtol=0, atol=0)


def test_queued_pooling_reuses_normalized_offsets_across_streams():
    model = make_model(DynamicEmbPoolingMode.SUM)
    keys = torch.tensor([3, 5, 3], device="cuda")
    offsets = torch.tensor([0, 1, 3], dtype=torch.int32, device="cuda")
    weights = torch.tensor([2.0, 3.0, 4.0], device="cuda")
    consumer = torch.cuda.current_stream()
    producer = torch.cuda.Stream()
    producer.wait_stream(consumer)
    with torch.cuda.stream(producer):
        model.prefetch(keys, offsets, forward_stream=consumer)
    queued_offsets = model.runtime.peek_prefetch().offsets
    assert queued_offsets.dtype == torch.int64

    # A mismatched forward must leave the queued batch available.
    with pytest.raises(ValueError, match="prefetched batch"):
        model(keys, offsets[::2])
    with pytest.raises(ValueError, match="prefetched batch"):
        model(keys[:2], torch.tensor([0, 1, 2], device="cuda"))

    output = model(keys, offsets, pooling_weights=weights)
    assert output.grad_fn.offsets is queued_offsets
    expected = torch.tensor([6.0, 27.0], device="cuda")
    torch.testing.assert_close(output, expected[:, None].expand(-1, DIM))
    output.backward(torch.tensor([1.0, 2.0], device="cuda")[:, None].expand_as(output))

    # SGD updates keys 3 and 5 with weighted gradients 10 and 6.
    rows = model(keys, offsets, unpooled=True)
    assert rows.grad_fn.offsets is None
    updated = torch.tensor([0.5, 3.5, 0.5], device="cuda")
    torch.testing.assert_close(rows, updated[:, None].expand(-1, DIM))
    rows.sum().backward()


@pytest.mark.parametrize("pdl", ["0", "1"])
def test_queued_pooled_gather_observes_previous_backward(monkeypatch, pdl):
    monkeypatch.setenv("DYNAMICEMB_SEQUENCE_PDL", pdl)
    model = make_model(DynamicEmbPoolingMode.SUM)
    keys = torch.tensor([37, 53, 37], device="cuda")
    offsets = keys.new_tensor([0, 3])
    previous = model(keys[:1], keys.new_tensor([0, 1]))
    model.prefetch(keys, offsets)
    assert model.runtime.peek_prefetch().prefetched_embs is None
    previous.sum().backward()
    with torch.no_grad():
        result = model(keys, offsets)
    torch.testing.assert_close(result, torch.full_like(result, 2 * 36.75 + 53))


@pytest.mark.parametrize("pdl", ["0", "1"])
def test_inline_sequence_reads_fresh_rows_after_initialization(monkeypatch, pdl):
    from dynamicemb.lookup import prefetch_executor

    monkeypatch.setenv("DYNAMICEMB_SEQUENCE_PDL", pdl)
    model = make_model()
    known = torch.tensor([11], device="cuda")
    offsets = torch.arange(6, device="cuda")
    model(known, offsets[:2]).sum().backward()
    backing = torch.tensor([31], device="cuda")
    model._storage.insert(backing, torch.zeros_like(backing),
                          torch.full((1, DIM), -31.0, device="cuda"))
    initialize = prefetch_executor.create_initialized_rows
    producer = torch.cuda.current_stream()

    def delayed_initialize(*args):
        assert torch.cuda.current_stream() != producer
        torch.cuda._sleep(20_000_000)
        return initialize(*args)

    monkeypatch.setattr(prefetch_executor, "create_initialized_rows", delayed_initialize)
    buffers = model._cache._state.buffers
    gather = buffers.gather_emb_by_entry
    pending = []

    def finish(rows, tids, reverse, output, out_rows=None, *, max_blocks=0):
        if max_blocks:
            assert max_blocks == 264
            return gather(rows, tids, reverse, output, out_rows, max_blocks=max_blocks)
        pending.append((rows[reverse] >= 0).tolist())
        # Inspect prefilled rows before forward handles the backing read.
        expected = torch.tensor([47., 10.75, 47.], device="cuda")
        torch.testing.assert_close(output[[0, 1, 3]], expected[:, None].expand(-1, DIM))
        gather(rows, tids, reverse, output, out_rows)

    monkeypatch.setattr(buffers, "gather_emb_by_entry", finish)
    keys = torch.tensor([47, 11, 31, 47, 31], device="cuda")
    with torch.no_grad():
        output = model(keys, offsets)
    assert pending == [[False, False, True, False, True]]
    expected = torch.tensor([47., 10.75, -31., 47., -31.], device="cuda")
    torch.testing.assert_close(output, expected[:, None].expand(-1, DIM))


def test_explicit_refill_waits_at_forward_and_flush(monkeypatch):
    from dynamicemb.state import exchange as row_io

    monkeypatch.setenv("DYNAMICEMB_PREFETCH_REFILL_STREAM", "1")
    model = make_model()
    keys = torch.tensor([17, 41], device="cuda")
    tids = torch.zeros_like(keys)
    offsets = torch.arange(3, device="cuda")
    expected = torch.full((2, DIM), 13., device="cuda")
    model._storage.insert(keys, tids, expected)
    producer = torch.cuda.Stream()
    forward = torch.cuda.current_stream()
    producer.wait_stream(forward)
    exchange = row_io.exchange_rows

    def delayed(*args, **kwargs):
        assert torch.cuda.current_stream() not in (forward, producer)
        torch.cuda._sleep(5_000_000)
        return exchange(*args, **kwargs)

    monkeypatch.setattr(row_io, "exchange_rows", delayed)
    with torch.cuda.stream(producer):
        model.prefetch(keys, offsets, forward_stream=forward)
        model.prefetch(keys, offsets, forward_stream=forward)
        assert model.runtime.num_queued_batches == 2
        assert model.runtime.peek_prefetch().batch_ready is not None
    first = model(keys, offsets)
    assert model.runtime.peek_prefetch().batch_ready is not None
    torch.testing.assert_close(first, expected, atol=0, rtol=0)
    first.sum().backward()
    with torch.no_grad():
        torch.testing.assert_close(model(keys, offsets), expected - .25, atol=0, rtol=0)
    model.flush()
    found = model._storage.find(keys, tids, copy_mode=CopyMode.VALUE)
    torch.testing.assert_close(found[7].values, expected - .25, atol=0, rtol=0)


def test_cpu_refill_compacts_only_storage_hits(monkeypatch):
    import os

    from dynamicemb.state import exchange as row_io, host_io

    monkeypatch.setenv("DYNAMICEMB_HOST_READ", "cpu")
    monkeypatch.setenv("DYNAMICEMB_SEQUENCE_PDL", "0")
    monkeypatch.setattr(host_io, "gather_cores", lambda device: [min(os.sched_getaffinity(0))])
    model = make_model()
    backing = model._storage._state.buffers
    known = torch.tensor([11], device="cuda")
    model._storage.insert(
        known, torch.zeros_like(known), torch.full((1, DIM), -11., device="cuda")
    )
    choose_reader = backing.host_reader.select
    exchange = row_io.exchange_rows
    transferred = []

    def small_batch(storage, cache, count, read_ahead):
        assert count == 1
        return choose_reader(storage, cache, 1 << 20, read_ahead)

    def check_transfer(storage, cache, rows, *args, **kwargs):
        assert kwargs["host_reader"] is not None
        transferred.append(rows.numel())
        return exchange(storage, cache, rows, *args, **kwargs)

    monkeypatch.setattr(backing.host_reader, "select", small_batch)
    monkeypatch.setattr(row_io, "exchange_rows", check_transfer)
    keys = torch.tensor([11, 29, 11], device="cuda")
    with torch.no_grad():
        actual = model(keys, torch.arange(4, device="cuda"))
    expected = torch.tensor([-11., 29., -11.], device="cuda")
    torch.testing.assert_close(actual, expected[:, None].expand_as(actual), rtol=0, atol=0)
    assert transferred == [1]


def test_placement_failure_blocks_old_work_and_maintenance(monkeypatch, tmp_path):
    from dynamicemb.lookup import inclusive_cache_path as placement

    model = make_model()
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
