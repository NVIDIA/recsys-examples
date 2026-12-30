# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0

"""Inline and queued output, initialization and refill ordering."""

import pytest
import torch

from dynamicemb import (
    DynamicEmbInitializerArgs,
    DynamicEmbInitializerMode,
    DynamicEmbPoolingMode,
    ProbabilisticAdmissionStrategy,
    RowMapping,
)

from dynamicemb.types import CopyMode

from prefetch_helpers import (
    CAPACITY,
    DIM,
    Pooling,
    Score,
    make_model,
    make_cache_model,
    make_executor,
    batch,
    lookup,
)

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


@pytest.mark.parametrize("retain", [True, False])
@pytest.mark.parametrize("mapping", [RowMapping.SLOT, RowMapping.INDIRECT])
def test_hbm_direct_protects_new_keys_across_waves(monkeypatch, retain, mapping):
    monkeypatch.setenv("DEMB_DETERMINISM_MODE", "1")
    model = make_model(
        capacity=128, score=Score.LFU, retain=retain, value_row_mapping=mapping
    )
    table = model.tables.key_index_map
    assert table.capacity() == 128
    old = torch.arange(1, 129, device="cuda")
    with torch.no_grad():
        model(*batch(old.repeat_interleave(10)))
    assert not table._ref_counter.any()
    assert (table.gather_score_blocks(0, old - 1) == 10).all()

    # The first newcomer is the unique LFU minimum when the second wave starts.
    keys = old.new_tensor([129, 130])
    destination = torch.full((2, DIM), torch.nan, device="cuda")
    model.output_alloc = lambda *args: (destination, None)
    output = model(*batch(keys))
    assert output.data_ptr() == destination.data_ptr()
    torch.testing.assert_close(output, keys.float()[:, None].expand(-1, DIM))
    slots = table.slots_of(keys, torch.zeros_like(keys))
    assert (slots >= 0).all() and slots[0] != slots[1]
    assert (table._ref_counter[slots] == 1).all()
    output.sum().backward()
    assert not table._ref_counter.any()

    evicted = old[table.slots_of(old, torch.zeros_like(old)) < 0]
    assert evicted.numel() == 2
    if retain:
        assert sorted(model.pop_evicted_keys()["t"].tolist()) == evicted.tolist()


@pytest.mark.usefixtures("nan_for_unwritten_memory")
@pytest.mark.parametrize("deterministic", [True, False])
@pytest.mark.parametrize(
    "pooling,dtype",
    [
        (Pooling.NONE, torch.float32),
        (Pooling.NONE, torch.float16),
        (Pooling.SUM, torch.float32),
    ],
)
def test_hbm_direct_zeroes_unplaced_rows(monkeypatch, deterministic, pooling, dtype):
    if deterministic:
        monkeypatch.setenv("DEMB_DETERMINISM_MODE", "1")
    else:
        monkeypatch.delenv("DEMB_DETERMINISM_MODE", raising=False)
    model = make_model(
        capacity=128, score=Score.LFU, retain=True, pooling=pooling, output_dtype=dtype
    )
    old = torch.arange(1, 129, device="cuda")
    previous = model(*batch(old))  # Backward has not released these pins yet.
    keys = old.new_tensor([129, 1, 129])
    output = model(*batch(keys))
    expected = torch.zeros_like(output)
    expected[1].fill_(1)
    torch.testing.assert_close(output, expected)
    output.sum().backward()
    previous.sum().backward()
    assert not model.tables.key_index_map._ref_counter.any()
    assert not model.pop_evicted_keys()["t"].numel()


@torch.no_grad()
def test_hbm_direct_rejected_duplicates_are_initialized():
    model = make_model(admission=ProbabilisticAdmissionStrategy(probability=0.0))
    keys = torch.tensor([13, 13], device="cuda")
    model.prefetch(*batch(keys))
    actual = model(*batch(keys))
    torch.testing.assert_close(actual, keys.float()[:, None].expand(-1, DIM))
    assert not lookup(model, keys[:1])[5].any()


@torch.no_grad()
def test_custom_initializer_keeps_placement_and_uses_padded_rows(monkeypatch):
    from dynamicemb.initializer import NormalInitializer
    from dynamicemb.lookup import inclusive_cache_path as placement

    calls = []

    class CustomInitializer(NormalInitializer):
        def __call__(self, buffer, keys, table_ids, indices):
            calls.append(keys.numel())
            return debug(buffer, keys, table_ids, indices)

    model = make_model(cache=True)
    debug = model._initializer
    model._initializer = CustomInitializer(
        DynamicEmbInitializerArgs(mode=DynamicEmbInitializerMode.NORMAL)
    )
    submit = placement.PrefetchExecutor.submit

    def observe(self, *, exchange, initialization, gather, initialize_rejected):
        assert initialize_rejected is None
        assert initialization is not None and exchange.refill.num_reads == 0
        assert gather is not None
        calls.append("padded")
        return submit(self, exchange=exchange, initialization=initialization, gather=gather)

    monkeypatch.setattr(placement.PrefetchExecutor, "submit", observe)
    keys = torch.tensor([8, 9, 8], device="cuda")
    torch.testing.assert_close(model(*batch(keys)), keys.float()[:, None].expand(-1, DIM))
    assert calls == ["padded", 2]


@pytest.mark.parametrize("pdl", ["0", "1"])
@torch.no_grad()
def test_initialized_rows_can_be_gathered_without_exchange(monkeypatch, pdl):
    from dynamicemb.lookup.prefetch_executor import (
        InitializationPlan,
        GatherPlan,
    )
    from dynamicemb.state import exchange

    def unexpected_exchange(*args, **kwargs):
        pytest.fail("no transfer was requested")

    monkeypatch.setenv("DYNAMICEMB_SEQUENCE_PDL", pdl)
    monkeypatch.setattr(exchange.RowExchange, "submit", unexpected_exchange)
    model = make_model(cache=True)
    executor = make_executor(model)
    keys = torch.tensor([17, 41], device="cuda")
    tids = torch.zeros_like(keys)
    slots = torch.tensor([3, 1], device="cuda")
    reverse = torch.tensor([1, 0, 1], device="cuda")
    output = torch.empty((3, DIM), device="cuda")
    executor.submit(
        initialization=InitializationPlan(keys, tids, slots),
        gather=GatherPlan(slots, tids, reverse, output),
    )
    torch.testing.assert_close(output, keys[reverse, None].float().expand_as(output))


@pytest.mark.parametrize("pdl", ["0", "1"])
@pytest.mark.parametrize("mode", ["sequence", "convert", "mean", "weighted", "unpooled"])
def test_inline_unique_gather_with_partial_admission(monkeypatch, pdl, mode):
    from dynamicemb import FrequencyAdmissionStrategy, KVCounter
    from dynamicemb import batched_dynamicemb_function as ops

    monkeypatch.setenv("DYNAMICEMB_SEQUENCE_PDL", pdl)
    pooling = {"mean": Pooling.MEAN, "weighted": Pooling.SUM, "unpooled": Pooling.SUM}
    dtype = torch.float16 if mode == "convert" else torch.float32
    model = make_model(
        cache=True,
        pooling=pooling.get(mode, Pooling.NONE),
        score=Score.LFU,
        output_dtype=dtype,
        admission=FrequencyAdmissionStrategy(
            threshold=3,
            counter=KVCounter(capacity=CAPACITY),
            initializer_args=DynamicEmbInitializerArgs(
                mode=DynamicEmbInitializerMode.CONSTANT, value=-7.0
            ),
        ),
    )
    with torch.no_grad():
        model(*batch(torch.tensor([11, 11, 11], device="cuda")))
    backing = torch.tensor([31], device="cuda")
    model.tables.insert(
        backing, torch.zeros_like(backing), torch.full((1, DIM), -31.0, device="cuda")
    )
    # Hit, backing refill, fresh and two occurrences of one rejected unique key.
    keys = torch.tensor([11, 31, 5, 5, 5, 9, 9], device="cuda")
    offsets = keys.new_tensor([0, 3, 7])
    expected = torch.tensor([11, -31, 5, 5, 5, -7, -7], device="cuda", dtype=dtype)
    weights = None
    allocations = []
    if mode == "mean":
        expected = torch.stack([expected[:3].mean(), expected[3:].mean()])
    elif mode == "weighted":
        weights = torch.arange(1, 8, device="cuda", dtype=torch.float32)
        weighted = expected * weights
        expected = torch.stack([weighted[:3].sum(), weighted[3:].sum()])
    elif mode == "unpooled":
        weights = torch.zeros_like(expected)
        output_rows = torch.arange(6, -1, -1, device="cuda", dtype=torch.int32)

        def allocate(n, d, dtype):
            allocations.append(torch.empty((n, d), device="cuda", dtype=dtype))
            return allocations[-1], output_rows

        model.output_alloc = allocate
        expected = expected.flip(0)

    finish = ops.forward_inclusive_cache_path
    observed = []

    def inspect(state, *args, streams):
        assert streams is model.runtime.prefetch_streams
        assert not allocations
        early = state.prefetched_embs
        assert early.output_embs is None and early.unique_embs.shape == (4, DIM)
        assert early.unique_embs.dtype == torch.float32
        unique_keys = state.unique_batch.keys
        torch.testing.assert_close(early.pending_slots >= 0, unique_keys == 31)
        ready = unique_keys != 31
        values = torch.where(unique_keys == 9, -7, unique_keys).float()
        torch.testing.assert_close(early.unique_embs[ready], values[ready, None].expand(-1, DIM))
        observed.append(True)
        return finish(state, *args, streams=streams)

    monkeypatch.setattr(ops, "forward_inclusive_cache_path", inspect)
    output = model(keys, offsets, pooling_weights=weights, unpooled=mode == "unpooled")
    assert observed == [True]
    if mode == "unpooled":
        assert len(allocations) == 1 and output.data_ptr() == allocations[0].data_ptr()
        assert output.grad_fn.output_row_indices is output_rows
    torch.testing.assert_close(output, expected[:, None].expand(-1, DIM))
    output.sum().backward()
    assert not lookup(model, keys[-1:])[5].any()
    assert not model.cache._state.key_index_map._ref_counter.any()


@pytest.mark.parametrize("dtype", [torch.float16, torch.float32])
def test_inline_all_admitted_skips_pending_gather(monkeypatch, dtype):
    from dynamicemb import batched_dynamicemb_function as ops

    model = make_model(
        cache=True,
        admission=ProbabilisticAdmissionStrategy(probability=1.0),
        output_dtype=dtype,
    )
    keys = torch.tensor([8, 12, 8], device="cuda")
    finish = ops.forward_inclusive_cache_path

    def inspect(state, *args, streams):
        assert streams is model.runtime.prefetch_streams
        early = state.prefetched_embs
        assert early.pending_slots is None
        assert (early.output_embs is not None) == (dtype == torch.float32)
        assert (early.unique_embs is not None) == (dtype == torch.float16)
        return finish(state, *args, streams=streams)

    monkeypatch.setattr(ops, "forward_inclusive_cache_path", inspect)
    output = model(*batch(keys))
    torch.testing.assert_close(output, keys.to(dtype)[:, None].expand(-1, DIM))
    output.sum().backward()


@torch.no_grad()
def test_all_cache_hits_leave_the_full_gather_to_forward(monkeypatch):
    from dynamicemb.lookup.prefetch_executor import PrefetchExecutor

    model = make_model(cache=True)
    keys = torch.tensor([17, 41, 17], device="cuda")
    expected = model(*batch(keys))

    def unexpected_submit(*args, **kwargs):
        pytest.fail("all cache hits should skip value tasks")

    monkeypatch.setattr(PrefetchExecutor, "submit", unexpected_submit)
    torch.testing.assert_close(model(*batch(keys)), expected)


@pytest.mark.parametrize("score", [Score.LFU, Score.PRECISE_CUSTOMIZED])
def test_backward_keeps_locations_without_retaining_forward_inputs(score):
    model = make_model(cache=True, score=score)
    keys = torch.tensor([7, 9, 7], device="cuda")
    scores = keys if score == Score.PRECISE_CUSTOMIZED else None
    model.prefetch(*batch(keys), scores=scores)
    state = model.runtime.peek_prefetch()
    assert state.placement.slot_owner is model.cache
    assert state.prefetched_embs is None
    if score == Score.LFU:
        assert state.unique_batch.frequencies is not None
    else:
        assert state.unique_batch.customized_scores is not None

    output = model(*batch(keys), scores=scores)
    saved_batch = output.grad_fn.unique_batch
    assert saved_batch.keys is state.unique_batch.keys
    assert saved_batch.tids is state.unique_batch.tids
    assert saved_batch.frequencies is None
    assert saved_batch.customized_scores is None
    saved_placement = output.grad_fn.placement
    assert saved_placement.slots is saved_placement.value_rows is state.placement.slots
    output.sum().backward()
    assert not model.cache._state.key_index_map._ref_counter.any()


@pytest.mark.usefixtures("nan_for_unwritten_memory")
@pytest.mark.parametrize("pdl", ["0", "1"])
@pytest.mark.parametrize("supply_buffer", [False, True])
def test_queued_prefetch_reads_hits_after_previous_backward(monkeypatch, pdl, supply_buffer):
    monkeypatch.setenv("DYNAMICEMB_SEQUENCE_PDL", pdl)
    model = make_cache_model()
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


@pytest.mark.usefixtures("nan_for_unwritten_memory")
def test_queued_pooling_reuses_normalized_offsets_across_streams():
    model = make_cache_model(DynamicEmbPoolingMode.SUM)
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


@pytest.mark.usefixtures("nan_for_unwritten_memory")
@pytest.mark.parametrize("pdl", ["0", "1"])
def test_queued_pooled_gather_observes_previous_backward(monkeypatch, pdl):
    monkeypatch.setenv("DYNAMICEMB_SEQUENCE_PDL", pdl)
    model = make_cache_model(DynamicEmbPoolingMode.SUM)
    keys = torch.tensor([37, 53, 37], device="cuda")
    offsets = keys.new_tensor([0, 3])
    previous = model(keys[:1], keys.new_tensor([0, 1]))
    model.prefetch(keys, offsets)
    assert model.runtime.peek_prefetch().prefetched_embs is None
    previous.sum().backward()
    with torch.no_grad():
        result = model(keys, offsets)
    torch.testing.assert_close(result, torch.full_like(result, 2 * 36.75 + 53))


@pytest.mark.usefixtures("nan_for_unwritten_memory")
@pytest.mark.parametrize("pdl", ["0", "1"])
def test_inline_sequence_reads_fresh_rows_after_initialization(monkeypatch, pdl):
    from dynamicemb.lookup import prefetch_executor

    monkeypatch.setenv("DYNAMICEMB_SEQUENCE_PDL", pdl)
    model = make_cache_model()
    known = torch.tensor([11], device="cuda")
    offsets = torch.arange(6, device="cuda")
    model(known, offsets[:2]).sum().backward()
    backing = torch.tensor([31], device="cuda")
    model._storage.insert(
        backing, torch.zeros_like(backing), torch.full((1, DIM), -31.0, device="cuda")
    )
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
            return gather(rows, tids, reverse, output, out_rows, max_blocks=max_blocks)
        pending.append((rows[reverse] >= 0).tolist())
        # Inspect prefilled rows before forward handles the backing read.
        expected = torch.tensor([47.0, 10.75, 47.0], device="cuda")
        torch.testing.assert_close(output[[0, 1, 3]], expected[:, None].expand(-1, DIM))
        gather(rows, tids, reverse, output, out_rows)

    monkeypatch.setattr(buffers, "gather_emb_by_entry", finish)
    keys = torch.tensor([47, 11, 31, 47, 31], device="cuda")
    with torch.no_grad():
        output = model(keys, offsets)
    assert pending == [[False, False, True, False, True]]
    expected = torch.tensor([47.0, 10.75, -31.0, 47.0, -31.0], device="cuda")
    torch.testing.assert_close(output, expected[:, None].expand(-1, DIM))


@pytest.mark.usefixtures("nan_for_unwritten_memory")
@pytest.mark.parametrize("separate_producer", [True, False])
def test_explicit_refill_waits_at_forward_and_flush(monkeypatch, separate_producer):
    from dynamicemb.state.exchange import RowExchange

    monkeypatch.delenv("DYNAMICEMB_PREFETCH_REFILL_STREAM", raising=False)
    model = make_cache_model()
    keys = torch.tensor([17, 41], device="cuda")
    tids = torch.zeros_like(keys)
    offsets = torch.arange(3, device="cuda")
    expected = torch.full((2, DIM), 13.0, device="cuda")
    model._storage.insert(keys, tids, expected)
    forward = torch.cuda.current_stream()
    producer = torch.cuda.Stream() if separate_producer else forward
    producer.wait_stream(forward)
    exchange = RowExchange.submit

    def delayed(*args, **kwargs):
        assert args[0].explicit_prefetch
        assert torch.cuda.current_stream() not in (forward, producer)
        torch.cuda._sleep(5_000_000)
        return exchange(*args, **kwargs)

    monkeypatch.setattr(RowExchange, "submit", delayed)
    with torch.cuda.stream(producer):
        model.prefetch(keys, offsets, forward_stream=forward if separate_producer else None)
        model.prefetch(keys, offsets, forward_stream=forward if separate_producer else None)
        assert model.runtime.num_queued_batches == 2
        assert model.runtime.peek_prefetch().batch_ready is not None
    first = model(keys, offsets)
    assert model.runtime.peek_prefetch().batch_ready is not None
    torch.testing.assert_close(first, expected, atol=0, rtol=0)
    first.sum().backward()
    with torch.no_grad():
        torch.testing.assert_close(model(keys, offsets), expected - 0.25, atol=0, rtol=0)
    model.flush()
    found = model._storage.find(keys, tids, copy_mode=CopyMode.VALUE)
    torch.testing.assert_close(found[7].values, expected - 0.25, atol=0, rtol=0)


@pytest.mark.usefixtures("nan_for_unwritten_memory")
def test_cpu_refill_compacts_only_storage_hits(monkeypatch):
    import os

    from dynamicemb.state import host_row_io
    from dynamicemb.state.exchange import RowExchange

    monkeypatch.setenv("DYNAMICEMB_HOST_READ", "cpu")
    monkeypatch.setenv("DYNAMICEMB_SEQUENCE_PDL", "0")
    monkeypatch.setattr(host_row_io, "gather_cores", lambda device: [min(os.sched_getaffinity(0))])
    model = make_cache_model()
    known = torch.tensor([11], device="cuda")
    model._storage.insert(
        known, torch.zeros_like(known), torch.full((1, DIM), -11.0, device="cuda")
    )
    choose_reader = RowExchange._select_host_reader
    exchange = RowExchange.submit
    transferred = []

    def small_batch(self, count):
        assert count == 1
        return choose_reader(self, 1 << 20)

    def check_transfer(self, plan, **kwargs):
        assert kwargs["host_reader"] is not None
        transferred.append(plan.refill.storage_rows.numel())
        return exchange(self, plan, **kwargs)

    monkeypatch.setattr(RowExchange, "_select_host_reader", small_batch)
    monkeypatch.setattr(RowExchange, "submit", check_transfer)
    keys = torch.tensor([11, 29, 11], device="cuda")
    with torch.no_grad():
        actual = model(keys, torch.arange(4, device="cuda"))
    expected = torch.tensor([-11.0, 29.0, -11.0], device="cuda")
    torch.testing.assert_close(actual, expected[:, None].expand_as(actual), rtol=0, atol=0)
    assert transferred == [1]
