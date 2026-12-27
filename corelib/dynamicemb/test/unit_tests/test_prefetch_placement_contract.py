# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0

"""Exercise placement through the training entry point with real bucket collisions."""

import numpy as np
import pytest
import torch

from dynamicemb import (
    DynamicEmbInitializerArgs,
    DynamicEmbInitializerMode,
    DynamicEmbPoolingMode,
    DynamicEmbScoreStrategy,
    DynamicEmbTableOptions,
    EmbOptimType,
    EvictedItemMode,
    ProbabilisticAdmissionStrategy,
    RowMapping,
)
from dynamicemb.batched_dynamicemb_tables import BatchedDynamicEmbeddingTablesV2
from dynamicemb.key_ownership import murmur3_fmix64
from dynamicemb.state.key_index_ops import _find_keys

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
WIDTH = 128
CAPACITY = 4096
DIM = 8
Pooling = DynamicEmbPoolingMode
Score = DynamicEmbScoreStrategy


def make_model(
    *,
    cache=False,
    pooling=Pooling.NONE,
    output_dtype=torch.float32,
    score=Score.TIMESTAMP,
    score_function=None,
    retain=False,
    admission=None,
    storage_width=WIDTH,
    value_row_mapping=RowMapping.AUTO,
):
    option = DynamicEmbTableOptions(
        dim=DIM,
        max_capacity=CAPACITY,
        init_capacity=CAPACITY,
        bucket_capacity=storage_width,
        index_type=torch.int64,
        embedding_dtype=torch.float32,
        device_id=torch.cuda.current_device(),
        local_hbm_for_values=1024 * DIM * 4 if cache else 1024**3,
        caching=cache,
        admit_strategy=admission,
        value_row_mapping=value_row_mapping,
        score_strategy=score,
        score_function=score_function,
        evicted_item_mode=EvictedItemMode.RETAIN_KEY
        if retain
        else EvictedItemMode.DISCARD,
        initializer_args=DynamicEmbInitializerArgs(
            mode=DynamicEmbInitializerMode.DEBUG
        ),
    )
    model = BatchedDynamicEmbeddingTablesV2(
        table_options=[option],
        table_names=["t"],
        feature_table_map=[0],
        pooling_mode=pooling,
        output_dtype=output_dtype,
        optimizer=EmbOptimType.SGD,
        learning_rate=0.0,
    )
    assert (model.cache is not None) == cache
    return model


def colliders(model, factor=1):
    # These keys still share bucket zero when the mapping grows by factor.
    cap = model.tables.key_index_map.capacity(0) * factor
    keys = np.arange(1, 4 * cap + 1, dtype=np.int64)
    hashes = murmur3_fmix64(keys) & np.uint64(0x7FFFFFFFFFFFFFFF)
    group = keys[hashes % cap < WIDTH][: WIDTH + 1]
    assert len(group) == WIDTH + 1
    return torch.as_tensor(group, device="cuda")


def batch(keys):
    return keys, torch.arange(keys.numel() + 1, device=keys.device)


def lookup(model, keys):
    return _find_keys(
        model.tables._state, keys, torch.zeros_like(keys), update_scores=False
    )


@torch.no_grad()
def test_standalone_insert_score_is_independent_of_training_batches():
    model = make_model(score=Score.STEP)
    keys = torch.tensor([3, 5, 7], device="cuda")
    tids = torch.zeros_like(keys)
    values = torch.zeros((1, DIM), device="cuda")
    model.tables.insert(keys[:1], tids[:1], values)
    model.tables.set_score(17)
    model(*batch(keys[1:2]))
    model(*batch(keys[1:2]))
    model.tables.insert(keys[2:], tids[2:], values)
    assert lookup(model, keys)[6].flatten().tolist() == [1, 2, 17]


@pytest.mark.parametrize("mapping", [RowMapping.AUTO, RowMapping.INDIRECT])
@torch.no_grad()
def test_placement_protects_batch_hits(monkeypatch, mapping, tmp_path):
    from dynamicemb.lookup import key_placement

    calls = []
    native = key_placement.storage_key_placement

    def observe(*args, **kwargs):
        calls.append(args[1].numel())
        return native(*args, **kwargs)

    monkeypatch.setattr(key_placement, "storage_key_placement", observe)
    model = make_model(
        cache=True, score=Score.PRECISE_CUSTOMIZED, retain=True, value_row_mapping=mapping
    )
    keys = colliders(model)
    assert model.tables.key_index_map.use_rows_ == (mapping is RowMapping.INDIRECT)
    assert not model.cache._state.key_index_map.use_rows_
    model(*batch(keys[:-1]), scores=torch.arange(1, WIDTH + 1, device="cuda"))
    model.reset_cache_states()
    # Read A from backing at score 1 and insert C. Placement protects A,
    # leaving B at score 2 as the unique lowest eligible victim.
    incoming = keys[[0, -1]]
    out = model(*batch(incoming), scores=torch.tensor([1, 1000], device="cuda"))
    torch.testing.assert_close(out, incoming.float()[:, None].expand(-1, DIM))
    assert calls == [WIDTH, 2]
    victim = 1
    model.flush()
    expected = torch.ones_like(keys, dtype=torch.bool)
    expected[victim] = False
    torch.testing.assert_close(lookup(model, keys)[5], expected)
    torch.testing.assert_close(model.tables.pop_evicted_keys(0), keys[[victim]])
    assert model.tables.pop_evicted_keys(0).numel() == 0
    model.reset_cache_states()
    torch.testing.assert_close(lookup(model, keys)[5], expected)
    assert model.cache._state.key_index_map._ref_counter.count_nonzero() == 0
    model.dump(str(tmp_path))
    loaded = make_model(cache=True, score=Score.PRECISE_CUSTOMIZED, retain=True)
    loaded.load(str(tmp_path))
    torch.testing.assert_close(lookup(loaded, keys)[5], expected)
    saved = keys[expected]
    reloaded = loaded(*batch(saved), scores=torch.ones_like(saved))
    torch.testing.assert_close(reloaded, saved.float()[:, None].expand(-1, DIM))


@pytest.mark.parametrize("retain", [False, True])
@pytest.mark.parametrize("factor", [1, 2])
@torch.no_grad()
def test_no_eviction_cannot_replace_a_resident(retain, factor):
    model = make_model(cache=True, score=Score.NO_EVICTION, retain=retain)
    keys = colliders(model, factor)
    model(*batch(keys[:-1]))
    original = lookup(model, keys[:-1])
    assert original[5].all()
    # One hit, one insertion in a different bucket, one full-bucket miss.
    cap = model.tables.key_index_map.capacity(0)
    candidates = np.arange(1, cap, dtype=np.int64)
    hashes = murmur3_fmix64(candidates) & np.uint64(0x7FFFFFFFFFFFFFFF)
    other = int(candidates[hashes % cap >= WIDTH][0])
    mixed = torch.stack((keys[0], keys.new_tensor(other), keys[-1]))
    with pytest.raises(RuntimeError, match="NO_EVICTION"):
        model.prefetch(*batch(mixed))
    assert model.runtime.num_queued_batches == 0
    assert model.cache._state.key_index_map._ref_counter.count_nonzero() == 0
    current = lookup(model, keys[:-1])
    assert current[5].all()
    torch.testing.assert_close(current[7], original[7])
    torch.testing.assert_close(current[6], original[6])
    with pytest.raises(RuntimeError, match="table failed"):
        model.flush()


@torch.no_grad()
def test_default_no_eviction_cannot_replace_a_resident_for_backfill():
    model = make_model(cache=True, score=Score.NO_EVICTION)
    keys = colliders(model)
    cached = keys[-1:]
    model(*batch(cached))
    # Leave this key in cache only, then fill its backing bucket completely.
    assert model.tables.erase_keys(0, cached) == 1
    model(*batch(keys[:-1]))
    assert model.cache.lookup(cached, torch.zeros_like(cached))[1].all()
    before = lookup(model, keys)
    assert before[5][:-1].all() and not before[5][-1]
    with pytest.raises(RuntimeError, match="NO_EVICTION"):
        model.prefetch(*batch(cached))
    after = lookup(model, keys)
    torch.testing.assert_close(after[5], before[5])
    torch.testing.assert_close(after[7][:-1], before[7][:-1])
    assert model.runtime.num_queued_batches == 0
    assert model.cache._state.key_index_map._ref_counter.count_nonzero() == 0


@torch.no_grad()
def test_hbm_direct_rejected_duplicates_are_initialized():
    model = make_model(admission=ProbabilisticAdmissionStrategy(probability=0.0))
    keys = torch.tensor([13, 13], device="cuda")
    model.prefetch(*batch(keys))
    actual = model(*batch(keys))
    torch.testing.assert_close(actual, keys.float()[:, None].expand(-1, DIM))
    assert not lookup(model, keys[:1])[5].any()


@pytest.mark.parametrize("separate_refill", [False, True])
@pytest.mark.parametrize("erase_during_unique", [False, True])
@torch.no_grad()
def test_size_refresh_is_ordered_across_streams(
    monkeypatch, separate_refill, erase_during_unique
):
    from dynamicemb.lookup import prefetch

    monkeypatch.setenv("DYNAMICEMB_PREFETCH_REFILL_STREAM", str(int(separate_refill)))
    model = make_model(cache=True)
    storage = model.tables
    state = storage._state
    forward = torch.cuda.current_stream()
    producer = torch.cuda.Stream()
    writer = torch.cuda.Stream()
    keys = torch.tensor([3, 5, 7], device="cuda")
    tids = torch.zeros_like(keys)
    values = torch.ones((3, DIM), device="cuda")
    inputs = batch(keys[-1:])
    producer.wait_stream(forward)
    writer.wait_stream(forward)
    order = []
    collect = storage.collect_table_sizes
    unique = prefetch.deduplicate_batch

    def track_copy(non_blocking=True):
        order.append("async" if non_blocking else "blocking")
        collect(non_blocking=non_blocking)

    def deduplicate(*args):
        order.append("unique")
        result = unique(*args)
        assert state.estimated_table_sizes.tolist() == [2]
        if erase_during_unique:
            # Simulate the erase worker taking the gate between sampling and growth.
            with torch.cuda.stream(writer), model.runtime.table_gate():
                assert storage.erase_keys(0, keys[:1]) == 1
        return result

    monkeypatch.setattr(storage, "collect_table_sizes", track_copy)
    monkeypatch.setattr(prefetch, "deduplicate_batch", deduplicate)
    with torch.cuda.stream(writer), model.runtime.table_gate():
        torch.cuda._sleep(10_000_000)
        storage.insert(keys[:2], tids[:2], values[:2])
    state.collect_table_sizes_flag = True
    with torch.cuda.stream(producer):
        model.prefetch(*inputs, forward_stream=forward)
    assert order == ["async", "unique"] + (["blocking"] if erase_during_unique else [])
    assert state.estimated_table_sizes.tolist() == [2 if erase_during_unique else 3]
    assert (model.runtime.table_gate._refill_stream is not None) == separate_refill
    model(*inputs)
    with model.exclusive_access():
        assert model.runtime.num_queued_batches == 0


@torch.no_grad()
def test_empty_batch_preserves_pending_size_refresh(monkeypatch):
    model = make_model(cache=True)
    storage = model.tables
    state = storage._state
    state.collect_table_sizes_flag = True
    with monkeypatch.context() as patch:
        patch.setattr(storage, "collect_table_sizes", lambda **kw: pytest.fail("empty copy"))
        keys = torch.empty(0, device="cuda", dtype=torch.long)
        model(keys, keys.new_zeros(2))
    assert state.collect_table_sizes_flag
    model(*batch(torch.tensor([7], device="cuda")))
    assert not state.collect_table_sizes_flag
    assert state.estimated_table_sizes.tolist() == [1]


@pytest.mark.parametrize("ordered", [False, True])
def test_inclusive_prefetch_requires_exclusive_access_before_growth(monkeypatch, ordered):
    if ordered:
        monkeypatch.setenv("DEMB_DETERMINISM_MODE", "1")
    else:
        monkeypatch.delenv("DEMB_DETERMINISM_MODE", raising=False)
    model = make_model(cache=True)
    table = model.cache._state.key_index_map
    keys = torch.arange(1, table.capacity_ + 9, device="cuda")
    with monkeypatch.context() as patch:
        gate = model.runtime.table_gate
        patch.setattr(model.runtime, "table_gate", lambda: gate())
        patch.setattr(model.tables, "expand_if_need", lambda *_: pytest.fail("growth"))
        with pytest.raises(ValueError, match="exclusive access"):
            model.prefetch(*batch(keys))
    assert model.runtime.num_queued_batches == 0
    assert not lookup(model, keys)[5].any()
    assert not table._ref_counter.any()

    # Reusing the same instance with its original gate places the eight
    # keys beyond the main bucket in overflow.
    model.prefetch(*batch(keys))
    slots = model.runtime.peek_prefetch().placement.slots
    assert (slots >= 0).all() and slots.unique().numel() == keys.numel()
    assert table.overflow_bucket_sizes.sum().item() == 8
    assert table._ref_counter.sum().item() == keys.numel()
    out = model(*batch(keys))
    torch.testing.assert_close(out, keys.float()[:, None].expand(-1, DIM))
    out.sum().backward()
    assert not table._ref_counter.any()


@torch.no_grad()
def test_custom_admission_sees_only_storage_misses(monkeypatch):
    from dynamicemb.embedding_admission import MultiTableProbabilisticAdmitter
    from dynamicemb.lookup import key_placement

    calls = []
    placements = []
    native = key_placement.storage_key_placement

    def observe(*args, **kwargs):
        placements.append(args[1].numel())
        return native(*args, **kwargs)

    class CustomAdmitter(MultiTableProbabilisticAdmitter):
        def admit(self, keys, table_ids, frequencies=None):
            calls.append(sorted(keys.tolist()))
            return keys != 7

    monkeypatch.setattr(key_placement, "storage_key_placement", observe)
    model = make_model(
        cache=True, admission=ProbabilisticAdmissionStrategy(probability=1.0)
    )
    model._admitter = CustomAdmitter(1.0)
    for values in ([5], [5, 7, 6, 6, 7], [5, 6]):
        keys = torch.tensor(values, device="cuda")
        torch.testing.assert_close(
            model(*batch(keys)), keys.float()[:, None].expand(-1, DIM)
        )
    assert calls == [[5], [6, 7]]
    assert placements == [1, 3, 2]
    keys = torch.tensor([5, 6, 7], device="cuda")
    assert lookup(model, keys)[5].tolist() == [True, True, False]
    assert model.cache.lookup(keys, torch.zeros_like(keys))[1].tolist() == [True, True, False]


@torch.no_grad()
def test_custom_frequency_admitter_keeps_its_callback_with_builtin_counter():
    from dynamicemb import FrequencyAdmissionStrategy, KVCounter
    from dynamicemb.embedding_admission import MultiTableFrequencyAdmitter

    calls = []

    class CustomAdmitter(MultiTableFrequencyAdmitter):
        def admit(self, keys, table_ids, frequencies=None):
            calls.append(sorted(keys.tolist()))
            return keys != 7

    strategy = FrequencyAdmissionStrategy(threshold=1, counter=KVCounter(capacity=CAPACITY))
    model = make_model(cache=True, admission=strategy)
    model._admitter = CustomAdmitter(threshold=1, counter=model._admitter.state())
    keys = torch.tensor([5, 7], device="cuda")
    model(*batch(keys))
    model(*batch(keys))
    assert calls == [[5, 7], [7]]
    assert lookup(model, keys)[5].tolist() == [True, False]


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
    torch.testing.assert_close(
        model(*batch(keys)), keys.float()[:, None].expand(-1, DIM)
    )
    assert calls == ["padded", 2]


@pytest.mark.parametrize("pdl", ["0", "1"])
@torch.no_grad()
def test_initialized_rows_can_be_gathered_without_exchange(monkeypatch, pdl):
    from dynamicemb.lookup.prefetch_executor import (
        InitializationPlan,
        PrefetchExecutor,
        GatherPlan,
    )
    from dynamicemb.state import exchange

    def unexpected_exchange(*args, **kwargs):
        pytest.fail("no transfer was requested")

    monkeypatch.setenv("DYNAMICEMB_SEQUENCE_PDL", pdl)
    monkeypatch.setattr(exchange.RowExchange, "submit", unexpected_exchange)
    model = make_model(cache=True)
    executor = PrefetchExecutor(
        model.cache._state.buffers, model.tables._state.buffers, model._initializer, model.optimizer
    )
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


@pytest.mark.parametrize("cpu", [False, True])
@pytest.mark.parametrize("valid", [0, 2])
@pytest.mark.parametrize("separate_stream", [False, True])
def test_exchange_plan_filters_both_source_and_destination(monkeypatch, cpu, valid, separate_stream):
    from types import SimpleNamespace

    from dynamicemb.state import exchange
    from dynamicemb.lookup.prefetch_executor import PrefetchExecutor
    from dynamicemb.state.exchange import CacheRefill, CacheWriteback, ExchangePlan

    rows = torch.tensor([-1, 7, 9, 10], device="cuda")
    slots = torch.tensor([2, -1, 3, 4], device="cuda")
    if valid == 0:
        slots[2:] = -1
    tids = torch.arange(4, device="cuda")
    empty = tids[:0]
    calls = []

    producer = torch.cuda.current_stream()
    refill = torch.cuda.Stream() if separate_stream else None

    def reader(self, count):
        assert torch.cuda.current_stream() == producer
        assert count == valid and self.read_ahead
        return object() if cpu and count else None

    def transfer(self, plan, **kwargs):
        assert torch.cuda.current_stream() == (refill if separate_stream else producer)
        r, s, t, count = plan.refill
        assert count == valid
        calls.append(True)
        mask = (rows >= 0) & (slots >= 0)
        assert mask.sum().item() == valid
        if cpu and valid:
            assert kwargs["host_reader"] is not None
            torch.testing.assert_close((r, t, s), (rows[mask], tids[mask], slots[mask]))
        else:
            assert kwargs["host_reader"] is None
            torch.testing.assert_close((r, t, s), (rows, tids, slots))

    monkeypatch.setattr(exchange.RowExchange, "_select_host_reader", reader)
    monkeypatch.setattr(exchange.RowExchange, "submit", transfer)
    plan = ExchangePlan(
        CacheRefill(rows, slots, tids, valid), CacheWriteback(empty, empty, empty)
    )
    PrefetchExecutor(
        SimpleNamespace(device=rows.device), SimpleNamespace(), None, None,
        read_ahead=True, refill_stream=refill,
    ).submit(exchange=plan)
    assert calls == [True]


@torch.no_grad()
def test_no_eviction_conflict_survives_actual_growth():
    from dynamicemb.state.table_state import NO_EVICTION_LOAD_FACTOR

    model = make_model(cache=True, score=Score.NO_EVICTION)
    capacity = model.tables.key_index_map.capacity(0)
    keys = colliders(model, 2)
    model(*batch(keys[:-1]))
    # Fill the other buckets up to the real threshold, so the next batch
    # doubles the map before attempting the final colliding key.
    candidates = np.arange(1, 2 * capacity, dtype=np.int64)
    hashes = murmur3_fmix64(candidates) & np.uint64(0x7FFFFFFFFFFFFFFF)
    count = int(capacity * NO_EVICTION_LOAD_FACTOR) - WIDTH
    others = torch.as_tensor(
        candidates[hashes % capacity >= WIDTH][:count], device="cuda"
    )
    for chunk in others.split(256):
        model(*batch(chunk))
    assert model.tables.key_index_map.capacity(0) == capacity
    with pytest.raises(RuntimeError, match="NO_EVICTION"):
        model.prefetch(*batch(keys[-1:]))
    assert model.tables.key_index_map.capacity(0) == capacity * 2
    assert lookup(model, torch.cat((keys[:-1], others)))[5].all()
    assert model.runtime.num_queued_batches == 0


@pytest.mark.parametrize("optimizer", [EmbOptimType.SGD, EmbOptimType.ADAM])
@torch.no_grad()
def test_mixed_capacity_group_uses_rows_for_every_table(monkeypatch, optimizer):
    from dynamicemb.lookup import key_placement

    options = [
        DynamicEmbTableOptions(
            dim=DIM,
            init_capacity=capacity,
            max_capacity=CAPACITY,
            bucket_capacity=WIDTH,
            device_id=torch.cuda.current_device(),
            index_type=torch.int64,
            embedding_dtype=torch.float32,
            local_hbm_for_values=512 * DIM * 4,
            caching=True,
            initializer_args=DynamicEmbInitializerArgs(
                mode=DynamicEmbInitializerMode.DEBUG
            ),
        )
        for capacity in (CAPACITY, 1024)
    ]
    model = BatchedDynamicEmbeddingTablesV2(
        table_options=options,
        table_names=["a", "b"],
        feature_table_map=[0, 1],
        pooling_mode=Pooling.NONE,
        output_dtype=torch.float32,
        optimizer=optimizer,
        learning_rate=0.0,
    )
    calls = []
    native = key_placement.storage_key_placement

    def observe(*args, **kwargs):
        assert args[0] is model.tables.key_table
        calls.append((args[0], model.tables.key_index_map.rows_.numel()))
        return native(*args, **kwargs)

    monkeypatch.setattr(key_placement, "storage_key_placement", observe)
    for start in [0, 128, 256, 384, 512, 640, 768, 896, 1024, 0]:
        keys = torch.arange(start, start + 128, device="cuda").repeat(2)
        torch.testing.assert_close(
            model(*batch(keys)), keys.float()[:, None].expand(-1, DIM)
        )
    assert len(calls) == 10 and calls[-1][1] > calls[0][1]
    assert calls[0][0] is not calls[-1][0]
    assert calls[0][0] is calls[1][0]
    assert model.tables.key_index_map.capacity(0) == CAPACITY
    model.reset_cache_states()
    torch.testing.assert_close(
        model(*batch(keys)), keys.float()[:, None].expand(-1, DIM)
    )


@pytest.mark.parametrize("keep_num_valid", [False, True])
def test_unique_batch_keeps_table_local_counts_and_max_scores(keep_num_valid):
    from dynamicemb.lookup.embedding_batch import EmbeddingBatch
    from dynamicemb.lookup.unique import deduplicate_batch

    raw = EmbeddingBatch(
        keys=torch.tensor([3, 5, 3, 3, 3], device="cuda"),
        frequencies=torch.tensor([1, 2, 3, 4, 5], device="cuda", dtype=torch.int32),
        customized_scores=torch.tensor([-5, 6, -7, 9, 10], device="cuda"),
    )
    unique_batch, reverse, sizes = deduplicate_batch(
        raw, raw.keys.new_tensor([0, 3, 5]), keep_num_valid=keep_num_valid
    )
    assert sizes.is_cuda == keep_num_valid
    if keep_num_valid:
        assert unique_batch.num_valid.is_cuda and unique_batch.num_valid.item() == 3
        assert unique_batch.keys.numel() == raw.keys.numel()
    else:
        assert unique_batch.num_valid is None and unique_batch.keys.numel() == 3
    assert sizes.tolist() == [2, 1]
    torch.testing.assert_close(unique_batch.keys[reverse], raw.keys)
    assert unique_batch.tids[reverse].tolist() == [0, 0, 0, 1, 1]
    assert unique_batch.frequencies[reverse].tolist() == [4, 2, 4, 9, 9]
    assert unique_batch.customized_scores[reverse].tolist() == [-5, 6, -5, 10, 10]


@pytest.mark.parametrize("resident", [[], [3], [3, 5]])
@torch.no_grad()
def test_effective_frequencies_preserve_batch_increments(resident):
    from dynamicemb.lookup.admission import prepare_admission
    from dynamicemb.lookup.embedding_batch import EmbeddingBatch
    from dynamicemb.score.args import get_placement_score_arg

    class CountingAdmitter:
        def admit(self, keys, tids, frequencies):
            assert keys.numel() == 2 - len(resident) > 0
            frequencies.add_(7)
            return frequencies >= 10

    model = make_model(cache=True, score=Score.LFU)
    keys = torch.tensor([3, 5], device="cuda")
    if resident:
        model(*batch(keys[: len(resident)]))
    backing = model.tables._state
    unique_batch = EmbeddingBatch(keys, torch.zeros_like(keys), keys.new_tensor([3, 2]))
    with model.runtime.table_gate():
        original = prepare_admission(backing, unique_batch, None)
        admission_plan = prepare_admission(backing, unique_batch, CountingAdmitter())
        score_arg = get_placement_score_arg(
            backing,
            keys.numel(),
            keys.device,
            effective_frequencies=admission_plan.effective_frequencies,
            customized_scores=unique_batch.customized_scores,
            table_score=1,
        )
    assert original.effective_frequencies is unique_batch.frequencies
    assert unique_batch.frequencies.tolist() == [3, 2]
    assert score_arg.value is admission_plan.effective_frequencies
    expected = [3 if 3 in resident else 10, 2 if 5 in resident else 9]
    assert score_arg.value.tolist() == expected
    if len(resident) == 2:
        assert (
            admission_plan.mask is None and score_arg.value is unique_batch.frequencies
        )
    else:
        assert admission_plan.mask.tolist() == [True, False]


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


def test_device_count_empty_batch():
    from dynamicemb.lookup.embedding_batch import EmbeddingBatch
    from dynamicemb.lookup.unique import deduplicate_batch

    raw = EmbeddingBatch(torch.empty(0, device="cuda", dtype=torch.long))
    unique_batch, reverse, sizes = deduplicate_batch(
        raw, raw.keys.new_tensor([0, 0, 0]), keep_num_valid=True
    )
    assert unique_batch.num_valid.is_cuda and unique_batch.num_valid.item() == 0
    assert sizes.is_cuda and sizes.tolist() == [0, 0]
    assert unique_batch.keys.numel() == reverse.numel() == unique_batch.tids.numel() == 0


@pytest.mark.parametrize("explicit", [None, 1024, 48])
def test_frequency_counter_width_resolved_per_model(explicit):
    from dynamicemb import FrequencyAdmissionStrategy, KVCounter

    config = KVCounter(capacity=CAPACITY, bucket_capacity=explicit)
    strategy = FrequencyAdmissionStrategy(threshold=3, counter=config)
    for width in (128, 256):
        model = make_model(cache=True, admission=strategy, storage_width=width)
        expected = width if explicit is None else explicit
        assert model._admission_counter.table_.bucket_capacity_ == expected
        assert config.bucket_capacity == explicit
        assert strategy.counter is config

    standalone = strategy.create_admitter([strategy], torch.device("cuda"))
    assert standalone.state().table_.bucket_capacity_ == (explicit or 1024)


@torch.no_grad()
def test_dual_score_placement_with_counter(monkeypatch):
    from dynamicemb import FrequencyAdmissionStrategy, KVCounter
    from dynamicemb.lookup import key_placement

    native = key_placement.storage_key_placement
    calls = []

    def observe(*args, **kwargs):
        assert args[0] is model.tables.key_table
        assert args[5][0] is model._admission_counter.key_table
        calls.append(args[1].numel())
        return native(*args, **kwargs)

    monkeypatch.setattr(key_placement, "storage_key_placement", observe)
    model = make_model(
        cache=True,
        score=(Score.TIMESTAMP, Score.LFU),
        admission=FrequencyAdmissionStrategy(
            threshold=3, counter=KVCounter(capacity=CAPACITY, bucket_capacity=WIDTH)
        ),
    )
    keys = torch.tensor([10, 20], device="cuda")
    model(*batch(keys[[0, 0, 0, 1, 1]]))
    torch.testing.assert_close(lookup(model, keys)[5], keys == 10)
    model(*batch(keys[[0, 0, 1, 1]]))
    assert calls == [2, 2]
    table = model.tables.key_index_map
    slots = table.slots_of(keys, torch.zeros_like(keys))
    assert (slots >= 0).all()
    scores = table.gather_score_blocks(0, slots).long()
    assert (scores[:, 0] > 0).all()
    assert scores[:, 1].tolist() == [5, 4]


def _evict_highest_frequency(scores, cur_timestamp):
    return -float(scores[0])


@torch.no_grad()
@pytest.mark.parametrize("ordered", [False, True])
def test_dual_score_custom_ranking_protects_batch_hit(monkeypatch, ordered):
    from dynamicemb.lookup import key_placement

    if ordered:
        monkeypatch.setenv("DEMB_DETERMINISM_MODE", "1")
    else:
        monkeypatch.delenv("DEMB_DETERMINISM_MODE", raising=False)
    native = key_placement.storage_key_placement
    calls = []

    def observe(*args, **kwargs):
        calls.append(args[0].eviction_policy)
        return native(*args, **kwargs)

    monkeypatch.setattr(key_placement, "storage_key_placement", observe)
    model = make_model(
        cache=True,
        score=(Score.LFU, Score.TIMESTAMP),
        score_function=_evict_highest_frequency,
        retain=True,
    )
    keys = colliders(model)
    # A is the hottest resident, B the next hottest. Only A is in batch two.
    model(*batch(torch.cat((keys[:-1], keys[[0, 0, 1]]))))
    model.reset_cache_states()
    incoming = keys[[0, -1]]
    output = model(*batch(incoming))
    torch.testing.assert_close(output, incoming.float()[:, None].expand(-1, DIM))
    policy = model.tables.key_index_map.eviction_policy_
    assert policy.is_custom and calls == [policy, policy]
    torch.testing.assert_close(model.tables.pop_evicted_keys(0), keys[[1]])
    torch.testing.assert_close(lookup(model, keys)[5], keys != keys[1])


@pytest.mark.parametrize("ordered", [False, True])
@pytest.mark.parametrize("resident", [False, True])
@pytest.mark.parametrize("dual_score", [False, True])
@torch.no_grad()
def test_load_retains_storage_victim_once(
    monkeypatch, tmp_path, ordered, resident, dual_score
):
    if ordered:
        monkeypatch.setenv("DEMB_DETERMINISM_MODE", "1")
    else:
        monkeypatch.delenv("DEMB_DETERMINISM_MODE", raising=False)
    options = dict(
        cache=True,
        retain=True,
        score=(Score.LFU, Score.TIMESTAMP) if dual_score else Score.PRECISE_CUSTOMIZED,
        score_function=_evict_highest_frequency if dual_score else None,
        value_row_mapping=RowMapping.INDIRECT if resident else RowMapping.SLOT,
    )
    model = make_model(**options)
    keys = colliders(model)
    # The first key has the lowest custom score or the highest frequency.
    if dual_score:
        model(*batch(torch.cat((keys[:-1], keys[:1]))))
    else:
        model(*batch(keys[:-1]), scores=torch.arange(1, WIDTH + 1, device="cuda"))
    if not resident:
        model.reset_cache_states()

    source = make_model(**options)
    source(*batch(keys[-1:]), scores=None if dual_score else keys[-1:])
    source.dump(str(tmp_path))
    model.load(str(tmp_path))
    torch.testing.assert_close(lookup(model, keys)[5], keys != keys[0])
    assert model.cache.lookup(keys[:1], torch.zeros_like(keys[:1]))[1].item() == resident
    torch.testing.assert_close(model.tables.pop_evicted_keys(0), keys[:1])
    model.flush()
    assert model.tables.pop_evicted_keys(0).numel() == 0
    model.reset_cache_states()
    assert model.tables.pop_evicted_keys(0).numel() == 0


@torch.no_grad()
def test_cache_only_insert_does_not_report_an_eviction():
    model = make_model(cache=True, retain=True)
    keys = colliders(model)
    # The batch protects every storage slot. Its one excess key lives only in cache.
    model(*batch(keys))
    missing = keys[~lookup(model, keys)[5]]
    assert missing.numel() == 1
    assert model.cache.lookup(missing, torch.zeros_like(missing))[1].all()
    assert model.tables.pop_evicted_keys(0).numel() == 0
    model.flush()
    assert model.tables.pop_evicted_keys(0).numel() == 0
