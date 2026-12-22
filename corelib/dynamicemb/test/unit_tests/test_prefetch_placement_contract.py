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
    score=Score.TIMESTAMP,
    retain=False,
    pooling=Pooling.NONE,
    dtype=torch.float32,
    admission=None,
    value_row_mapping=RowMapping.AUTO,
):
    option = DynamicEmbTableOptions(
        dim=DIM,
        max_capacity=CAPACITY,
        init_capacity=CAPACITY,
        bucket_capacity=WIDTH,
        index_type=torch.int64,
        embedding_dtype=torch.float32,
        device_id=torch.cuda.current_device(),
        local_hbm_for_values=1024 * DIM * 4 if cache else 1024**3,
        caching=cache,
        admit_strategy=admission,
        value_row_mapping=value_row_mapping,
        score_strategy=score,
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
        output_dtype=dtype,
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
        model.tables._state, keys, torch.zeros_like(keys), const_lookup=True
    )


@pytest.mark.parametrize("impl", [None, "separate", "reserve"])
@pytest.mark.parametrize("mapping", [RowMapping.AUTO, RowMapping.INDIRECT])
@torch.no_grad()
def test_backend_and_victim_eligibility(monkeypatch, impl, mapping, tmp_path):
    from dynamicemb.lookup import inclusive_placement

    monkeypatch.delenv("DYNAMICEMB_CACHE_EVICT_IMPL", raising=False)
    monkeypatch.delenv("DEMB_INCLUSIVE_LOOKUP_IMPL", raising=False)
    if impl:
        monkeypatch.setenv("DEMB_INCLUSIVE_LOOKUP_IMPL", impl)
    calls = []
    native = inclusive_placement.storage_lookup_admit_insert

    def observe(*args, **kwargs):
        calls.append(args[0].numel())
        return native(*args, **kwargs)

    monkeypatch.setattr(inclusive_placement, "storage_lookup_admit_insert", observe)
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
    assert calls == ([] if impl == "separate" else [WIDTH, 2])
    victim = 0 if impl == "separate" else 1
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
@pytest.mark.parametrize("impl", [None, "reserve"])
@torch.no_grad()
def test_no_eviction_cannot_replace_a_resident(monkeypatch, retain, factor, impl):
    monkeypatch.delenv("DYNAMICEMB_CACHE_EVICT_IMPL", raising=False)
    monkeypatch.delenv("DEMB_INCLUSIVE_LOOKUP_IMPL", raising=False)
    if impl:
        monkeypatch.setenv("DEMB_INCLUSIVE_LOOKUP_IMPL", impl)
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
    assert not model._prefetch_states
    assert model.cache._state.key_index_map._ref_counter.count_nonzero() == 0
    current = lookup(model, keys[:-1])
    assert current[5].all()
    torch.testing.assert_close(current[7], original[7])
    torch.testing.assert_close(current[6], original[6])
    with pytest.raises(RuntimeError, match="table failed"):
        model.flush()


@torch.no_grad()
def test_default_no_eviction_cannot_replace_a_resident_for_backfill(monkeypatch):
    monkeypatch.delenv("DEMB_INCLUSIVE_LOOKUP_IMPL", raising=False)
    monkeypatch.delenv("DYNAMICEMB_CACHE_EVICT_IMPL", raising=False)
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
    assert not model._prefetch_states
    assert model.cache._state.key_index_map._ref_counter.count_nonzero() == 0


@pytest.mark.parametrize("retain", [False, True])
@pytest.mark.parametrize(
    "pooling,dtype",
    [
        (Pooling.NONE, torch.float32),
        (Pooling.NONE, torch.float16),
        (Pooling.SUM, torch.float32),
    ],
)
@torch.no_grad()
def test_hbm_direct_busy_is_not_an_admission_rejection(pooling, dtype, retain):
    model = make_model(pooling=pooling, dtype=dtype, retain=retain)
    keys = colliders(model)
    model(*batch(keys[:-1]))
    # Hit and pin all residents before asking for one new key twice.
    inputs = batch(torch.cat((keys, keys[-1:])))
    kwargs = {}
    if pooling == Pooling.NONE:
        dest = torch.full((WIDTH + 2, DIM), float("nan"), device="cuda", dtype=dtype)
        kwargs["sequence_output"] = dest
    with pytest.raises(RuntimeError, match="HBM-direct"):
        model.prefetch(*inputs, **kwargs)
    assert not model._prefetch_states
    with pytest.raises(RuntimeError, match="table failed"):
        model(*inputs)


@torch.no_grad()
def test_hbm_direct_rejected_duplicates_are_initialized():
    model = make_model(admission=ProbabilisticAdmissionStrategy(probability=0.0))
    keys = torch.tensor([13, 13], device="cuda")
    dest = torch.full((2, DIM), float("nan"), device="cuda")
    model.prefetch(*batch(keys), sequence_output=dest)
    actual = model(*batch(keys))
    torch.testing.assert_close(actual, torch.full_like(dest, 13))
    assert not lookup(model, keys[:1])[5].any()


@pytest.mark.parametrize(
    "option,reason",
    [
        ("explicit", None),
        ("default", None),
        ("cache_override", "reference selected"),
        ("eval", "unsupported table or admission"),
        ("shared", "shared access"),
        ("deterministic", "deterministic mode"),
        ("locked", "locked lookup"),
        ("custom", "unsupported table or admission"),
        ("two_scores", "unsupported table or admission"),
    ],
)
def test_placement_route_permissions(monkeypatch, option, reason):
    from dynamicemb.embedding_admission import MultiTableProbabilisticAdmitter
    from dynamicemb.lookup.inclusive_cache_path import select_inclusive_route

    class CustomAdmitter(MultiTableProbabilisticAdmitter):
        pass

    monkeypatch.delenv("DEMB_INCLUSIVE_LOOKUP_IMPL", raising=False)
    monkeypatch.delenv("DYNAMICEMB_CACHE_EVICT_IMPL", raising=False)
    if option == "explicit":
        monkeypatch.setenv("DEMB_INCLUSIVE_LOOKUP_IMPL", "reserve")
    if option == "cache_override":
        monkeypatch.setenv("DYNAMICEMB_CACHE_EVICT_IMPL", "scan")
    score = (Score.TIMESTAMP, Score.LFU) if option == "two_scores" else Score.TIMESTAMP
    model = make_model(cache=True, score=score)
    model.cache.training = option != "eval"
    if option == "deterministic":
        monkeypatch.setenv("DEMB_DETERMINISM_MODE", "1")
    if option == "locked":
        monkeypatch.setenv("DYNAMICEMB_CACHE_LOOKUP_LOCKED", "1")
    route = select_inclusive_route(
        model.cache,
        model.tables,
        CustomAdmitter(1.0) if option == "custom" else None,
        option != "shared",
        ordered_refill=True,
    )
    assert route.fallback_reason == reason
    assert route.placement == route.ordered_refill == (reason is None)
    assert not route.gather_sequence


@torch.no_grad()
def test_custom_admission_sees_only_storage_misses(monkeypatch):
    from dynamicemb.embedding_admission import MultiTableProbabilisticAdmitter

    calls = []

    class CustomAdmitter(MultiTableProbabilisticAdmitter):
        def admit(self, keys, table_ids, frequencies=None):
            calls.append(keys.tolist())
            return super().admit(keys, table_ids, frequencies)

    monkeypatch.setenv("DEMB_INCLUSIVE_LOOKUP_IMPL", "reserve")
    model = make_model(
        cache=True, admission=ProbabilisticAdmissionStrategy(probability=1.0)
    )
    model._admitter = CustomAdmitter(1.0)
    for values in ([5], [5, 6, 6], [5, 6]):
        keys = torch.tensor(values, device="cuda")
        torch.testing.assert_close(
            model(*batch(keys)), keys.float()[:, None].expand(-1, DIM)
        )
    assert calls == [[5], [6]]


@torch.no_grad()
def test_custom_initializer_keeps_placement_and_uses_padded_rows(monkeypatch):
    from dynamicemb.initializer import NormalInitializer
    from dynamicemb.lookup import inclusive_placement as placement

    calls = []

    class CustomInitializer(NormalInitializer):
        def __call__(self, buffer, keys, table_ids, indices):
            calls.append(keys.numel())
            return debug(buffer, keys, table_ids, indices)

    monkeypatch.setenv("DEMB_INCLUSIVE_LOOKUP_IMPL", "reserve")
    model = make_model(cache=True)
    debug = model._initializer
    model._initializer = CustomInitializer(
        DynamicEmbInitializerArgs(mode=DynamicEmbInitializerMode.NORMAL)
    )
    monkeypatch.setattr(model.cache._state.buffers, "_inplace_fresh", True)
    submit = placement.ExchangeExecutor.submit

    def observe(self, backing, plan, **kwargs):
        assert plan.initialize and not plan.inplace and plan.num_reads == 0
        calls.append("padded")
        return submit(self, backing, plan, **kwargs)

    monkeypatch.setattr(placement.ExchangeExecutor, "submit", observe)
    keys = torch.tensor([8, 9, 8], device="cuda")
    torch.testing.assert_close(
        model(*batch(keys)), keys.float()[:, None].expand(-1, DIM)
    )
    assert calls == ["padded", 2]


@pytest.mark.parametrize("cpu", [False, True])
@pytest.mark.parametrize("valid", [0, 2])
def test_exchange_plan_filters_both_source_and_destination(monkeypatch, cpu, valid):
    from types import SimpleNamespace

    from dynamicemb.state import mixed_dim_buffers
    from dynamicemb.state.exchange import ExchangeExecutor, ExchangePlan

    rows = torch.tensor([-1, 7, 9, 10], device="cuda")
    slots = torch.tensor([2, -1, 3, 4], device="cuda")
    if valid == 0:
        slots[2:] = -1
    tids = torch.arange(4, device="cuda")
    empty = tids[:0]
    calls = []

    def reader(cache, count, ahead):
        assert count == valid and ahead
        return object() if cpu and count else None

    def transfer(backing, cache, r, t, s, *args, **kwargs):
        calls.append(True)
        mask = (rows >= 0) & (slots >= 0)
        assert mask.sum().item() == valid
        if cpu and valid:
            assert kwargs["host_reader"] is not None
            torch.testing.assert_close((r, t, s), (rows[mask], tids[mask], slots[mask]))
        else:
            assert "host_reader" not in kwargs
            torch.testing.assert_close((r, t, s), (rows, tids, slots))

    monkeypatch.setattr(mixed_dim_buffers, "exchange_rows", transfer)
    backing = SimpleNamespace(_reader_for=reader, _background_writeback=False)
    plan = ExchangePlan(
        rows, slots, tids, valid, empty, empty, empty, None, False, None
    )
    ExchangeExecutor(SimpleNamespace()).submit(
        backing, plan, read_ahead=True, refill_stream=None
    )
    assert calls == [True]


@torch.no_grad()
def test_no_eviction_conflict_survives_actual_growth(monkeypatch):
    from dynamicemb.state.table_state import NO_EVICTION_LOAD_FACTOR

    monkeypatch.delenv("DEMB_INCLUSIVE_LOOKUP_IMPL", raising=False)
    monkeypatch.delenv("DYNAMICEMB_CACHE_EVICT_IMPL", raising=False)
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
    assert not model._prefetch_states


@pytest.mark.parametrize("optimizer", [EmbOptimType.SGD, EmbOptimType.ADAM])
@torch.no_grad()
def test_mixed_capacity_group_uses_rows_for_every_table(monkeypatch, optimizer):
    from dynamicemb.lookup import inclusive_placement as placement

    monkeypatch.setenv("DEMB_INCLUSIVE_LOOKUP_IMPL", "reserve")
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
    native = placement.storage_lookup_admit_insert

    def observe(*args, **kwargs):
        assert args[3] is not None
        calls.append(args[3].numel())
        return native(*args, **kwargs)

    monkeypatch.setattr(placement, "storage_lookup_admit_insert", observe)
    for start in [0, 128, 256, 384, 512, 640, 768, 896, 1024, 0]:
        keys = torch.arange(start, start + 128, device="cuda").repeat(2)
        torch.testing.assert_close(
            model(*batch(keys)), keys.float()[:, None].expand(-1, DIM)
        )
    assert len(calls) == 10 and calls[-1] > calls[0]
    assert model.tables.key_index_map.capacity(0) == CAPACITY
    model.reset_cache_states()
    torch.testing.assert_close(
        model(*batch(keys)), keys.float()[:, None].expand(-1, DIM)
    )
