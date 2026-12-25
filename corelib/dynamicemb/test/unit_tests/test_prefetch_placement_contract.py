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
        pooling_mode=Pooling.NONE,
        output_dtype=torch.float32,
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
    if impl == "separate":
        # The reference inserts with collect_evicted, unavailable in ordered mode.
        monkeypatch.delenv("DEMB_DETERMINISM_MODE", raising=False)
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


@torch.no_grad()
def test_hbm_direct_rejected_duplicates_are_initialized():
    model = make_model(admission=ProbabilisticAdmissionStrategy(probability=0.0))
    keys = torch.tensor([13, 13], device="cuda")
    dest = torch.full((2, DIM), float("nan"), device="cuda")
    model.prefetch(*batch(keys), sequence_output=dest)
    actual = model(*batch(keys))
    torch.testing.assert_close(actual, torch.full_like(dest, 13))
    assert not lookup(model, keys[:1])[5].any()


@pytest.mark.parametrize("impl", ["fused", "prefetch", "invalid"])
def test_unknown_inclusive_lookup_rejected_before_placement(monkeypatch, impl):
    monkeypatch.setenv("DEMB_INCLUSIVE_LOOKUP_IMPL", impl)
    model = make_model(cache=True)
    keys = torch.arange(8, device="cuda")
    with pytest.raises(ValueError, match="DEMB_INCLUSIVE_LOOKUP_IMPL"):
        model.prefetch(*batch(keys))
    assert not lookup(model, keys)[5].any()


@pytest.mark.parametrize(
    "option,reason",
    [
        ("explicit", None),
        ("default", None),
        ("cache_override", "reference selected"),
        ("eval", "unsupported table"),
        ("storage_eval", "unsupported table"),
        ("shared", "shared access"),
        ("deterministic", None),
        ("deterministic_dual", None),
        ("deterministic_reference", "reference selected"),
        ("locked", "locked lookup"),
        ("custom", None),
        ("two_scores", None),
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
    if option.startswith("deterministic"):
        monkeypatch.setenv("DEMB_DETERMINISM_MODE", "0")
    if option == "deterministic_reference":
        monkeypatch.setenv("DEMB_INCLUSIVE_LOOKUP_IMPL", "separate")
    score = (
        (Score.TIMESTAMP, Score.LFU)
        if option in ("two_scores", "deterministic_dual")
        else Score.TIMESTAMP
    )
    model = make_model(cache=True, score=score)
    model.cache.training = option != "eval"
    model.tables.training = option != "storage_eval"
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
    from dynamicemb.lookup import inclusive_placement

    calls = []
    placements = []
    native = inclusive_placement.storage_lookup_admit_insert

    def observe(*args, **kwargs):
        placements.append(args[0].numel())
        return native(*args, **kwargs)

    class CustomAdmitter(MultiTableProbabilisticAdmitter):
        def admit(self, keys, table_ids, frequencies=None):
            calls.append(sorted(keys.tolist()))
            return keys != 7

    monkeypatch.delenv("DEMB_INCLUSIVE_LOOKUP_IMPL", raising=False)
    monkeypatch.setattr(inclusive_placement, "storage_lookup_admit_insert", observe)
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


@pytest.mark.parametrize("keep_num_valid", [False, True])
def test_unique_batch_keeps_table_local_counts_and_max_scores(keep_num_valid):
    from dynamicemb.lookup.batch import EmbeddingBatch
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
    assert unique_batch.embs is None


@pytest.mark.parametrize("resident", [[], [3], [3, 5]])
@torch.no_grad()
def test_effective_frequencies_preserve_batch_increments(resident):
    from dynamicemb.lookup.batch import EmbeddingBatch
    from dynamicemb.lookup.inclusive_placement import (
        prepare_admission,
        prepare_placement_score,
    )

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
    model.tables.training = True
    unique_batch = EmbeddingBatch(keys, torch.zeros_like(keys), keys.new_tensor([3, 2]))
    with model._table_gate():
        original = prepare_admission(backing, unique_batch, None)
        plan = prepare_admission(backing, unique_batch, CountingAdmitter())
        score = prepare_placement_score(backing, unique_batch, plan)
    assert original.effective_frequencies is unique_batch.frequencies
    assert unique_batch.frequencies.tolist() == [3, 2]
    assert score.value is plan.effective_frequencies
    expected = [3 if 3 in resident else 10, 2 if 5 in resident else 9]
    assert score.value.tolist() == expected
    if len(resident) == 2:
        assert plan.mask is None and score.value is unique_batch.frequencies
    else:
        assert plan.mask.tolist() == [True, False]


def test_backward_keeps_locations_without_retaining_forward_inputs():
    model = make_model(cache=True, score=Score.LFU)
    keys = torch.tensor([7, 9, 7], device="cuda")
    model.prefetch(*batch(keys))
    placement = model._prefetch_states[0].placement
    assert placement.slot_owner is model.cache
    assert placement.unique_batch.frequencies is not None
    assert placement.unique_batch.embs is None
    output = model(*batch(keys))
    saved = output.grad_fn.placement
    assert saved.unique_batch.keys is placement.unique_batch.keys
    assert saved.unique_batch.tids is placement.unique_batch.tids
    assert saved.unique_batch.frequencies is None and saved.unique_batch.embs is None
    assert saved.slots is saved.value_rows is placement.slots
    output.sum().backward()
    assert not model.cache._state.key_index_map._ref_counter.any()


def test_device_count_empty_batch():
    from dynamicemb.lookup.batch import EmbeddingBatch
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
    from dynamicemb.lookup import inclusive_placement

    native = inclusive_placement.storage_lookup_admit_insert
    calls = []

    def observe(*args, **kwargs):
        calls.append(args[0].numel())
        return native(*args, **kwargs)

    monkeypatch.setattr(inclusive_placement, "storage_lookup_admit_insert", observe)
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
def test_dual_score_custom_ranking_protects_batch_hit(monkeypatch):
    from dynamicemb.lookup import inclusive_placement

    monkeypatch.delenv("DEMB_INCLUSIVE_LOOKUP_IMPL", raising=False)
    monkeypatch.delenv("DYNAMICEMB_CACHE_EVICT_IMPL", raising=False)
    monkeypatch.delenv("DEMB_DETERMINISM_MODE", raising=False)
    native = inclusive_placement.storage_lookup_admit_insert
    calls = []

    def observe(*args, **kwargs):
        calls.append(kwargs["score_fn_key"])
        return native(*args, **kwargs)

    monkeypatch.setattr(inclusive_placement, "storage_lookup_admit_insert", observe)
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
    fn_key = model.tables.key_index_map.score_fn_key_
    assert fn_key and calls == [fn_key, fn_key]
    torch.testing.assert_close(model.tables.pop_evicted_keys(0), keys[[1]])
    torch.testing.assert_close(lookup(model, keys)[5], keys != keys[1])

    # Detect unsupported ranking before any submission can change the table.
    monkeypatch.setenv("DEMB_DETERMINISM_MODE", "1")
    with pytest.raises(ValueError, match="custom score_function"):
        model.prefetch(*batch(keys[-1:]))
    assert calls == [fn_key, fn_key]
    assert not model._prefetch_states
    torch.testing.assert_close(lookup(model, keys)[5], keys != keys[1])
