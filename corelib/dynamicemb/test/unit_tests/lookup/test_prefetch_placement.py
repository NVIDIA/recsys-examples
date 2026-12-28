# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0

"""Exercise placement through the training entry point with real bucket collisions."""

import numpy as np
import pytest
import torch

from dynamicemb import (
    DynamicEmbInitializerArgs,
    DynamicEmbInitializerMode,
    DynamicEmbTableOptions,
    EmbOptimType,
    ProbabilisticAdmissionStrategy,
    RowMapping,
)
from dynamicemb.batched_dynamicemb_tables import BatchedDynamicEmbeddingTablesV2
from dynamicemb.key_ownership import murmur3_fmix64

from prefetch_helpers import WIDTH, CAPACITY, DIM, Pooling, Score, make_model, batch, lookup

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


def colliders(model, factor=1):
    # These keys still share bucket zero when the mapping grows by factor.
    cap = model.tables.key_index_map.capacity(0) * factor
    keys = np.arange(1, 4 * cap + 1, dtype=np.int64)
    hashes = murmur3_fmix64(keys) & np.uint64(0x7FFFFFFFFFFFFFFF)
    group = keys[hashes % cap < WIDTH][: WIDTH + 1]
    assert len(group) == WIDTH + 1
    return torch.as_tensor(group, device="cuda")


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


@pytest.mark.parametrize("separate_refill", [False, True])
@pytest.mark.parametrize("erase_during_unique", [False, True])
@torch.no_grad()
def test_size_refresh_is_ordered_across_streams(monkeypatch, separate_refill, erase_during_unique):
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

    with pytest.raises(RuntimeError, match="table failed: .*exclusive access"):
        model.prefetch(*batch(keys))

    # A fresh instance places the eight keys beyond the main bucket in overflow.
    model = make_model(cache=True)
    table = model.cache._state.key_index_map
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
    model = make_model(cache=True, admission=ProbabilisticAdmissionStrategy(probability=1.0))
    model._admitter = CustomAdmitter(1.0)
    for values in ([5], [5, 7, 6, 6, 7], [5, 6]):
        keys = torch.tensor(values, device="cuda")
        torch.testing.assert_close(model(*batch(keys)), keys.float()[:, None].expand(-1, DIM))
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
    others = torch.as_tensor(candidates[hashes % capacity >= WIDTH][:count], device="cuda")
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
            initializer_args=DynamicEmbInitializerArgs(mode=DynamicEmbInitializerMode.DEBUG),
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
        torch.testing.assert_close(model(*batch(keys)), keys.float()[:, None].expand(-1, DIM))
    assert len(calls) == 10 and calls[-1][1] > calls[0][1]
    assert calls[0][0] is not calls[-1][0]
    assert calls[0][0] is calls[1][0]
    assert model.tables.key_index_map.capacity(0) == CAPACITY
    model.reset_cache_states()
    torch.testing.assert_close(model(*batch(keys)), keys.float()[:, None].expand(-1, DIM))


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
        assert admission_plan.mask is None and score_arg.value is unique_batch.frequencies
    else:
        assert admission_plan.mask.tolist() == [True, False]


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
def test_load_retains_storage_victim_once(monkeypatch, tmp_path, ordered, resident, dual_score):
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
