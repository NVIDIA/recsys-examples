# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Inclusive placement protects batch hits and preserves dirty cache values."""

import pytest
import torch
from dynamicemb import (
    DynamicEmbInitializerArgs,
    DynamicEmbInitializerMode,
    DynamicEmbPoolingMode,
    DynamicEmbScoreStrategy,
    DynamicEmbTableOptions,
    EmbOptimType,
    FrequencyAdmissionStrategy,
    KVCounter,
    ProbabilisticAdmissionStrategy,
    RowMapping,
)
from dynamicemb.batched_dynamicemb_tables import BatchedDynamicEmbeddingTablesV2
from dynamicemb.embedding_admission import MultiTableFrequencyAdmitter, MultiTableKVCounter
from dynamicemb.key_ownership import murmur3_fmix64
from dynamicemb.lookup.embedding_batch import EmbeddingBatch
from dynamicemb.lookup.inclusive_cache_path import prefetch_inclusive_cache_path
from dynamicemb.lookup.prefetch_executor import PrefetchExecutor
from dynamicemb.scored_hashtable import ScoreArg, ScorePolicy
from dynamicemb.state.key_index_ops import _find_keys
from dynamicemb.types import CopyMode

from prefetch_helpers import CACHE_ROWS, DIM, STORAGE_CAPACITY, WIDTH, batch, make_model

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")

S = DynamicEmbScoreStrategy
CHUNK = 2048
RESIDENT = 1500  # keys of the batch that storage has and the cache lacks
NEW = 1500  # new keys of the batch


def make_retaining_model(capacity=STORAGE_CAPACITY):
    return make_model(
        cache=True,
        capacity=capacity,
        score=S.PRECISE_CUSTOMIZED,
        pooling=DynamicEmbPoolingMode.SUM,
        retain=True,
    )


def train_step(module, keys, device, scores):
    keys = torch.as_tensor(keys, device=device)
    output = module(*batch(keys), scores=torch.as_tensor(scores, device=device))
    output.sum().backward()
    torch.testing.assert_close(output, (keys % 100000).float()[:, None].expand(-1, DIM))


@pytest.mark.parametrize("lookup_impl", ["scalar", "sorted"])
def test_storage_hits_survive_higher_scoring_misses(monkeypatch, lookup_impl):
    monkeypatch.setenv("DYNAMICEMB_CACHE_LOOKUP_IMPL", lookup_impl)
    device = torch.device("cuda", torch.cuda.current_device())
    module = make_retaining_model()
    assert module._cache is not None, "the table has to be bigger than the cache"

    # Fill: twice as many keys as storage holds, the later with higher scores, so
    # storage ends up with the later half, every bucket full.
    total = 2 * STORAGE_CAPACITY
    for first in range(1, total + 1, CHUNK):
        keys = list(range(first, min(first + CHUNK, total + 1)))
        train_step(module, keys, device, scores=[1000 + k for k in keys])

    # Choose actual backing hits that must be refilled. In particular, a
    # surviving cache copy cannot hide a missing key in storage.
    backing = module._storage._state
    table = backing.key_index_map
    assert (table.bucket_sizes == WIDTH).all()
    candidates = table.keys_.view(torch.int64).reshape(-1, WIDTH).T.flatten()
    cached = module.cache.lookup(candidates, torch.zeros_like(candidates))[1]
    resident = candidates[~cached][:RESIDENT]
    assert resident.numel() == RESIDENT
    tids = torch.zeros_like(resident)
    found = _find_keys(backing, resident, tids, update_scores=False)
    assert found[5].all()
    original_rows = found[7].clone()
    # A negative marker cannot be produced by the DEBUG initializer.
    markers = -(resident.float() + 1)[:, None].expand(-1, DIM).contiguous()
    backing.buffers.store(0, original_rows, markers)
    module.tables.pop_evicted_keys(0)

    new_keys = torch.arange(5 * STORAGE_CAPACITY, 5 * STORAGE_CAPACITY + NEW, device=device)
    keys = torch.cat((resident, new_keys))
    scores = torch.where(keys < 5 * STORAGE_CAPACITY, 1, 10**7)
    offsets = torch.arange(keys.numel() + 1, device=device)
    expected = torch.cat((markers, (new_keys % 100000).float()[:, None].expand(-1, DIM)))
    for step in range(2):
        output = module(keys, offsets, scores=scores)
        torch.testing.assert_close(output, expected)
        output.sum().backward()
        # Verify membership before the next access can reinsert anything.
        found = _find_keys(backing, keys, torch.zeros_like(keys), update_scores=False)
        assert found[5].all()
        torch.testing.assert_close(found[7][:RESIDENT], original_rows)
        torch.testing.assert_close(backing.buffers.load(0, original_rows), markers)
        victims = module.tables.pop_evicted_keys(0)
        assert victims.numel() == (NEW if step == 0 else 0)
        assert not torch.isin(victims, resident).any()


def test_same_batch_storage_and_cache_victims_retained_once():
    device = torch.device("cuda", torch.cuda.current_device())
    capacity = 8192
    module = make_retaining_model(capacity)
    for first in range(1, 2 * capacity + 1, CHUNK):
        keys = list(range(first, first + CHUNK))
        train_step(module, keys, device, scores=keys)
    backing = module._storage._state
    table = backing.key_index_map
    assert (table.bucket_sizes == WIDTH).all()
    # Put residents of every bucket into the cache and make them the lowest
    # scoring storage entries. The next batch evicts from both tiers.
    residents = table.keys_.view(torch.int64).reshape(-1, WIDTH)[:, :16].flatten()
    train_step(module, residents.tolist(), device, scores=[0] * len(residents))
    module._storage.pop_evicted_keys(0)
    tids = torch.zeros_like(residents)
    old_keys = table.keys_.view(torch.int64).clone()
    old_rows = _find_keys(backing, residents, tids, update_scores=False)[7]
    # Cache holds the live values. Mark the old backing rows to detect a
    # cache write landing in a row after storage has reassigned it.
    marker = torch.full((len(residents), DIM), -1.0, device=device)
    backing.buffers.store(0, old_rows, marker)

    keys = list(range(3 * capacity, 3 * capacity + CHUNK))
    train_step(module, keys, device, scores=keys)
    in_storage = _find_keys(backing, residents, tids, update_scores=False)[5]
    in_cache = module._cache.lookup(residents, tids)[1]
    both_evicted = ~in_storage & ~in_cache
    assert both_evicted.any()
    incoming = torch.tensor(keys, device=device)
    _, _, _, _, _, found, _, new_rows = _find_keys(
        backing, incoming, torch.zeros_like(incoming), update_scores=False
    )
    assert found.all()
    reused = old_rows[both_evicted]
    assert torch.isin(reused, new_rows).all()
    torch.testing.assert_close(backing.buffers.load(0, reused), marker[both_evicted])

    # Earlier storage victims may only now be leaving the cache. Neither
    # those nor the victims shared by both tiers may add a second record.
    expected = old_keys[~torch.isin(old_keys, table.keys_.view(torch.int64))]
    assert sum(chunk.numel() for chunk in backing.evicted_key_chunks) == expected.numel()
    torch.testing.assert_close(module._storage.pop_evicted_keys(0), expected.sort().values)
    module.flush()
    assert module._storage.pop_evicted_keys(0).numel() == 0


def _make_backfill_model(
    admit_strategy=None,
    cache_rows=CACHE_ROWS,
    initializer_args=None,
    value_row_mapping=RowMapping.AUTO,
):
    options = DynamicEmbTableOptions(
        dim=DIM,
        value_row_mapping=value_row_mapping,
        max_capacity=STORAGE_CAPACITY,
        init_capacity=STORAGE_CAPACITY,
        bucket_capacity=WIDTH,
        index_type=torch.int64,
        embedding_dtype=torch.float32,
        device_id=torch.cuda.current_device(),
        score_strategy=S.LFU,
        caching=True,
        local_hbm_for_values=cache_rows * 3 * DIM * 4,
        admit_strategy=admit_strategy,
        initializer_args=initializer_args or DynamicEmbInitializerArgs(),
    )
    return BatchedDynamicEmbeddingTablesV2(
        table_options=[options],
        table_names=["t0"],
        feature_table_map=[0],
        pooling_mode=DynamicEmbPoolingMode.NONE,
        optimizer=EmbOptimType.ADAM,
        learning_rate=0.1,
    )


@torch.no_grad()
def test_prefetch_initializes_adam_rows_without_table_state_optimizer(monkeypatch):
    args = DynamicEmbInitializerArgs(mode=DynamicEmbInitializerMode.NORMAL, mean=3, std_dev=0)
    model = _make_backfill_model(initializer_args=args)
    keys = torch.tensor([5, 7, 5], device="cuda")
    offsets = torch.arange(keys.numel() + 1, device=keys.device)
    with monkeypatch.context() as patch:
        patch.delattr(model.cache._state, "optimizer")
        patch.delattr(model.tables._state, "optimizer")
        model.prefetch(keys, offsets)

    output = model(keys, offsets)
    torch.testing.assert_close(output, torch.full_like(output, 3.0))
    tids = torch.zeros_like(keys)
    _, found, slots = model.cache.lookup(keys, tids)
    assert found.all()
    rows = model.cache._state.buffers.load_to_padded(slots, tids, CopyMode.VALUE)
    assert rows.shape[1] == 3 * DIM
    assert torch.count_nonzero(rows[:, DIM:]) == 0


@pytest.mark.parametrize("pdl", ["0", "1"])
def test_fresh_adam_rows_preserve_dirty_victims(monkeypatch, pdl):
    monkeypatch.setenv("DYNAMICEMB_SEQUENCE_PDL", pdl)
    args = DynamicEmbInitializerArgs(mode=DynamicEmbInitializerMode.NORMAL, mean=3, std_dev=0)
    model = _make_backfill_model(cache_rows=2 * WIDTH, initializer_args=args)
    cache = model._cache
    old = torch.arange(8 * WIDTH, device="cuda")
    offsets = torch.arange(WIDTH + 1, device="cuda")
    for chunk in old.split(WIDTH):
        model(chunk, offsets).sum().backward()

    tids = torch.zeros_like(old)
    _, resident, slots = cache.lookup(old, tids)
    keys = old[resident]
    before = cache._state.buffers.load_to_padded(slots[resident], tids[resident], CopyMode.VALUE)
    assert (before[:, DIM:] != 0).any()

    fresh = old[-WIDTH:] + WIDTH
    cache.set_record_cache_metrics(True)
    metrics = cache.cache_metrics
    with torch.no_grad():
        out = model(fresh, offsets)
    assert metrics is cache.cache_metrics
    assert metrics[:3].tolist() == [WIDTH, 0, WIDTH]
    _, found, new_slots = cache.lookup(fresh, tids[:WIDTH])
    assert found.all()
    new = cache._state.buffers.load_to_padded(new_slots, tids[:WIDTH], CopyMode.VALUE)
    torch.testing.assert_close(out, new[:, :DIM], rtol=0, atol=0)
    assert torch.count_nonzero(new[:, DIM:]) == 0
    torch.testing.assert_close(out, torch.full_like(out, 3.0), rtol=0, atol=0)

    evicted = ~cache.lookup(keys, torch.zeros_like(keys))[1]
    assert evicted.any()
    victims = keys[evicted]
    # Standalone lookups update only the first two counts.
    assert metrics[:4].tolist() == [
        keys.numel(), keys.numel() - victims.numel(), WIDTH, victims.numel()
    ]
    victim_tids = torch.zeros_like(victims)
    backing = model._storage._state
    result = _find_keys(backing, victims, victim_tids, update_scores=False)
    assert result[5].all()
    restored = backing.buffers.load_to_padded(result[7], victim_tids, CopyMode.VALUE)
    torch.testing.assert_close(restored, before[evicted], rtol=0, atol=0)


@pytest.mark.parametrize("mapping", [RowMapping.AUTO, RowMapping.INDIRECT])
def test_adam_preserves_storage_hit_and_its_optimizer_state(mapping):
    module = _make_backfill_model(value_row_mapping=mapping)
    storage = module._storage
    backing = storage._state
    table = backing.key_index_map
    candidates = torch.arange(3 * STORAGE_CAPACITY)
    bucket_zero = (murmur3_fmix64(candidates.numpy()) % table.capacity_) < WIDTH
    colliding = candidates[torch.from_numpy(bucket_zero)][: WIDTH + 1].cuda()
    assert len(colliding) == WIDTH + 1
    keys = colliding[:WIDTH]
    tids = torch.zeros_like(keys)
    scores = torch.full_like(keys, 100)
    scores[0] = 1
    width = backing.buffers.value_dim(0)
    values = torch.arange(WIDTH * width, device=keys.device).float().reshape(WIDTH, width)
    storage.insert(keys, tids, values, scores=scores)
    before = backing.buffers.tensor(0).clone()
    original_row = _find_keys(backing, keys[:1], tids[:1], update_scores=False)[7]

    batch = colliding[[0, WIDTH]]
    module.prefetch(batch, torch.arange(3, device=keys.device),
                    frequency_counters=torch.tensor([1, 1000], device=keys.device))
    _, _, _, _, _, found, _, rows = _find_keys(backing, batch, tids[:2], update_scores=False)
    assert found.all()
    torch.testing.assert_close(rows[:1], original_row)
    assert rows[1].item() != original_row.item()
    _, hits, slots = module._cache.lookup(batch, tids[:2])
    assert hits.all()
    cached = module._cache._state.buffers.load_to_padded(slots, tids[:2], CopyMode.VALUE)
    torch.testing.assert_close(cached[0], values[0], rtol=0, atol=0)
    replacement = backing.buffers.load_to_padded(rows[1:], tids[:1], CopyMode.VALUE)
    torch.testing.assert_close(replacement, before[rows[1:]], rtol=0, atol=0)
    module.flush()
    replacement = backing.buffers.load_to_padded(rows[1:], tids[:1], CopyMode.VALUE)
    torch.testing.assert_close(replacement, cached[1:], rtol=0, atol=0)
    assert not torch.equal(cached[0, DIM:], cached[1, DIM:])


class _RecordingCounter(MultiTableKVCounter):
    """A counter subclass must keep its public add/erase hooks under placement."""

    def __init__(self, counters, device):
        super().__init__(counters, device)
        self.increments = []
        self.erased = []

    def add(self, keys, table_ids, frequencies):
        self.increments.append(frequencies.tolist())
        return super().add(keys, table_ids, frequencies)

    def erase(self, keys, table_ids):
        self.erased.append(sorted(keys.tolist()))
        super().erase(keys, table_ids)


class _CountingStrategy(FrequencyAdmissionStrategy):
    @classmethod
    def create_admitter(cls, table_strategies, device):
        counter = _RecordingCounter([s.counter for s in table_strategies], device)
        return MultiTableFrequencyAdmitter(table_strategies[0].threshold, counter)


@pytest.mark.parametrize(
    "admission", ["none", "frequency", "probability", "custom_counter"]
)
def test_readmitted_cache_hit_preserves_value_through_reset(admission, monkeypatch):
    from dynamicemb.lookup import admission as admission_ops

    def unexpected_probe(*args):
        pytest.fail("Built-in admission must not run a second storage probe")

    if admission != "custom_counter":
        monkeypatch.setattr(admission_ops, "_custom_admission", unexpected_probe)
    strategy = None
    frequency = admission in ("frequency", "custom_counter")
    if frequency:
        strategy_cls = (
            _CountingStrategy
            if admission == "custom_counter"
            else FrequencyAdmissionStrategy
        )
        strategy = strategy_cls(
            threshold=3, counter=KVCounter(capacity=1024)
        )
    elif admission == "probability":
        strategy = ProbabilisticAdmissionStrategy(1.0)
    module = _make_backfill_model(strategy)
    keys = torch.tensor([7, 17], dtype=torch.int64, device="cuda")
    offsets = torch.arange(3, dtype=torch.int64, device=keys.device)
    table_ids = torch.zeros_like(keys)

    out = module(keys, offsets, frequency_counters=torch.full_like(keys, 3))
    out.sum().backward()
    _, _, slots = module._cache.lookup(keys, table_ids)
    cached = module._cache._state.buffers.load_to_padded(
        slots, table_ids, CopyMode.VALUE
    )
    assert torch.count_nonzero(cached[:, DIM:]) > 0
    assert module._storage.erase_keys(0, keys) == 2
    module._storage._state.buffers.tensor(0).fill_(-1234)

    with torch.no_grad():
        if frequency:
            # Admission can reject the storage repair while forward still uses
            # the existing cache slot. The two observations then reach 3.
            first = module(keys, offsets, frequency_counters=torch.ones_like(keys))
            torch.testing.assert_close(first, cached[:, :DIM])
            assert not _find_keys(
                module._storage._state, keys, table_ids, update_scores=False
            )[5].any()
        actual = module(keys, offsets, frequency_counters=torch.full_like(keys, 2))
    torch.testing.assert_close(actual, cached[:, :DIM])
    result = _find_keys(module._storage._state, keys, table_ids, update_scores=False)
    assert result[5].all()
    if frequency:
        assert result[6].tolist() == [3, 3]
    if admission == "custom_counter":
        counter = module._admitter.state()
        assert counter.increments == [[3, 3], [1, 1], [2, 2]]
        assert counter.erased == [[7, 17], [7, 17]]
    pending = module._storage._state.buffers.load_to_padded(
        result[7], table_ids, CopyMode.VALUE
    )
    assert (pending == -1234).all()
    module.eval()
    torch.testing.assert_close(module(keys, offsets), cached[:, :DIM])
    module.reset_cache_states()
    assert not module._cache.lookup(keys, table_ids)[1].any()
    torch.testing.assert_close(module(keys, offsets), cached[:, :DIM])
    restored = module._storage._state.buffers.load_to_padded(
        result[7], table_ids, CopyMode.VALUE
    )
    torch.testing.assert_close(restored, cached, rtol=0, atol=0)


def test_load_refreshes_resident_cache_rows_before_reset(tmp_path):
    module = _make_backfill_model()
    # More than one main cache bucket's capacity also exercises overflow slots.
    keys = torch.arange(CACHE_ROWS + 1, device="cuda")
    tids = torch.zeros_like(keys)
    offsets = torch.arange(keys.numel() + 1, device="cuda")
    module(keys, offsets).sum().backward()
    module.dump(str(tmp_path), optim=True)
    row = _find_keys(module._storage._state, keys, tids, update_scores=False)[7]
    buffers = module._storage._state.buffers
    saved = buffers.load_to_padded(row, tids, CopyMode.VALUE)
    module(keys, offsets).sum().backward()
    _, hits, slots = module._cache.lookup(keys, tids)
    assert hits.all()
    cache = module._cache._state.buffers
    assert not torch.equal(cache.load_to_padded(slots, tids, CopyMode.VALUE), saved)
    module.load(str(tmp_path), optim=True)
    torch.testing.assert_close(cache.load_to_padded(slots, tids, CopyMode.VALUE), saved)
    module.reset_cache_states()
    row = _find_keys(module._storage._state, keys, tids, update_scores=False)[7]
    torch.testing.assert_close(buffers.load_to_padded(row, tids, CopyMode.VALUE), saved)


@pytest.mark.parametrize(
    "strategy,ordered",
    [
        (FrequencyAdmissionStrategy, False),
        (_CountingStrategy, False),
        (FrequencyAdmissionStrategy, True),
    ],
)
def test_lfu_insert_inherits_admission_total_without_explicit_frequencies(
    monkeypatch, strategy, ordered
):
    if ordered:
        monkeypatch.setenv("DEMB_DETERMINISM_MODE", "1")
    else:
        monkeypatch.delenv("DEMB_DETERMINISM_MODE", raising=False)
    module = _make_backfill_model(
        strategy(threshold=3, counter=KVCounter(capacity=1024))
    )
    cache, storage = module._cache, module._storage
    keys = torch.tensor([7], device="cuda")
    tids = torch.zeros_like(keys)
    assert not module._admitter.admit(keys, tids, torch.full_like(keys, 2)).item()
    with module.runtime.table_gate():
        for expected_score in (3, 4):
            result = prefetch_inclusive_cache_path(
                EmbeddingBatch(keys, tids), cache, storage, module._admitter,
                PrefetchExecutor(
                    cache._state.buffers, storage._state.buffers, module._initializer, module.optimizer
                ),
                table_score=1,
            )
            cache.decrement_counter(result.cache_slots, tids)
            result = _find_keys(storage._state, keys, tids, update_scores=False)
            assert result[5].item() and result[6].item() == expected_score


def test_flush_after_readmission_waits_for_optimizer_update():
    module = _make_backfill_model()
    keys = torch.tensor([7], dtype=torch.int64, device="cuda")
    offsets = torch.arange(2, dtype=torch.int64, device=keys.device)
    table_ids = torch.zeros_like(keys)
    out = module(keys, offsets)
    loss = out.sum()
    assert module._storage.erase_keys(0, keys) == 1

    forward = torch.cuda.current_stream()
    prefetch = torch.cuda.Stream()
    prefetch.wait_stream(forward)
    # Let readmission and flush start while the optimizer update is pending.
    torch.cuda._sleep(80_000_000)
    loss.backward()
    with torch.cuda.stream(prefetch):
        module.prefetch(keys, offsets, forward_stream=forward)
        module.flush()
    forward.wait_stream(prefetch)
    with torch.no_grad():
        actual = module(keys, offsets)

    result = _find_keys(module._storage._state, keys, table_ids, update_scores=False)
    assert result[5].all()
    restored = module._storage._state.buffers.load_to_padded(
        result[7], table_ids, CopyMode.VALUE
    )
    assert torch.count_nonzero(restored[:, DIM:]) > 0
    torch.testing.assert_close(restored[:, :DIM], actual, rtol=0, atol=0)


@pytest.mark.parametrize("lookup_impl", ["scalar", "sorted"])
@pytest.mark.parametrize("probability", [0.0, 1e-8, 0.125, 1.0])
def test_placement_probability_and_pins(monkeypatch, lookup_impl, probability):
    # Placement keeps the entire warmup batch resident, including overflow.
    monkeypatch.setenv("DYNAMICEMB_CACHE_LOOKUP_IMPL", lookup_impl)
    module = _make_backfill_model()
    keys = torch.arange(1, 2052, dtype=torch.int64, device="cuda")
    offsets = torch.arange(1033, dtype=torch.int64, device=keys.device)
    tids = torch.zeros_like(keys)
    cache = module._cache
    storage = module._storage
    with torch.no_grad():
        module(keys[:1032], offsets)
    assert storage.erase_keys(0, keys[:2]) == 2
    assert cache._state.key_index_map._ovf_counter is not None

    # A small p still has a substantial chance when a key occurred many times.
    increments = (keys % 5 + 1) * (100_000_000 if probability < 1e-7 else 1)
    strategy = ProbabilisticAdmissionStrategy(probability)
    admitter = strategy.create_admitter([strategy], keys.device)
    cache.set_record_cache_metrics(True)
    with torch.random.fork_rng(devices=[keys.device.index]):
        torch.manual_seed(17)
        decisions = admitter.admit(keys, tids, increments)
        torch.manual_seed(17)
        with module.runtime.table_gate():
            result = prefetch_inclusive_cache_path(
                EmbeddingBatch(keys, tids, increments), cache, storage, admitter,
                PrefetchExecutor(
                    cache._state.buffers, storage._state.buffers, module._initializer, module.optimizer
                ),
                table_score=1,
            )
    slots, rejected = result.cache_slots, result.non_admitted_positions
    assert result.prefetched_embs is None
    # Storage consults admission even for the two cache-only keys. Cache
    # hits stay pinned for forward regardless of the admission decision.
    resident = (keys > 2) & (keys <= 1032)
    expected_cache = (keys <= 1032) | decisions
    stored = _find_keys(storage._state, keys, tids, update_scores=False)[5]
    torch.testing.assert_close(stored, resident | decisions)
    torch.testing.assert_close(slots >= 0, expected_cache)
    if rejected is None:
        assert expected_cache.all()
    else:
        torch.testing.assert_close(rejected, torch.where(~expected_cache)[0])
    assert cache.cache_metrics[:3].tolist() == [
        keys.numel(), 1032, expected_cache.sum().item() - 1032
    ]
    table = cache._state.key_index_map
    pins = table._ref_counter
    assert pins.sum() == expected_cache.sum()
    assert pins[table.capacity_ :].sum() > 0
    cache.decrement_counter(slots, tids)
    assert not pins.any()


def test_prefetch_updates_each_original_key_once(monkeypatch):
    monkeypatch.setenv("DYNAMICEMB_CACHE_LOOKUP_IMPL", "sorted")
    module = _make_backfill_model(cache_rows=17 * 1024)
    keys = torch.arange(1, 602, device="cuda")
    resident = keys[keys % 4 != 0]
    with torch.no_grad():
        module(resident, torch.arange(resident.numel() + 1, device=keys.device))
    storage = module._storage

    for size in (1, 31, 32, 33, 225, keys.numel()):
        query = keys[:size]
        tids = torch.zeros_like(query)
        increments = query % 7 + 1
        _, _, _, _, _, hits, before, _ = _find_keys(
            storage._state, query, tids, update_scores=False, compact_missing=False
        )
        expected = torch.where(hits, before.long(), 0) + increments
        offsets = torch.arange(size + 1, device=query.device)
        module.prefetch(query, offsets, frequency_counters=increments)
        module(query, offsets, frequency_counters=increments).sum().backward()
        _, _, _, _, _, found, after, _ = _find_keys(
            storage._state, query, tids, update_scores=False, compact_missing=False
        )
        assert found.all()
        torch.testing.assert_close(after.long(), expected)
        assert not module._cache._state.key_index_map._ref_counter.any()


def test_frequency_admission_in_a_full_counter_bucket(monkeypatch):
    monkeypatch.setenv("DYNAMICEMB_CACHE_LOOKUP_IMPL", "sorted")
    monkeypatch.delenv("DEMB_DETERMINISM_MODE", raising=False)
    strategy = FrequencyAdmissionStrategy(
        threshold=256, counter=KVCounter(capacity=128, bucket_capacity=128)
    )
    module = _make_backfill_model(strategy)
    admitter = module._admitter
    waiting = torch.arange(1, 129, dtype=torch.int64, device="cuda")
    assert not admitter.admit(waiting, torch.zeros_like(waiting), waiting.clone()).any()
    counter = admitter.state().table_
    assert counter.bucket_sizes.tolist() == [128]

    keys = torch.tensor([1000], dtype=torch.int64, device="cuda")
    tids = torch.zeros_like(keys)
    offsets = torch.arange(2, device=keys.device)
    score = ScoreArg(admitter.state().score_name_, policy=ScorePolicy.CONST)
    for increment, accepted in [(1, False), (255, True)]:
        frequencies = torch.full_like(keys, increment)
        module.prefetch(keys, offsets, frequency_counters=frequencies)
        module(keys, offsets, frequency_counters=frequencies).sum().backward()
        result = _find_keys(module._storage._state, keys, tids, update_scores=False)
        assert result[5].item() == accepted
        if accepted:
            assert result[6].item() == 256
        else:
            totals, present, _ = counter.lookup(keys, tids, score)
            assert present.item() and totals.item() == 1

    # The new key evicted the lowest counter, then left on admission.
    removed = torch.tensor([1, 1000], dtype=torch.int64, device="cuda")
    assert not counter.lookup(removed, torch.zeros_like(removed), score)[1].any()
    assert counter.bucket_sizes.tolist() == [127]


def test_placement_obeys_probability_decisions_for_mixed_hits(monkeypatch):
    from dynamicemb.embedding_admission import MultiTableProbabilisticAdmitter

    model = _make_backfill_model(ProbabilisticAdmissionStrategy(0.33))
    model.set_record_cache_metrics(True)
    keys = torch.arange(256, device="cuda")
    tids = torch.zeros_like(keys)
    frequency = keys % 4 + 1
    resident = torch.zeros_like(keys, dtype=torch.bool)
    decisions = torch.zeros_like(resident)
    draw = MultiTableProbabilisticAdmitter.admit

    def record_draw(admitter, unique, table_ids, increments):
        mask = draw(admitter, unique, table_ids, increments)
        # Unique extraction can assign the same random draw to different keys
        # across executions. Compare each key against its own actual decision.
        decisions[unique.long()] = mask
        return mask

    monkeypatch.setattr(MultiTableProbabilisticAdmitter, "admit", record_draw)
    with torch.random.fork_rng(devices=[keys.device.index]):
        for seed, query in [(17, keys[:128]), (31, keys)]:
            torch.manual_seed(seed)
            n = query.numel()
            offsets = torch.arange(n + 1, device=query.device)
            model.prefetch(query, offsets, frequency_counters=frequency[:n])
            state = model.runtime.peek_prefetch()
            rejected = state.placement.non_admitted_positions
            assert rejected is not None and 0 < rejected.numel() < n
            expected = resident[:n] | decisions[:n]
            found = _find_keys(
                model._storage._state, query, tids[:n], update_scores=False
            )[5]
            torch.testing.assert_close(found, expected)
            torch.testing.assert_close(
                state.unique_batch.keys[rejected].sort().values, query[~expected]
            )
            assert (state.placement.slots[rejected] == -1).all()
            assert model._cache.cache_metrics[1].item() == resident[:n].sum().item()
            resident[:n] = expected
            model(query, offsets, frequency_counters=frequency[:n]).sum().backward()
