# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A key storage evicts for a new key of the same batch still reads its own row.

A prefetch that brings a key from storage into the cache reads the key's row from
storage. Storage is not pinned: when its bucket is full, a new key with a higher
score takes the place of the key with the lowest score, and inherits its row. If
the new keys of a batch are put into storage before the rows of the keys the cache
lacks are read, a key of the batch that storage evicts for one of them is read
back as the new key's value (its embedding and its optimizer state).

Storage here has 512 buckets of 128 slots, and a cache of 4096 slots. Twice as
many keys as storage holds go through it first, in order of their scores, so that
every bucket is full and most keys storage holds are not in the cache. A batch of
keys storage has and the cache lacks, scored lowest, and of new keys scored
highest follows: each new key evicts the lowest of its bucket, which is one of
the first more often than not. Every key has to read its own initial value (the
DEBUG initializer writes ``key % 100000`` in each element, and the learning rate
is 0).
"""

import os
import sys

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
    FrequencyAdmissionStrategy,
    KVCounter,
    ProbabilisticAdmissionStrategy,
    RowMapping,
)
from dynamicemb.batched_dynamicemb_tables import BatchedDynamicEmbeddingTablesV2
from dynamicemb.embedding_admission import MultiTableFrequencyAdmitter, MultiTableKVCounter
from dynamicemb.key_ownership import murmur3_fmix64
from dynamicemb.lookup.inclusive_cache_path import _lookup_and_pin
from dynamicemb.scored_hashtable import ScoreArg, ScorePolicy
from dynamicemb.state.key_index_ops import _find_keys
from dynamicemb.types import CopyMode

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "erase_async"))
from helpers import BUCKET, DIM, build_de_table, train_step  # noqa: E402

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")

S = DynamicEmbScoreStrategy
CACHE_ROWS = 1024  # one bucket of the cache; with its overflow area, 4096 slots
STORAGE_ROWS = 1 << 16
CHUNK = 2048
RESIDENT = 1500  # keys of the batch that storage has and the cache lacks
NEW = 1500  # new keys of the batch


def build():
    return build_de_table(
        torch.cuda.current_device(),
        S.PRECISE_CUSTOMIZED,
        caching=True,
        local_hbm_for_values=CACHE_ROWS * DIM * 4,
        max_capacity=STORAGE_ROWS,
        init_capacity=STORAGE_ROWS,
    )


@pytest.mark.parametrize("impl", ["", "ranked", "sorted", "sorted_thread"])
def test_a_key_storage_evicts_for_a_new_key_of_the_batch_reads_its_own_row(
    impl, monkeypatch
):
    if impl:
        monkeypatch.setenv("DYNAMICEMB_CACHE_EVICT_IMPL", impl)
    device = torch.device("cuda", torch.cuda.current_device())
    module = build()
    assert module._cache is not None, "the table has to be bigger than the cache"

    # Fill: twice as many keys as storage holds, the later with higher scores, so
    # storage ends up with the later half, every bucket full.
    total = 2 * STORAGE_ROWS
    for first in range(1, total + 1, CHUNK):
        keys = list(range(first, min(first + CHUNK, total + 1)))
        train_step(module, keys, device, scores=[1000 + k for k in keys])

    # Keys from the later half that the cache does not hold (it holds the last
    # few thousand of them): storage has them.
    resident = list(
        range(total - STORAGE_ROWS // 2, total - STORAGE_ROWS // 2 + RESIDENT)
    )
    new = list(range(5 * STORAGE_ROWS, 5 * STORAGE_ROWS + NEW))
    batch = resident + new
    scores = [1] * RESIDENT + [10**7] * NEW
    train_step(module, batch, device, scores=scores)

    # Whatever of them storage kept reads right the next time too.
    train_step(module, batch, device, scores=scores)


def test_same_batch_storage_and_cache_victims_retained_once(monkeypatch):
    monkeypatch.setenv("DEMB_INCLUSIVE_LOOKUP_IMPL", "reserve")
    device = torch.device("cuda", torch.cuda.current_device())
    capacity = 8192
    module = build_de_table(
        device.index, S.PRECISE_CUSTOMIZED, caching=True,
        local_hbm_for_values=CACHE_ROWS * DIM * 4, max_capacity=capacity,
        init_capacity=capacity, evicted_item_mode=EvictedItemMode.RETAIN_KEY,
    )
    for first in range(1, 2 * capacity + 1, CHUNK):
        keys = list(range(first, first + CHUNK))
        train_step(module, keys, device, scores=keys)
    backing = module._storage._state
    table = backing.key_index_map
    assert (table.bucket_sizes == BUCKET).all()
    # Put residents of every bucket into the cache and make them the lowest
    # scoring storage entries. The next batch evicts from both tiers.
    residents = table.keys_.view(torch.int64).reshape(-1, BUCKET)[:, :16].flatten()
    train_step(module, residents.tolist(), device, scores=[0] * len(residents))
    module._storage.pop_evicted_keys(0)
    tids = torch.zeros_like(residents)
    old_rows = _find_keys(backing, residents, tids, const_lookup=True)[7]
    # Cache holds the live values. Mark the old backing rows to detect a
    # cache write landing in a row after storage has reassigned it.
    marker = torch.full((len(residents), DIM), -1.0, device=device)
    backing.buffers.store(0, old_rows, marker)

    keys = list(range(3 * capacity, 3 * capacity + CHUNK))
    train_step(module, keys, device, scores=keys)
    in_storage = _find_keys(backing, residents, tids, const_lookup=True)[5]
    in_cache = module._cache.lookup(residents, tids)[1]
    both_evicted = ~in_storage & ~in_cache
    assert both_evicted.any()
    incoming = torch.tensor(keys, device=device)
    _, _, _, _, _, found, _, new_rows = _find_keys(
        backing, incoming, torch.zeros_like(incoming), const_lookup=True
    )
    assert found.all()
    reused = old_rows[both_evicted]
    assert torch.isin(reused, new_rows).all()
    torch.testing.assert_close(backing.buffers.load(0, reused), marker[both_evicted])

    recorded = module._storage.pop_evicted_keys(0)
    assert torch.isin(residents[both_evicted], recorded).all()
    assert recorded.numel() == recorded.unique().numel()


def _make_backfill_model(
    admit_strategy=None,
    cache_rows=CACHE_ROWS,
    initializer_args=None,
    value_row_mapping=RowMapping.AUTO,
):
    options = DynamicEmbTableOptions(
        dim=DIM,
        value_row_mapping=value_row_mapping,
        max_capacity=STORAGE_ROWS,
        init_capacity=STORAGE_ROWS,
        bucket_capacity=BUCKET,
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


@pytest.mark.parametrize("pdl", ["0", "1"])
@pytest.mark.parametrize("inplace", [False, True])
def test_fresh_adam_rows_preserve_dirty_victims(monkeypatch, pdl, inplace):
    monkeypatch.setenv("DEMB_INCLUSIVE_LOOKUP_IMPL", "reserve")
    monkeypatch.setenv("DYNAMICEMB_SEQUENCE_PDL", pdl)
    monkeypatch.setenv("DYNAMICEMB_INPLACE_FRESH", str(int(inplace)))
    args = DynamicEmbInitializerArgs(mode=DynamicEmbInitializerMode.NORMAL, mean=3, std_dev=0)
    model = _make_backfill_model(cache_rows=2 * BUCKET, initializer_args=args)
    if inplace:
        from dynamicemb.initializer import NormalInitializer
        from dynamicemb.lookup import inclusive_placement

        direct = NormalInitializer.initialize_cache_rows

        def delayed_direct(*args):
            torch.cuda._sleep(2_000_000)
            return direct(*args)

        monkeypatch.setattr(NormalInitializer, "initialize_cache_rows", delayed_direct)

        def unexpected_padded(*args):
            pytest.fail("padded initialization on the direct path")

        monkeypatch.setattr(inclusive_placement, "_initialize_rows", unexpected_padded)
    cache = model._cache
    old = torch.arange(8 * BUCKET, device="cuda")
    offsets = torch.arange(BUCKET + 1, device="cuda")
    for batch in old.split(BUCKET):
        model(batch, offsets).sum().backward()

    tids = torch.zeros_like(old)
    _, resident, slots = cache.lookup(old, tids)
    keys = old[resident]
    before = cache._state.buffers.load_to_padded(slots[resident], tids[resident], CopyMode.VALUE)
    assert (before[:, DIM:] != 0).any()

    fresh = old[-BUCKET:] + BUCKET
    with torch.no_grad():
        out = model(fresh, offsets)
    _, found, new_slots = cache.lookup(fresh, tids[:BUCKET])
    assert found.all()
    new = cache._state.buffers.load_to_padded(new_slots, tids[:BUCKET], CopyMode.VALUE)
    torch.testing.assert_close(out, new[:, :DIM], rtol=0, atol=0)
    assert torch.count_nonzero(new[:, DIM:]) == 0
    torch.testing.assert_close(out, torch.full_like(out, 3.0), rtol=0, atol=0)

    evicted = ~cache.lookup(keys, torch.zeros_like(keys))[1]
    assert evicted.any()
    victims = keys[evicted]
    victim_tids = torch.zeros_like(victims)
    backing = model._storage._state
    result = _find_keys(backing, victims, victim_tids, const_lookup=True)
    assert result[5].all()
    restored = backing.buffers.load_to_padded(result[7], victim_tids, CopyMode.VALUE)
    torch.testing.assert_close(restored, before[evicted], rtol=0, atol=0)


@pytest.mark.parametrize("mapping", [RowMapping.AUTO, RowMapping.INDIRECT])
def test_adam_preserves_storage_hit_and_its_optimizer_state(monkeypatch, mapping):
    monkeypatch.setenv("DEMB_INCLUSIVE_LOOKUP_IMPL", "reserve")
    module = _make_backfill_model(value_row_mapping=mapping)
    storage = module._storage
    backing = storage._state
    table = backing.key_index_map
    candidates = torch.arange(3 * STORAGE_ROWS)
    bucket_zero = (murmur3_fmix64(candidates.numpy()) % table.capacity_) < BUCKET
    colliding = candidates[torch.from_numpy(bucket_zero)][: BUCKET + 1].cuda()
    assert len(colliding) == BUCKET + 1
    keys = colliding[:BUCKET]
    tids = torch.zeros_like(keys)
    scores = torch.full_like(keys, 100)
    scores[0] = 1
    width = backing.buffers.value_dim(0)
    values = torch.arange(BUCKET * width, device=keys.device).float().reshape(BUCKET, width)
    storage.insert(keys, tids, values, scores=scores)
    before = backing.buffers.tensor(0).clone()
    original_row = _find_keys(backing, keys[:1], tids[:1], const_lookup=True)[7]

    batch = colliding[[0, BUCKET]]
    module.prefetch(batch, torch.arange(3, device=keys.device),
                    frequency_counters=torch.tensor([1, 1000], device=keys.device))
    _, _, _, _, _, found, _, rows = _find_keys(backing, batch, tids[:2], const_lookup=True)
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
    from dynamicemb.lookup import inclusive_placement

    def unexpected_probe(*args):
        pytest.fail("Built-in admission must not run a second storage probe")

    monkeypatch.setenv("DEMB_INCLUSIVE_LOOKUP_IMPL", "reserve")
    if admission != "custom_counter":
        monkeypatch.setattr(inclusive_placement, "_custom_admission", unexpected_probe)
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
                module._storage._state, keys, table_ids, const_lookup=True
            )[5].any()
        actual = module(keys, offsets, frequency_counters=torch.full_like(keys, 2))
    torch.testing.assert_close(actual, cached[:, :DIM])
    result = _find_keys(module._storage._state, keys, table_ids, const_lookup=True)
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


def test_load_refreshes_resident_cache_rows_before_reset(tmp_path, monkeypatch):
    monkeypatch.setenv("DEMB_INCLUSIVE_LOOKUP_IMPL", "reserve")
    module = _make_backfill_model()
    # More than one main cache bucket's capacity also exercises overflow slots.
    keys = torch.arange(CACHE_ROWS + 1, device="cuda")
    tids = torch.zeros_like(keys)
    offsets = torch.arange(keys.numel() + 1, device="cuda")
    module(keys, offsets).sum().backward()
    module.dump(str(tmp_path), optim=True)
    row = _find_keys(module._storage._state, keys, tids, const_lookup=True)[7]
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
    row = _find_keys(module._storage._state, keys, tids, const_lookup=True)[7]
    torch.testing.assert_close(buffers.load_to_padded(row, tids, CopyMode.VALUE), saved)


@pytest.mark.parametrize(
    "impl,strategy",
    [
        ("reserve", FrequencyAdmissionStrategy),
        ("reserve", _CountingStrategy),
        ("separate", FrequencyAdmissionStrategy),
        ("fused", FrequencyAdmissionStrategy),
        ("prefetch", FrequencyAdmissionStrategy),
        ("deterministic", FrequencyAdmissionStrategy),
    ],
)
def test_lfu_insert_inherits_admission_total_without_explicit_frequencies(
    monkeypatch, impl, strategy
):
    from dynamicemb.batched_dynamicemb_function import _padded_buffer_view
    from dynamicemb.lookup.batch import EmbeddingBatch
    from dynamicemb.lookup.inclusive_cache_path import prefetch_inclusive_cache_path

    if impl == "deterministic":
        monkeypatch.setenv("DEMB_DETERMINISM_MODE", "1")
    else:
        monkeypatch.delenv("DEMB_DETERMINISM_MODE", raising=False)
    monkeypatch.setenv(
        "DEMB_INCLUSIVE_LOOKUP_IMPL", "separate" if impl == "deterministic" else impl
    )
    module = _make_backfill_model(
        strategy(threshold=3, counter=KVCounter(capacity=1024))
    )
    cache, storage = module._cache, module._storage
    cache.training = storage.training = True
    keys = torch.tensor([7], device="cuda")
    tids = torch.zeros_like(keys)
    assert not module._admitter.admit(keys, tids, torch.full_like(keys, 2)).item()
    with module._table_gate():
        for expected_score in (3, 4):
            slots, _ = prefetch_inclusive_cache_path(
                cache, storage, EmbeddingBatch(keys, tids), _padded_buffer_view(storage),
                storage.embedding_dtype(), module._initializer, module._admitter,
                exclusive_unique=True,
            )
            cache.decrement_counter(slots, tids)
            result = _find_keys(storage._state, keys, tids, const_lookup=True)
            assert result[5].item() and result[6].item() == expected_score


def test_flush_after_readmission_waits_for_optimizer_update(monkeypatch):
    monkeypatch.setenv("DEMB_INCLUSIVE_LOOKUP_IMPL", "reserve")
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

    result = _find_keys(module._storage._state, keys, table_ids, const_lookup=True)
    assert result[5].all()
    restored = module._storage._state.buffers.load_to_padded(
        result[7], table_ids, CopyMode.VALUE
    )
    assert torch.count_nonzero(restored[:, DIM:]) > 0
    torch.testing.assert_close(restored[:, :DIM], actual, rtol=0, atol=0)


@pytest.mark.parametrize(
    "inclusive_impl,lookup_impl",
    [("fused", "scalar"), ("fused", "sorted"), ("prefetch", "sorted")],
)
@pytest.mark.parametrize("probability", [0.0, 1e-8, 0.125, 1.0])
def test_fused_lookup_matches_separate_probability_and_pins(
    monkeypatch, inclusive_impl, lookup_impl, probability
):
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
    cache.training = storage.training = True

    # A small p still has a substantial chance when a key occurred many times.
    increments = (keys % 5 + 1) * (100_000_000 if probability < 1e-7 else 1)
    strategy = ProbabilisticAdmissionStrategy(probability)
    admitter = strategy.create_admitter([strategy], keys.device)
    cache.set_record_cache_metrics(True)
    with torch.random.fork_rng(devices=[keys.device.index]):
        monkeypatch.setenv("DEMB_INCLUSIVE_LOOKUP_IMPL", "separate")
        torch.manual_seed(17)
        expected = _lookup_and_pin(
            cache, storage, keys, tids, increments, increments, admitter
        )
        counter = cache._state.key_index_map._ref_counter
        expected_pins = counter.clone()
        assert expected_pins[cache._state.key_index_map.capacity_ :].sum() > 0
        cache.decrement_counter(expected[3], tids)

        monkeypatch.setenv("DEMB_INCLUSIVE_LOOKUP_IMPL", inclusive_impl)
        torch.manual_seed(17)
        actual = _lookup_and_pin(
            cache, storage, keys, tids, increments, increments, admitter
        )
        for fused_value, separate_value in zip(actual, expected):
            torch.testing.assert_close(fused_value, separate_value, rtol=0, atol=0)
        torch.testing.assert_close(counter, expected_pins)
        assert cache.cache_metrics[1] == actual[2].sum()
        cache.decrement_counter(actual[3], tids)


@pytest.mark.parametrize("schedule", ["striped", "short_first"])
def test_prefetch_storage_schedule_updates_each_original_key_once(monkeypatch, schedule):
    # Short cache chunks span several blocks, and the last storage task is partial.
    module = _make_backfill_model(cache_rows=17 * 1024)
    keys = torch.arange(1, 602, device="cuda")
    resident = keys[keys % 4 != 0]
    with torch.no_grad():
        module(resident, torch.arange(resident.numel() + 1, device=keys.device))
    cache, storage = module._cache, module._storage
    cache.training = storage.training = True
    monkeypatch.setenv("DYNAMICEMB_CACHE_LOOKUP_IMPL", "sorted")
    monkeypatch.setenv("DEMB_INCLUSIVE_LOOKUP_IMPL", "prefetch")
    monkeypatch.setenv("DEMB_PREFETCH_STORAGE_SCHEDULE", schedule)

    for size in (1, 31, 32, 33, 225, keys.numel()):
        query = keys[:size]
        tids = torch.zeros_like(query)
        increments = query % 7 + 1
        _, _, _, _, _, hits, before, rows = _find_keys(
            storage._state, query, tids, const_lookup=True, compact_missing=False
        )
        actual_hits, actual_rows, cache_hits, slots, _, _ = _lookup_and_pin(
            cache, storage, query, tids, increments, increments, None
        )
        torch.testing.assert_close(actual_hits, query % 4 != 0)
        torch.testing.assert_close(actual_rows, rows)
        torch.testing.assert_close(cache_hits, hits)
        cache.decrement_counter(slots, tids)
        after = _find_keys(
            storage._state, query, tids, const_lookup=True, compact_missing=False
        )[6]
        torch.testing.assert_close(
            after.long()[hits], before.long()[hits] + increments[hits]
        )


@pytest.mark.parametrize("inclusive_impl", ["fused", "prefetch"])
def test_fused_frequency_admission_in_a_full_counter_bucket(monkeypatch, inclusive_impl):
    monkeypatch.setenv("DEMB_INCLUSIVE_LOOKUP_IMPL", inclusive_impl)
    monkeypatch.setenv("DYNAMICEMB_CACHE_LOOKUP_IMPL", "sorted")
    monkeypatch.delenv("DEMB_DETERMINISM_MODE", raising=False)
    strategy = FrequencyAdmissionStrategy(
        threshold=256, counter=KVCounter(capacity=128, bucket_capacity=128)
    )
    module = _make_backfill_model(strategy)
    module._cache.training = module._storage.training = True
    admitter = module._admitter
    waiting = torch.arange(1, 129, dtype=torch.int64, device="cuda")
    assert not admitter.admit(waiting, torch.zeros_like(waiting), waiting.clone()).any()
    counter = admitter.state().table_
    assert counter.bucket_sizes.tolist() == [128]

    keys = torch.tensor([1000], dtype=torch.int64, device="cuda")
    tids = torch.zeros_like(keys)
    for increment, total, accepted in [(1, 1, False), (255, 256, True)]:
        frequencies = torch.full_like(keys, increment)
        *_, admitted, scores = _lookup_and_pin(
            module._cache,
            module._storage,
            keys,
            tids,
            frequencies,
            frequencies,
            admitter,
        )
        assert admitted.tolist() == [accepted]
        assert scores.tolist() == [total]

    # The new key evicted the lowest counter, then left on admission.
    score = ScoreArg(admitter.state().score_name_, policy=ScorePolicy.CONST)
    removed = torch.tensor([1, 1000], dtype=torch.int64, device="cuda")
    assert not counter.lookup(removed, torch.zeros_like(removed), score)[1].any()
    assert counter.bucket_sizes.tolist() == [127]


@pytest.mark.parametrize("impl", ["reserve", "separate"])
def test_placement_obeys_probability_decisions_for_mixed_hits(monkeypatch, impl):
    from dynamicemb.embedding_admission import MultiTableProbabilisticAdmitter

    monkeypatch.setenv("DEMB_INCLUSIVE_LOOKUP_IMPL", impl)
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
            state = model._prefetch_states[-1]
            rejected = state.placement.non_admitted_positions
            assert rejected is not None and 0 < rejected.numel() < n
            expected = resident[:n] | decisions[:n]
            found = _find_keys(
                model._storage._state, query, tids[:n], const_lookup=True
            )[5]
            torch.testing.assert_close(found, expected)
            torch.testing.assert_close(
                state.unique_batch.keys[rejected].sort().values, query[~expected]
            )
            assert (state.placement.slots[rejected] == -1).all()
            assert model._cache.cache_metrics[1].item() == resident[:n].sum().item()
            resident[:n] = expected
            model(query, offsets, frequency_counters=frequency[:n]).sum().backward()
