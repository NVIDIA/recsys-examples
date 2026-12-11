# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Cache refusal and rollback when a batch exhausts its eligible slots.

The cache has one 1,024-slot main bucket and 3,072 overflow slots. A batch
larger than their combined capacity must raise before forward. The reserve
path undoes the storage inserts and releases cache reservations. The separate path keeps the storage
rows it initialized and skips write-back for a refused entry.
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


def make_model():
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
        pooling_mode=DynamicEmbPoolingMode.NONE,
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
    return model._prefetch_states[-1]


@pytest.mark.parametrize("impl", ["separate", "reserve"])
def test_refused_keys_stop_the_prefetch_and_keep_the_storage(monkeypatch, impl):
    monkeypatch.setenv("DEMB_INCLUSIVE_LOOKUP_IMPL", impl)
    model = make_model()
    # More new keys than the cache's 4096 slots (bucket + overflow), all distinct.
    keys = torch.arange(1, 6001, dtype=torch.int64, device="cuda")
    with pytest.raises(RuntimeError, match="could not place"):
        prefetch(model, keys)
    torch.cuda.synchronize()

    # No pin is left behind.
    counter = model._cache._state.key_index_map._ref_counter
    assert torch.count_nonzero(counter).item() == 0

    table_ids = torch.zeros_like(keys)
    found = model._storage.find(keys, table_ids, copy_mode=CopyMode.EMBEDDING)
    founds, values = found[5], found[7].values
    if impl == "reserve":
        # A refused cache placement undoes this batch's newly installed storage keys.
        assert not founds.any()
        retry = prefetch(model, keys[:128])
        assert (retry.slot_indices >= 0).all()
        return
    # The separate path already installed the initialized storage rows.
    assert bool(founds.all())
    expected = (keys % 100000).float()[:, None].expand(-1, DIM)
    torch.testing.assert_close(values, expected, rtol=0, atol=0)


def test_a_batch_that_fits_is_not_refused():
    model = make_model()
    keys = torch.arange(1, CACHE_ROWS + 1, dtype=torch.int64, device="cuda")
    state = prefetch(model, keys)
    torch.cuda.synchronize()
    assert bool((state.slot_indices >= 0).all())
    counter = model._cache._state.key_index_map._ref_counter
    assert counter.sum().item() == keys.numel()


def test_the_insert_counts_the_keys_it_refuses():
    model = make_model()
    state = model._cache._state
    km = state.key_index_map
    keys = torch.arange(1, 6001, dtype=torch.int64, device="cuda")
    table_ids = torch.zeros_like(keys)
    score = get_insert_score_arg(state, keys.numel(), keys.device, None)
    (
        _,
        num_evicted,
        _,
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

    # Not asked for the count, the insert returns what it always did.
    more = torch.arange(10001, 10011, dtype=torch.int64, device="cuda")
    score = get_insert_score_arg(state, more.numel(), more.device, None)
    result = km.insert_and_evict_with_counter_and_overflow(
        more, torch.zeros_like(more), score
    )
    assert len(result) == 6


def test_reservation_failure_preserves_an_older_batch_pin(monkeypatch):
    from dynamicemb.lookup import inclusive_placement as placement

    monkeypatch.setenv("DEMB_INCLUSIVE_LOOKUP_IMPL", "reserve")
    model = make_model()
    resident = torch.arange(1, 65, device="cuda")
    first = prefetch(model, resident)
    cache_map = model._cache._state.key_index_map
    before = cache_map._ref_counter.clone()
    previous_keys = cache_map.keys_.clone()
    assert before.sum() == resident.numel()
    new_keys = torch.arange(2001, 2065, device="cuda")
    mixed = torch.cat((resident.flip(0), new_keys))

    def fail(*args):
        raise ValueError("initializer failed")

    with monkeypatch.context() as fault:
        fault.setattr(placement, "_initialize_rows", fail)
        with pytest.raises(ValueError, match="initializer failed"):
            prefetch(model, mixed)
    torch.testing.assert_close(cache_map.keys_, previous_keys)
    torch.testing.assert_close(cache_map._ref_counter, before)
    assert not model._storage.find(
        new_keys, torch.zeros_like(new_keys), copy_mode=CopyMode.EMBEDDING
    )[5].any()
    successful = prefetch(model, mixed)
    assert (successful.slot_indices >= 0).all()
    assert cache_map._ref_counter.sum() == first.slot_indices.numel() + mixed.numel()


def test_failed_exchange_restores_dirty_cache_victims(monkeypatch):
    from dynamicemb.lookup import inclusive_placement as placement

    monkeypatch.setenv("DEMB_INCLUSIVE_LOOKUP_IMPL", "reserve")
    model = make_model()
    keys = torch.arange(1, CACHE_ROWS + 1, device="cuda")
    tids = torch.zeros_like(keys)
    offsets = torch.arange(len(keys) + 1, device="cuda")
    model(keys, offsets).sum().backward()
    cache = model._cache
    _, hits, slots = cache.lookup(keys, tids)
    assert hits.all()
    buffers = cache._state.buffers
    previous = buffers.load_to_padded(slots, tids, CopyMode.VALUE)
    incoming = keys + CACHE_ROWS
    # The values brought in by exchange are distinct from the dirty victims.
    model._storage.insert(incoming, tids, torch.zeros_like(previous))
    exchange = placement._exchange_with_storage

    def fail_after_copy(*args, **kwargs):
        exchange(*args, **kwargs)
        raise ValueError("after exchange")

    monkeypatch.setattr(placement, "_exchange_with_storage", fail_after_copy)
    with pytest.raises(ValueError, match="after exchange"):
        prefetch(model, incoming)
    _, hits, restored_slots = cache.lookup(keys, tids)
    assert hits.all()
    torch.testing.assert_close(restored_slots, slots)
    torch.testing.assert_close(buffers.load_to_padded(slots, tids, CopyMode.VALUE), previous)
    assert not cache._state.key_index_map._ref_counter.any()


def test_storage_insertion_is_visible_before_cache_lookup(monkeypatch):
    from dynamicemb.lookup import inclusive_placement as placement
    from dynamicemb.scored_hashtable import ScoreArg
    from dynamicemb_extensions import ScorePolicy

    monkeypatch.setenv("DEMB_INCLUSIVE_LOOKUP_IMPL", "reserve")
    model = make_model()
    table = model._storage._state.key_index_map
    cache_op = placement.cache_lookup_and_insert_and_evict
    checked = []

    def check_storage(
        layout, sizes, overflow_sizes, keys, tids, stored, admitted, sorted_lookup
    ):
        assert not stored.any() and admitted.all()
        score = ScoreArg(name=table.score_names_[0], policy=ScorePolicy.CONST)
        _, present, rows = table.lookup(keys, tids, score)
        assert present.all() and (rows >= 0).all()
        checked.append(len(keys))
        return cache_op(
            layout, sizes, overflow_sizes, keys, tids, stored, admitted, sorted_lookup
        )

    monkeypatch.setattr(placement, "cache_lookup_and_insert_and_evict", check_storage)
    prefetch(model, torch.arange(128, device="cuda"))
    assert checked == [128]


@pytest.mark.parametrize("cache_refuses", [False, True])
def test_failed_placement_restores_early_storage_victims(monkeypatch, cache_refuses):
    from dynamicemb.lookup import inclusive_placement as placement

    monkeypatch.setenv("DEMB_INCLUSIVE_LOOKUP_IMPL", "reserve")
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
    previous = table.table_storage_.clone()
    row_counts = table.row_counters_.clone()
    observed = []
    cache_op = placement.cache_lookup_and_insert_and_evict

    def check_replaced(
        layout, sizes, overflow, keys, tids, stored, admitted, sorted_lookup
    ):
        from dynamicemb.scored_hashtable import ScoreArg
        from dynamicemb_extensions import ScorePolicy

        score = ScoreArg(name=table.score_names_[0], policy=ScorePolicy.CONST)
        _, present, rows = table.lookup(keys, tids, score)
        assert not stored.any() and admitted.all() and present.all()
        # Index replacement is visible but the physical rows still hold the
        # victims' values. New keys here are all beyond the resident range.
        values = backing.buffers.load_to_padded(rows, tids, CopyMode.VALUE)
        assert (values[:, 0] < len(residents)).all()
        observed.append(keys.numel())
        return cache_op(
            layout, sizes, overflow, keys, tids, stored, admitted, sorted_lookup
        )

    def fail_before_write(*args):
        raise MemoryError("injected backing value allocation failure")

    monkeypatch.setattr(placement, "cache_lookup_and_insert_and_evict", check_replaced)
    monkeypatch.setattr(backing.buffers, "store_from_padded", fail_before_write)
    if cache_refuses:
        failure = pytest.raises(RuntimeError, match="could not place")
        count = CACHE_SLOTS + 1
    else:
        failure = pytest.raises(MemoryError, match="backing value allocation")
        count = 128
    with failure:
        prefetch(model, torch.arange(count, device="cuda") + len(residents))
    assert observed and observed[0] > 0
    torch.testing.assert_close(table.table_storage_, previous)
    torch.testing.assert_close(table.row_counters_, row_counts)
    assert not model._cache._state.key_index_map._ref_counter.any()
