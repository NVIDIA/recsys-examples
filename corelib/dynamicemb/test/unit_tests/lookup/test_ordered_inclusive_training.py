# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0
"""Reproduce inclusive placement and optimizer updates from the training API."""

import pytest
import torch

from dynamicemb import (
    DynamicEmbInitializerArgs,
    DynamicEmbInitializerMode,
    DynamicEmbPoolingMode,
    DynamicEmbScoreStrategy as Score,
    DynamicEmbTableOptions,
    EmbOptimType,
    EvictedItemMode,
    FrequencyAdmissionStrategy,
    KVCounter,
    ProbabilisticAdmissionStrategy,
    RowMapping,
)
from dynamicemb.batched_dynamicemb_tables import BatchedDynamicEmbeddingTablesV2
from dynamicemb.lookup import key_placement
from dynamicemb.scored_hashtable import table_partition
from dynamicemb.state.key_index_ops import _find_keys

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
DIM = 8
BLOCKS = (*range(16), 0, 1)


def _evict_frequent(scores, cur_timestamp):
    return -float(scores[1])


def make_model(optimizer, mapping, placement_case):
    strategy = None
    score = Score.LFU
    if placement_case in ("counter", "custom"):
        score = (Score.TIMESTAMP, Score.LFU)
        strategy = FrequencyAdmissionStrategy(
            threshold=2, counter=KVCounter(capacity=2048, bucket_capacity=1024)
        )
    elif placement_case == "probability":
        strategy = ProbabilisticAdmissionStrategy(probability=0.6)
    row_width = DIM * (3 if optimizer == EmbOptimType.ADAM else 1)
    option = DynamicEmbTableOptions(
        dim=DIM,
        max_capacity=8192,
        init_capacity=1024 if mapping == RowMapping.INDIRECT else 8192,
        bucket_capacity=128,
        index_type=torch.int64,
        embedding_dtype=torch.float32,
        device_id=torch.cuda.current_device(),
        local_hbm_for_values=1024 * row_width * 4,
        caching=True,
        admit_strategy=strategy,
        value_row_mapping=mapping,
        score_strategy=score,
        score_function=_evict_frequent if placement_case == "custom" else None,
        evicted_item_mode=EvictedItemMode.RETAIN_KEY,
        initializer_args=DynamicEmbInitializerArgs(
            mode=DynamicEmbInitializerMode.NORMAL, mean=0.0, std_dev=0.1
        ),
    )
    return BatchedDynamicEmbeddingTablesV2(
        table_options=[option],
        table_names=["t"],
        feature_table_map=[0],
        pooling_mode=DynamicEmbPoolingMode.NONE,
        output_dtype=torch.float32,
        optimizer=optimizer,
        learning_rate=0.01,
    )


def snapshot(model):
    cache = model.cache._state.key_index_map
    backing = model.tables._state
    storage = backing.key_index_map
    overflow, _, times = table_partition(
        cache.overflow_table_storage_,
        cache.fileds_type_,
        cache.overflow_bucket_capacity_,
        cache.overflow_num_buckets_,
    )
    assert not cache._ref_counter.any()
    # Compare timestamp ranks and ties, not absolute readings of the device clock.
    cache_times = torch.cat([cache.scores_list[0].flatten(), times.flatten()]).long()
    # Multi-word scores are interleaved per slot.
    scores = storage.gather_score_blocks(
        0, torch.arange(storage.capacity(0), device="cuda")
    )
    state = {
        "cache": cache.keys_,
        "overflow": overflow,
        "recency": cache_times.unique(return_inverse=True)[1],
        "keys": storage.keys_,
        "frequency": scores[:, -1],
        "victims": model.tables.pop_evicted_keys(0),
    }
    if storage.num_scores_ == 2:
        state["timestamp_order"] = scores[:, 0].long().unique(return_inverse=True)[1]
    if storage.use_rows_:
        state["rows"] = storage.rows_
        state["allocated"] = storage.row_counters_
    if model._admission_counter is not None:
        state["counter"] = model._admission_counter.table_.table_storage_
    return {name: value.clone() for name, value in state.items()}


def train(optimizer, mapping, placement_case, pipeline):
    torch.manual_seed(429)
    model = make_model(optimizer, mapping, placement_case)
    forward = torch.cuda.current_stream()
    producer = torch.cuda.Stream() if pipeline else forward
    # Each batch repeats hot keys and most of its new keys. Revisit old batches
    # after cache eviction so that both initialization and refill are exercised.
    batches = []
    for i in BLOCKS:
        block = torch.arange(1536, device="cuda") + 1536 * i
        keys = torch.cat((block, block[:1280], block.new_full((64,), 7)))
        batches.append((keys, torch.arange(keys.numel() + 1, device="cuda")))
    states = []
    for start in range(0, len(batches), 2):
        pair = batches[start : start + 2]
        if pipeline:
            producer.wait_stream(forward)
            with torch.cuda.stream(producer):
                for args in pair:
                    model.prefetch(*args, forward_stream=forward)
            refill_stream = model.runtime.prefetch_streams.refill_stream
            assert model.runtime.table_gate._last_refill_stream is refill_stream
        outputs = []
        for args in pair:
            result = model(*args)
            outputs.append(result.detach().clone())
            result.sum().backward()
        with model.exclusive_access():
            states.append(dict(snapshot(model), outputs=torch.cat(outputs)))
    assert any(s["victims"].numel() for s in states)
    assert any((s["overflow"] >= 0).any() for s in states)
    if mapping == RowMapping.INDIRECT:
        assert model.tables._state.key_map_generation > 0
    # Flushing must copy dirty values without changing the index, even if
    # storage has already evicted some cache residents.
    backing = model.tables._state
    table = backing.key_index_map
    before = table.table_storage_.clone()
    slots = torch.where(table.keys_.flatten() >= 0)[0]
    keys = table.keys_.flatten()[slots]
    cache = model.cache._state
    found = _find_keys(
        cache, keys, torch.zeros_like(keys), update_scores=False, compact_missing=False
    )
    hits, cached = found[5], found[7]
    assert hits.any()
    expected = cache.buffers.load(0, cached[hits])
    model.flush()
    with model.exclusive_access():
        assert torch.equal(before, table.table_storage_)
    rows = table.rows_[slots] if table.use_rows_ else slots
    values = backing.buffers.load(0, rows)
    assert torch.equal(values[hits], expected)
    states[-1]["values"] = values
    return states


@pytest.mark.parametrize("optimizer", [EmbOptimType.SGD, EmbOptimType.ADAM])
@pytest.mark.parametrize("mapping", [RowMapping.SLOT, RowMapping.INDIRECT])
@pytest.mark.parametrize("placement_case", [None, "counter", "custom", "probability"])
@pytest.mark.parametrize("pipeline", [False, True])
def test_ordered_training(monkeypatch, optimizer, mapping, placement_case, pipeline):
    monkeypatch.setenv("DEMB_DETERMINISM_MODE", "1")
    monkeypatch.setenv("DYNAMICEMB_PREFETCH_REFILL_STREAM", "1")
    calls = 0
    native = key_placement.storage_key_placement

    def observe(*args, **kwargs):
        nonlocal calls
        calls += 1
        return native(*args, **kwargs)

    monkeypatch.setattr(key_placement, "storage_key_placement", observe)
    first = train(optimizer, mapping, placement_case, pipeline)
    second = train(optimizer, mapping, placement_case, pipeline)
    assert calls == 2 * len(BLOCKS)
    for step, (expected, actual) in enumerate(zip(first, second)):
        assert actual.keys() == expected.keys()
        for name in expected:
            assert torch.equal(expected[name], actual[name]), (step, name)


def test_queued_rejections_share_rng_order_with_later_fresh_rows(monkeypatch):
    from dynamicemb.lookup import prefetch_executor

    monkeypatch.setenv("DEMB_DETERMINISM_MODE", "1")
    monkeypatch.setenv("DYNAMICEMB_PREFETCH_REFILL_STREAM", "1")
    initialize = prefetch_executor.create_initialized_rows

    def run(delay):
        torch.manual_seed(429)
        model = make_model(EmbOptimType.SGD, RowMapping.SLOT, "counter")
        consumer = torch.cuda.current_stream()
        producer = torch.cuda.Stream()
        keys = torch.tensor([1, 1, 2, 3, 3, 4], device="cuda")
        offsets = torch.arange(4, device="cuda")
        producer.wait_stream(consumer)
        with torch.cuda.stream(producer):
            model.prefetch(keys[:3], offsets, forward_stream=consumer)

            def delayed(*args):
                if delay:
                    torch.cuda._sleep(20_000_000)
                return initialize(*args)

            monkeypatch.setattr(prefetch_executor, "create_initialized_rows", delayed)
            model.prefetch(keys[3:], offsets, forward_stream=consumer)
        if not delay:
            consumer.wait_stream(producer)
        with torch.no_grad():
            result = torch.cat([model(batch, offsets) for batch in keys.chunk(2)])
        with model.exclusive_access():
            return result

    torch.testing.assert_close(run(False), run(True), rtol=0, atol=0)
