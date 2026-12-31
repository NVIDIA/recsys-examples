# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0

"""Output gathering and initialization after key placement."""

import pytest
import torch

from dynamicemb import (
    DynamicEmbInitializerArgs,
    DynamicEmbInitializerMode,
    DynamicEmbPoolingMode,
    ProbabilisticAdmissionStrategy,
    RowMapping,
)

from prefetch_helpers import (
    DIM,
    Pooling,
    Score,
    make_model,
    make_cache_model,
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

    def observe(self, *, exchange, initialization):
        assert initialization is not None and exchange.refill.num_reads == 0
        calls.append("padded")
        return submit(self, exchange=exchange, initialization=initialization)

    monkeypatch.setattr(placement.PrefetchExecutor, "submit", observe)
    keys = torch.tensor([8, 9, 8], device="cuda")
    torch.testing.assert_close(model(*batch(keys)), keys.float()[:, None].expand(-1, DIM))
    assert calls == ["padded", 2]


@pytest.mark.parametrize("score", [Score.LFU, Score.PRECISE_CUSTOMIZED])
def test_backward_keeps_locations_without_retaining_forward_inputs(score):
    model = make_model(cache=True, score=score)
    keys = torch.tensor([7, 9, 7], device="cuda")
    scores = keys if score == Score.PRECISE_CUSTOMIZED else None
    model.prefetch(*batch(keys), scores=scores)
    state = model.runtime.peek_prefetch()
    assert state.placement.slot_owner is model.cache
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
@pytest.mark.parametrize("supply_buffer", [False, True])
def test_queued_prefetch_reads_hits_after_previous_backward(supply_buffer):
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
def test_queued_pooled_gather_observes_previous_backward():
    model = make_cache_model(DynamicEmbPoolingMode.SUM)
    keys = torch.tensor([37, 53, 37], device="cuda")
    offsets = keys.new_tensor([0, 3])
    previous = model(keys[:1], keys.new_tensor([0, 1]))
    model.prefetch(keys, offsets)
    previous.sum().backward()
    with torch.no_grad():
        result = model(keys, offsets)
    torch.testing.assert_close(result, torch.full_like(result, 2 * 36.75 + 53))
