# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Forward pins live until backward, or only until a no-grad forward returns.

Covers every storage layout a training forward can run on:

* ``hbm``    -- values all in HBM (HBM_DIRECT): slots are pinned in the storage.
* ``cache``  -- HBM cache over a host storage (CACHE): slots are pinned in the cache.
* ``hybrid`` -- HBM tier + host tier (DEFAULT): pins no slot.
* ``host``   -- host-only storage (DEFAULT): pins no slot, has no ref counter.

and a key that admission rejects (slot -1, nothing pinned).
"""

import pytest
import torch
from dynamicemb import (
    DynamicEmbInitializerArgs,
    DynamicEmbInitializerMode,
    DynamicEmbPoolingMode,
    DynamicEmbScoreStrategy,
    DynamicEmbTableOptions,
    EmbOptimType,
)
from dynamicemb.batched_dynamicemb_tables import BatchedDynamicEmbeddingTablesV2

from runtime_helpers import DIM, ALL_LAYOUTS, PINNING_LAYOUTS, make_model, batch, pins, check_values

POOLINGS = [DynamicEmbPoolingMode.NONE, DynamicEmbPoolingMode.SUM]


def no_grad_forward(model, keys, offsets, pooling):
    with torch.no_grad():
        output = model(keys, offsets)
    assert not output.requires_grad
    check_values(output, keys, pooling)


@pytest.mark.parametrize("pooling", POOLINGS)
@pytest.mark.parametrize("layout", ALL_LAYOUTS)
@pytest.mark.parametrize("admit", [False, True])
def test_no_grad_forward_releases_slot_pins(pooling, layout, admit):
    model, counter = make_model(pooling, layout, admit)
    for iteration in range(8):
        keys, offsets = batch(iteration)
        no_grad_forward(model, keys, offsets, pooling)
        if counter is not None:
            assert torch.count_nonzero(counter).item() == 0
    if admit:
        # Second sight of every key: admitted now, so slots are taken and must be
        # released all the same.
        for iteration in range(8):
            keys, offsets = batch(iteration)
            no_grad_forward(model, keys, offsets, pooling)
            if counter is not None:
                assert torch.count_nonzero(counter).item() == 0


@pytest.mark.parametrize("pooling", POOLINGS)
@pytest.mark.parametrize("layout", ALL_LAYOUTS)
def test_grad_forward_keeps_pins_until_backward(pooling, layout):
    model, counter = make_model(pooling, layout)
    keys, offsets = batch(0)
    output = model(keys, offsets)
    assert output.requires_grad
    check_values(output, keys, pooling)
    if counter is not None:
        assert pins(counter) > 0
    output.backward(torch.zeros_like(output))
    if counter is not None:
        assert torch.count_nonzero(counter).item() == 0
    no_grad_forward(model, keys, offsets, pooling)
    if counter is not None:
        assert torch.count_nonzero(counter).item() == 0


@pytest.mark.parametrize("pooling", POOLINGS)
@pytest.mark.parametrize("layout", PINNING_LAYOUTS)
def test_admission_grad_forward_pins_only_admitted_keys(pooling, layout):
    model, counter = make_model(pooling, layout, admit=True)
    keys, offsets = batch(0)
    # First sight: every key is rejected (slot -1). Nothing is pinned, and backward
    # has nothing to release.
    model.prefetch(keys, offsets)
    placement = model.runtime.peek_prefetch().placement
    assert placement.non_admitted_positions is not None
    output = model(keys, offsets)
    assert output.grad_fn.placement.non_admitted_positions is None
    assert output.grad_fn.placement.slots is placement.slots
    check_values(output, keys, pooling)
    assert pins(counter) == 0
    output.backward(torch.zeros_like(output))
    assert pins(counter) == 0
    # Second sight: admitted, pinned until backward.
    output = model(keys, offsets)
    check_values(output, keys, pooling)
    assert pins(counter) > 0
    output.backward(torch.zeros_like(output))
    assert torch.count_nonzero(counter).item() == 0


@pytest.mark.parametrize("pooling", POOLINGS)
@pytest.mark.parametrize("layout", PINNING_LAYOUTS)
@pytest.mark.parametrize("admit", [False, True])
@pytest.mark.parametrize("grad_first", [False, True])
def test_prefetch_fifo_and_pin_lifetime(pooling, layout, admit, grad_first):
    """Forward consumes batches in order. Only the grad batch stays pinned until backward."""
    model, counter = make_model(pooling, layout, admit)
    runtime = model.runtime
    batches = [batch(0), batch(1)]
    if admit:
        for keys, offsets in batches:  # first sight: rejected; admitted from now on
            no_grad_forward(model, keys, offsets, pooling)

    def forward(inputs, *, grad_enabled):
        keys, offsets = inputs
        with torch.set_grad_enabled(grad_enabled):
            output = model(keys, offsets)
        assert output.requires_grad == grad_enabled
        check_values(output, keys, pooling)
        return output

    model.prefetch(*batches[0])
    first = runtime.peek_prefetch()
    assert first is not None
    assert (runtime.num_queued_batches, runtime.num_active_batches) == (1, 0)
    one_batch = pins(counter)
    assert one_batch > 0

    model.prefetch(*batches[1])
    assert runtime.peek_prefetch() is first
    assert (runtime.num_queued_batches, runtime.num_active_batches) == (2, 0)
    # The batches share no key, so their pins add up.
    assert pins(counter) == 2 * one_batch

    first_output = forward(batches[0], grad_enabled=grad_first)
    second = runtime.peek_prefetch()
    assert second is not None and second is not first
    assert (runtime.num_queued_batches, runtime.num_active_batches) == (1, int(grad_first))
    assert pins(counter) == (2 if grad_first else 1) * one_batch

    second_output = forward(batches[1], grad_enabled=not grad_first)
    assert runtime.peek_prefetch() is None
    assert (runtime.num_queued_batches, runtime.num_active_batches) == (0, 1)
    assert pins(counter) == one_batch

    grad_output = first_output if grad_first else second_output
    grad_output.backward(torch.zeros_like(grad_output))
    assert (runtime.num_queued_batches, runtime.num_active_batches) == (0, 0)
    assert torch.count_nonzero(counter).item() == 0


@pytest.mark.parametrize("grad_first", [False, True])
@pytest.mark.parametrize("pooling", POOLINGS)
def test_no_grad_release_after_rehash_by_a_later_prefetch(
    grad_first, pooling, monkeypatch
):
    """The second batch's prefetch expands the tables (a rehash), which moves the
    first batch's keys to other slots. Whichever batch runs under no_grad gives
    its pins back at the slots its keys hold now: no counter goes below 0, the
    other batch keeps its pins, and every counter is 0 after its backward."""
    assert torch.cuda.is_available()
    names = ["t0", "t1"]
    options = [
        DynamicEmbTableOptions(
            dim=DIM,
            initializer_args=DynamicEmbInitializerArgs(mode=DynamicEmbInitializerMode.DEBUG),
            init_capacity=1024,
            max_capacity=16384,
            index_type=torch.int64,
            embedding_dtype=torch.float32,
            device_id=torch.cuda.current_device(),
            score_strategy=DynamicEmbScoreStrategy.TIMESTAMP,
            # The tables fit in HBM: the prefetch counts keys at their slots.
            local_hbm_for_values=1024**3,
            caching=False,
        )
        for _ in names
    ]
    model = BatchedDynamicEmbeddingTablesV2(
        table_options=options,
        table_names=names,
        feature_table_map=[0, 1],
        pooling_mode=pooling,
        optimizer=EmbOptimType.SGD,
        learning_rate=0.3,
    )

    # A rehash replaces the key map, and its ref counter with it: read both afresh.
    def capacity(table_id):
        return model.tables.key_index_map.capacity(table_id)

    def counter():
        return model.tables.key_index_map._ref_counter

    def make_batch(keys):
        # One key per sample, the same keys for both features.
        indices = torch.tensor(keys * 2, dtype=torch.int64, device="cuda")
        return indices, torch.arange(len(indices) + 1, dtype=torch.int64, device="cuda")

    # A table of 1024 slots holds 512 keys. The first batch's 256 keys fit; with the
    # second's, each table holds 640, so the second prefetch expands both tables.
    first_keys, second_keys = list(range(256)), list(range(128, 640))
    batches = [make_batch(first_keys), make_batch(second_keys)]
    counts = [len(names) * len(first_keys), len(names) * len(second_keys)]

    model.prefetch(*batches[0])
    first = model.runtime.peek_prefetch()
    old_slots = first.placement.slots.clone()
    old_rows = first.placement.value_rows.clone()
    capacities = [capacity(t) for t in range(len(names))]
    model.prefetch(*batches[1])
    assert all(
        capacity(t) > capacities[t] for t in range(len(names))
    ), "the second prefetch did not expand every table"
    assert pins(counter()) == sum(counts)

    from dynamicemb.state.key_index_ops import _find_keys

    *_, rows, slots = _find_keys(
        model.tables._state, first.unique_batch.keys, first.unique_batch.tids,
        update_scores=False, return_slots=True, compact_missing=False,
    )
    assert (old_slots != slots).any()
    torch.testing.assert_close(rows, old_rows)

    def unexpected_compaction(*args, **kwargs):
        pytest.fail("Refreshing pinned slots must not read a missing-key count")

    monkeypatch.setattr(
        "dynamicemb.state.key_index_ops.flagged_compact", unexpected_compaction
    )
    outputs = []
    for no_grad in [not grad_first, grad_first]:
        with torch.set_grad_enabled(not no_grad):
            inputs = batches[len(outputs)]
            output = model(*inputs)
            expected = inputs[0].float()[:, None].expand(-1, DIM)
            if pooling == DynamicEmbPoolingMode.SUM:
                expected = torch.cat(expected.chunk(2), dim=1)
            torch.testing.assert_close(output, expected)
            outputs.append(output)
        assert (counter() >= 0).all(), "a ref counter went below 0"
    # Only the no-grad batch gave its pins back.
    assert pins(counter()) == counts[0 if grad_first else 1]
    grad_output = outputs[0 if grad_first else 1]
    grad_output.sum().backward()
    assert (counter() == 0).all(), "a ref counter is not 0 after the backward"
