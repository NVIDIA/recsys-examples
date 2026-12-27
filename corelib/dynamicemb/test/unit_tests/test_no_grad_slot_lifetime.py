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

from pathlib import Path

import pytest
import torch
from dynamicemb import (
    DynamicEmbExclusiveAccess,
    DynamicEmbInitializerArgs,
    DynamicEmbInitializerMode,
    DynamicEmbPoolingMode,
    DynamicEmbScoreStrategy,
    DynamicEmbTableOptions,
    EmbOptimType,
    RowMapping,
)
from dynamicemb.batched_dynamicemb_tables import BatchedDynamicEmbeddingTablesV2
from dynamicemb.embedding_admission import FrequencyAdmissionStrategy, KVCounter

DIM = 8
CAPACITY = 4096
# Bytes of one table's values (SGD keeps no optimizer state).
TABLE_BYTES = CAPACITY * DIM * 4
POOLINGS = [DynamicEmbPoolingMode.NONE, DynamicEmbPoolingMode.SUM]
# Layouts whose slots are pinned, and so have a ref counter to look at.
PINNING_LAYOUTS = ["hbm", "cache"]
ALL_LAYOUTS = ["hbm", "cache", "hybrid", "host"]


def make_model(
    pooling,
    layout,
    admit=False,
    optim=EmbOptimType.SGD,
    score_strategy=DynamicEmbScoreStrategy.TIMESTAMP,
):
    assert torch.cuda.is_available()
    caching = layout == "cache"
    # Each table's HBM budget against its bytes picks the layout.
    local_hbm = {
        "hbm": 1024**3,
        "cache": 1024 * DIM * 4,  # a cache smaller than the working set
        "hybrid": TABLE_BYTES // 2,  # half of the table in HBM
        "host": 0,
    }[layout]
    options = [
        DynamicEmbTableOptions(
            dim=DIM,
            max_capacity=CAPACITY,
            init_capacity=CAPACITY,
            bucket_capacity=128,
            device_id=torch.cuda.current_device(),
            index_type=torch.int64,
            embedding_dtype=torch.float32,
            local_hbm_for_values=local_hbm,
            caching=caching,
            score_strategy=score_strategy,
            initializer_args=DynamicEmbInitializerArgs(
                mode=DynamicEmbInitializerMode.DEBUG
            ),
            # A key is rejected the first time it is seen and admitted the second.
            admit_strategy=FrequencyAdmissionStrategy(
                threshold=2, counter=KVCounter(CAPACITY)
            )
            if admit
            else None,
        )
        for _ in range(2)
    ]
    model = BatchedDynamicEmbeddingTablesV2(
        table_options=options,
        table_names=["t0", "t1"],
        feature_table_map=[0, 1],
        output_dtype=torch.float32,
        pooling_mode=pooling,
        optimizer=optim,
        learning_rate=0.25,
    )
    assert model.training
    assert (model._cache is not None) == caching
    if layout in PINNING_LAYOUTS:
        owner = model._cache if caching else model._storage
        return model, owner._state.key_index_map._ref_counter
    return model, None


def batch(iteration):
    keys = torch.cat(
        [torch.arange(16) + 16 * iteration, torch.arange(16) + 10000 + 16 * iteration]
    ).cuda()
    offsets = torch.arange(0, 33, 8, dtype=torch.int64, device="cuda")
    return keys, offsets


def check_values(output, keys, pooling):
    # DEBUG initializer: a row holds its key, also for a key admission rejects.
    values = (keys % 100000).float()
    if pooling == DynamicEmbPoolingMode.NONE:
        expected = values[:, None].expand(-1, DIM)
    else:
        expected = values.reshape(2, 2, DIM).sum(-1).T.repeat_interleave(DIM, dim=1)
    torch.testing.assert_close(output, expected, rtol=0, atol=0)


def pins(counter):
    return counter.sum().item()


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
def test_no_grad_release_leaves_other_batch_pinned(pooling, layout, admit, grad_first):
    """Two batches in flight: releasing one must leave the other's pins alone."""
    model, counter = make_model(pooling, layout, admit)
    batches = [batch(0), batch(1)]
    if admit:
        for keys, offsets in batches:  # first sight: rejected; admitted from now on
            no_grad_forward(model, keys, offsets, pooling)

    model.prefetch(*batches[0])
    one_batch = pins(counter)
    assert one_batch > 0
    model.prefetch(*batches[1])
    # The batches share no key, so their pins add up.
    assert pins(counter) == 2 * one_batch

    # Forwards pop the prefetched batches in order.
    modes = [not grad_first, grad_first]  # True: under no_grad
    outputs = []
    for (keys, offsets), no_grad in zip(batches, modes):
        with torch.set_grad_enabled(not no_grad):
            output = model(keys, offsets)
        assert output.requires_grad != no_grad
        check_values(output, keys, pooling)
        outputs.append(output)

    # Only the no-grad batch gave its pins back; the grad one waits for backward.
    assert pins(counter) == one_batch
    grad_output = outputs[1 if not grad_first else 0]
    grad_output.backward(torch.zeros_like(grad_output))
    assert torch.count_nonzero(counter).item() == 0


@pytest.mark.parametrize("grad_first", [False, True])
@pytest.mark.parametrize("pooling", POOLINGS)
@pytest.mark.parametrize("mapping", [RowMapping.AUTO, RowMapping.INDIRECT])
def test_no_grad_release_after_rehash_by_a_later_prefetch(grad_first, pooling, mapping):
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
            value_row_mapping=mapping,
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


@pytest.mark.parametrize("layout", ALL_LAYOUTS)
@pytest.mark.parametrize("optim", [EmbOptimType.SGD, EmbOptimType.ADAM])
def test_single_backward_and_exclusive_access(layout, optim):
    model, counter = make_model(DynamicEmbPoolingMode.NONE, layout, optim=optim)
    inputs = batch(0)
    model.prefetch(*inputs)
    state = model.runtime.peek_prefetch()
    assert state.unique_batch.tids is not None
    assert (state.placement is not None) == (layout in PINNING_LAYOUTS)
    with pytest.raises(RuntimeError, match="forward"):
        with model.exclusive_access():
            pytest.fail("exclusive entry should have failed")
    out = model(*inputs)
    with pytest.raises(RuntimeError, match="backward"):
        with model.exclusive_access():
            pytest.fail("exclusive entry should have failed")
    out.sum().backward(retain_graph=True)
    with model.exclusive_access(), model.exclusive_access():
        if counter is not None:
            assert (counter == 0).all()
    with torch.no_grad():
        original = model(*inputs).clone()
    iterations = getattr(model._optimizer, "_iterations", None)
    with pytest.raises(RuntimeError, match="one backward"):
        out.sum().backward()
    assert getattr(model._optimizer, "_iterations", None) == iterations
    with torch.no_grad():
        torch.testing.assert_close(model(*inputs), original, rtol=0, atol=0)
    if counter is not None:
        assert (counter == 0).all()
    with model.exclusive_access():
        assert model.runtime.num_queued_batches == 0


@pytest.mark.parametrize("layout", ALL_LAYOUTS)
@pytest.mark.parametrize(
    "strategy, expected",
    [
        (DynamicEmbScoreStrategy.STEP, (1, 2, 2)),
        (DynamicEmbScoreStrategy.CUSTOMIZED, (7, 11, 11)),
        (DynamicEmbScoreStrategy.LFU, (1, 2, 1)),
    ],
)
@pytest.mark.parametrize("grad", [True, False])
def test_queued_batches_update_their_own_scores(layout, strategy, expected, grad):
    model, _ = make_model(DynamicEmbPoolingMode.NONE, layout, score_strategy=strategy)
    # Each table has eight keys unique to each batch and eight shared hits.
    keys, offsets = batch(0)
    batches = [(keys, offsets), (keys + 8, offsets)]
    for inputs, score in zip(batches, (7, 11)):
        if strategy == DynamicEmbScoreStrategy.CUSTOMIZED:
            model.set_score({"t0": score, "t1": score})
        model.prefetch(*inputs)
    with torch.set_grad_enabled(grad):
        for inputs in batches:
            output = model(*inputs)
            if grad:
                output.sum().backward()
    with model.exclusive_access():
        model.eval()
    with torch.no_grad():
        model(*batches[0])
    for tid in (0, 1):
        actual = {}
        for stored, _, _, scores in model.tables.export_keys_values(
            keys.device, table_id=tid
        ):
            actual.update(zip(stored.tolist(), scores.flatten().tolist()))
        assert actual == {tid * 10000 + i: expected[i // 8] for i in range(24)}


@pytest.mark.parametrize("layout", ALL_LAYOUTS)
def test_second_forward_preserves_queued_batch(layout):
    model, counter = make_model(DynamicEmbPoolingMode.NONE, layout)
    inputs = batch(0)
    first = model(*inputs)
    model.prefetch(*inputs)
    if counter is None:
        queued = model.runtime.peek_prefetch()
        with pytest.raises(RuntimeError, match="previous backward"):
            model(*inputs)
        assert model.runtime.peek_prefetch() is queued
        first.sum().backward()
        second = model(*inputs)
    else:
        second = model(*inputs)
        both = counter.clone()
        first.sum().backward(retain_graph=True)
        with pytest.raises(RuntimeError, match="one backward"):
            first.sum().backward()
        assert torch.equal(counter * 2, both)
    (second.sum() * 2).backward()
    with model.exclusive_access():
        assert model.runtime.num_queued_batches == 0
    with torch.no_grad():
        torch.testing.assert_close(model(*inputs), first.detach() - 0.75)


@pytest.mark.parametrize("layout", ["cache", "host"])
def test_forward_allocates_output_once_for_rejected_keys(layout):
    model, _ = make_model(DynamicEmbPoolingMode.NONE, layout, admit=True)
    inputs = batch(0)
    dest = torch.full((32, DIM), float("nan"), device="cuda")
    allocations = []

    def allocate(n, dim, dtype):
        allocations.append((n, dim, dtype))
        return dest, None

    model.output_alloc = allocate
    with torch.no_grad():
        model.prefetch(*inputs)
        assert not allocations
        actual = model(*inputs)
        assert allocations == [(32, DIM, dest.dtype)]
        assert actual.data_ptr() == dest.data_ptr()
        check_values(actual, inputs[0], DynamicEmbPoolingMode.NONE)


def test_eval_on_another_stream_reads_the_cache_update():
    model, _ = make_model(DynamicEmbPoolingMode.NONE, "cache")
    inputs = batch(0)
    output = model(*inputs)
    loss = output.sum()
    training = torch.cuda.current_stream()
    reader = torch.cuda.Stream()
    reader.wait_stream(training)
    # The reader has the forward output. Only the cache backward gate
    # orders the subsequent SGD update before eval reads these same rows.
    torch.cuda._sleep(80_000_000)
    loss.backward()
    model.eval()
    with torch.cuda.stream(reader), torch.no_grad():
        actual = model(*inputs)
    training.wait_stream(reader)
    torch.testing.assert_close(actual, output.detach() - 0.25, rtol=0, atol=0)


@pytest.mark.parametrize("operation", ["prefetch", "flush"])
def test_access_failure_before_submission_allows_retry(monkeypatch, operation):
    from contextlib import contextmanager

    model, _ = make_model(DynamicEmbPoolingMode.NONE, "cache")

    @contextmanager
    def unavailable():
        raise RuntimeError("gate unavailable")
        yield

    unavailable.exclusive_unique = True
    with monkeypatch.context() as patch:
        patch.setattr(model.runtime, "table_gate", unavailable)
        with pytest.raises(RuntimeError, match="gate unavailable"):
            if operation == "prefetch":
                model.prefetch(*batch(0))
            else:
                model.flush()
    assert model.runtime.num_queued_batches == 0
    model(*batch(0)).sum().backward()
    with model.exclusive_access():
        assert model.runtime.num_queued_batches == 0


def test_forward_handoff_failure_preserves_queued_batch(monkeypatch):
    model, counter = make_model(DynamicEmbPoolingMode.NONE, "cache")
    inputs = batch(0)
    model.prefetch(*inputs)
    queued = model.runtime.peek_prefetch()
    before = counter.clone()

    def fail(stream):
        raise RuntimeError("handoff failed")

    with monkeypatch.context() as patch:
        patch.setattr(queued, "record_stream", fail)
        with pytest.raises(RuntimeError, match="handoff failed"):
            model(*inputs)
    assert model.runtime.peek_prefetch() is queued
    assert model.runtime.num_active_batches == 0
    assert torch.equal(before, counter)
    model(*inputs).sum().backward()
    with model.exclusive_access():
        assert not counter.any()


def test_handoff_failure_after_early_gather_stops_training(monkeypatch):
    from dynamicemb.lookup.prefetch_state import PrefetchState

    model, _ = make_model(DynamicEmbPoolingMode.NONE, "cache")

    def fail(state, stream):
        assert state.prefetched_embs is not None
        raise RuntimeError("handoff failed after gather")

    monkeypatch.setattr(PrefetchState, "record_stream", fail)
    with pytest.raises(RuntimeError, match="handoff failed after gather"):
        model(*batch(0))
    with pytest.raises(RuntimeError, match="handoff failed after gather"):
        with model.exclusive_access():
            pytest.fail("exclusive entry should have failed")


def test_prefetch_publication_failure_after_pinning_stops_training(monkeypatch):
    model, counter = make_model(DynamicEmbPoolingMode.NONE, "cache")

    def fail(**kwargs):
        raise RuntimeError("publication failed")

    monkeypatch.setattr("dynamicemb.lookup.prefetch.PrefetchState", fail)
    with pytest.raises(RuntimeError, match="publication failed"):
        model.prefetch(*batch(0))
    assert counter.any()
    assert model.runtime.num_queued_batches == 0
    with pytest.raises(RuntimeError, match="publication failed"):
        with model.exclusive_access():
            pytest.fail("exclusive entry should have failed")


@pytest.mark.parametrize("where", ["allocator", "gather", "reduce"])
def test_exclusive_access_reports_first_failure_after_takeover(monkeypatch, where):
    from dynamicemb import batched_dynamicemb_function as ops

    def fail(*args, **kwargs):
        raise RuntimeError("injected failure")

    model, _ = make_model(DynamicEmbPoolingMode.NONE, "host")
    if where == "allocator":
        model.output_alloc = fail
    else:
        if where == "gather":
            monkeypatch.setattr("dynamicemb.lookup.embedding_batch.gather_embedding", fail)
        else:
            monkeypatch.setattr(ops, "reduce_grads", fail)
    with pytest.raises(RuntimeError, match="injected failure"):
        model(*batch(0)).sum().backward()
    for action in (model.reset_cache_states, model.flush, lambda: model(*batch(1))):
        with pytest.raises(RuntimeError, match="injected failure"):
            action()


def test_model_access_checks_hidden_tables_before_maintenance(tmp_path):
    from dynamicemb import DynamicEmbDump

    model, _ = make_model(DynamicEmbPoolingMode.NONE, "cache")
    other, _ = make_model(DynamicEmbPoolingMode.NONE, "host")
    wrapper = torch.nn.Module()
    wrapper.first = model
    wrapper._lookups = [model, other]
    inputs = batch(0)
    other.prefetch(*inputs)
    path = tmp_path / "snapshot"
    with pytest.raises(RuntimeError, match="1 forward"):
        DynamicEmbDump(str(path), wrapper)
    assert not path.exists()
    with torch.no_grad():
        other(*inputs)
    first = model(*inputs)
    with pytest.raises(RuntimeError, match="1 backward"):
        model.reset_cache_states()
    first.sum().backward()
    with DynamicEmbExclusiveAccess(wrapper):
        assert other.runtime.has_exclusive_access
        model.reset_cache_states()
    assert not other.runtime.has_exclusive_access


@pytest.mark.parametrize("layout", ["cache", "hybrid"])
def test_invalid_first_shard_keeps_optimizer_and_allows_retry(tmp_path, layout):
    from dynamicemb.checkpoint.files import encode_checkpoint_file_path

    source, _ = make_model(DynamicEmbPoolingMode.NONE, layout, optim=EmbOptimType.ADAM)
    source(*batch(0)).sum().backward()
    source.dump(str(tmp_path), optim=True)
    model, _ = make_model(DynamicEmbPoolingMode.NONE, layout, optim=EmbOptimType.ADAM)
    original = model._optimizer.get_opt_args()
    assert original["iters"] != source._optimizer.get_opt_args()["iters"]
    scores = Path(encode_checkpoint_file_path(str(tmp_path), "t0", 0, 1, "scores"))
    saved = scores.read_bytes()
    scores.write_bytes(b"")
    with pytest.raises(ValueError, match="number of scores"):
        model.load(str(tmp_path), optim=True)
    assert model._optimizer.get_opt_args() == original
    scores.write_bytes(saved)
    model.load(str(tmp_path), optim=True)
    assert model._optimizer.get_opt_args() == source._optimizer.get_opt_args()
    with model.exclusive_access():
        assert model.runtime.num_queued_batches == 0


@pytest.mark.parametrize("failure", ["second_table", "counter"])
def test_partial_checkpoint_load_stops_training(tmp_path, monkeypatch, failure):
    from dynamicemb.checkpoint.files import encode_meta_json_file_path

    model, _ = make_model(DynamicEmbPoolingMode.NONE, "cache", admit=True)
    model(*batch(0)).sum().backward()
    model(*batch(0)).sum().backward()
    model.dump(str(tmp_path), counter=True)
    if failure == "second_table":
        Path(encode_meta_json_file_path(str(tmp_path), "t1")).write_text("{")
        message = "Error loading data"
    else:
        def fail(*args, **kwargs):
            raise RuntimeError("counter write failed")

        monkeypatch.setattr(model._admission_counter, "load", fail)
        message = "counter write failed"
    with pytest.raises(RuntimeError, match=message):
        model.load(str(tmp_path), counter=True)
    with pytest.raises(RuntimeError, match=message):
        with model.exclusive_access():
            pytest.fail("exclusive entry should have failed")


def test_exclusive_access_finishes_all_waits_after_an_erase_fails(monkeypatch):
    from unittest.mock import Mock

    model, _ = make_model(DynamicEmbPoolingMode.NONE, "cache")
    pending = Mock()
    pending.done.return_value = False
    failed = Mock()
    failed.wait.side_effect = RuntimeError("erase failed")
    writeback = Mock()
    writeback.result.side_effect = RuntimeError("writeback failed")
    monkeypatch.setattr(model.tables.tables[0].buffers.host_writeback, "_pending", writeback)
    model.runtime.track_erase(pending)
    model.runtime.track_erase(failed)

    with pytest.raises(RuntimeError, match="erase failed"):
        with model.exclusive_access():
            pytest.fail("exclusive entry should have failed")
    pending.wait.assert_called_once_with()
    writeback.result.assert_called_once_with()
    with pytest.raises(RuntimeError, match="erase failed"):
        model.flush()


def test_runtime_waits_for_every_tier_after_growth(monkeypatch):
    from unittest.mock import Mock

    model, _ = make_model(DynamicEmbPoolingMode.NONE, "hybrid")
    device, host = model.tables.tables
    assert host.buffers.grow_to(0, host.buffers.num_rows(0) + 128)
    # Only the host tier owns a writer. Inject a second wait to check that
    # the runtime still visits every tier, including the device tier.
    assert device.buffers.host_writeback is None
    device_wait = Mock()
    monkeypatch.setattr(device.buffers, "host_writeback", device_wait)
    writer = Mock()
    host.buffers.host_writeback.submit(writer)
    with model.exclusive_access():
        device_wait.wait.assert_called_once_with()
        writer.assert_called_once_with()
        assert host.buffers.host_writeback._pending is None


def test_runtime_tracks_fifo_until_each_batch_finishes():
    model, _ = make_model(DynamicEmbPoolingMode.NONE, "cache")
    runtime = model.runtime
    inputs = [batch(0), batch(1)]
    model.prefetch(*inputs[0])
    first = runtime.peek_prefetch()
    model.prefetch(*inputs[1])
    assert runtime.peek_prefetch() is first
    assert (runtime.num_queued_batches, runtime.num_active_batches) == (2, 0)
    output = model(*inputs[0])
    assert runtime.peek_prefetch() is not first
    assert (runtime.num_queued_batches, runtime.num_active_batches) == (1, 1)
    with torch.no_grad():
        model(*inputs[1])
    assert runtime.peek_prefetch() is None
    assert (runtime.num_queued_batches, runtime.num_active_batches) == (0, 1)
    output.sum().backward()
    assert (runtime.num_queued_batches, runtime.num_active_batches) == (0, 0)


def test_exclusive_access_propagates_last_writeback_failure():
    model, _ = make_model(DynamicEmbPoolingMode.NONE, "cache")
    storage = model._storage._state.buffers

    def fail():
        raise RuntimeError("last writer failed")

    storage.host_writeback.submit(fail)
    for action in (model.flush, lambda: model(*batch(0)), model.reset_cache_states):
        with pytest.raises(RuntimeError, match="last writer failed"):
            action()


@pytest.mark.parametrize("layout", ["cache", "host", "hbm"])
def test_allocated_output_padded_rows(layout):
    model, _ = make_model(DynamicEmbPoolingMode.NONE, layout)
    inputs = batch(0)
    buf = torch.full((32, DIM + 4), -1.0, device="cuda")
    with torch.no_grad():
        model.prefetch(*inputs)
        model.output_alloc = lambda *args: (buf[:, :DIM], None)
        out = model(*inputs)
    assert out.data_ptr() == buf.data_ptr()
    assert (buf[:, DIM:] == -1).all()
    check_values(out, inputs[0], DynamicEmbPoolingMode.NONE)


@pytest.mark.parametrize("layout", ALL_LAYOUTS)
def test_adam_shared_key_updates_match_serial(layout):
    model, counter = make_model(DynamicEmbPoolingMode.NONE, layout, optim=EmbOptimType.ADAM)
    reference, _ = make_model(DynamicEmbPoolingMode.NONE, layout, optim=EmbOptimType.ADAM)
    inputs = batch(0)
    first = model(*inputs)
    model.prefetch(*inputs)
    if counter is None:
        with torch.no_grad(), pytest.raises(RuntimeError, match="previous backward"):
            model(*inputs)
        first.sum().backward()
        second = model(*inputs)
    else:
        second = model(*inputs)
        first.sum().backward()
    (-2 * second.sum()).backward()
    for scale in (1, -2):
        (scale * reference(*inputs).sum()).backward()
    with model.exclusive_access():
        assert model._optimizer._iterations == 2
    with torch.no_grad():
        torch.testing.assert_close(model(*inputs), reference(*inputs), rtol=0, atol=0)


@pytest.mark.parametrize("layout", ["cache", "host"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16])
def test_allocated_sequence_uses_mapped_rows_in_both_directions(layout, dtype):
    model, _ = make_model(DynamicEmbPoolingMode.NONE, layout)
    model.output_dtype = dtype
    inputs = batch(0)
    rows = torch.arange(31, -1, -1, dtype=torch.int32, device="cuda")
    destination = torch.full((32, DIM), float("nan"), device="cuda", dtype=dtype)
    model.output_alloc = lambda *args: (destination, rows)
    out = model(*inputs)
    assert out.data_ptr() == destination.data_ptr()
    expected = inputs[0].float()[:, None].expand(-1, DIM)
    torch.testing.assert_close(out[rows], expected.to(dtype), rtol=0, atol=0)
    grads = torch.arange(1, 33, device="cuda", dtype=dtype)[:, None].expand_as(out)
    out.backward(grads)
    model.output_alloc = None
    model.output_dtype = torch.float32
    with torch.no_grad():
        torch.testing.assert_close(
            model(*inputs), expected - 0.25 * grads[rows].float(), rtol=0, atol=0
        )


def test_exclusive_access_reuses_wait_and_rejects_training(monkeypatch):
    model, _ = make_model(DynamicEmbPoolingMode.NONE, "cache")
    inputs = batch(0)
    model(*inputs).sum().backward()
    sync = torch.cuda.synchronize
    devices = []

    def count_sync(device=None):
        devices.append(device)
        sync(device=device)

    monkeypatch.setattr(torch.cuda, "synchronize", count_sync)
    with pytest.raises(ValueError, match="user error"):
        with DynamicEmbExclusiveAccess(model):
            with DynamicEmbExclusiveAccess(model), model.exclusive_access():
                assert devices == [model.device_id]
            for submit in (
                lambda: model.prefetch(*inputs),
                lambda: model(*inputs),
                lambda: model.erase_by_score_async(DynamicEmbScoreStrategy.TIMESTAMP, 1),
            ):
                with pytest.raises(RuntimeError, match="exclusive table access"):
                    submit()
            assert model.runtime.num_queued_batches == 0
            with torch.cuda.stream(torch.cuda.Stream()), pytest.raises(
                RuntimeError, match="owning thread and CUDA stream"
            ):
                model.reset_cache_states()
            model.eval()
            with torch.no_grad():
                model(*inputs)
            model.train()
            raise ValueError("user error")
    assert not model.runtime.has_exclusive_access
    model(*inputs).sum().backward()


def test_device_failure_invalidates_all_local_tables(monkeypatch):
    first, _ = make_model(DynamicEmbPoolingMode.NONE, "cache")
    second, _ = make_model(DynamicEmbPoolingMode.NONE, "hbm")
    model = torch.nn.ModuleList([first, second])

    def fail(device):
        raise RuntimeError("device sync failed")

    monkeypatch.setattr(torch.cuda, "synchronize", fail)
    with pytest.raises(RuntimeError, match="device sync failed"):
        with DynamicEmbExclusiveAccess(model):
            pytest.fail("entry must propagate device failure")
    for table in model:
        with pytest.raises(RuntimeError, match="device sync failed"):
            table.flush()
