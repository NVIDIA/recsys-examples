# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Table access, queued batches, gradient ownership and failure recovery."""

from pathlib import Path

import pytest
import torch
from dynamicemb import (
    DynamicEmbExclusiveAccess,
    DynamicEmbPoolingMode,
    DynamicEmbScoreStrategy,
    EmbOptimType,
)

from dynamicemb.state.table_access import TableAccessGate
from runtime_helpers import DIM, ALL_LAYOUTS, PINNING_LAYOUTS, make_model, batch, check_values

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


@pytest.mark.parametrize("sample_sizes", [False, True])
@pytest.mark.parametrize("switch_refill", [False, True])
def test_table_access_joins_inflight_refill(sample_sizes, switch_refill):
    gate = TableAccessGate()
    producer, refill = torch.cuda.Stream(), torch.cuda.Stream()
    next_refill = torch.cuda.Stream() if switch_refill else None
    x = torch.zeros(2, device="cuda")
    producer.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(producer), gate(refill_stream=refill):
        refill.wait_stream(producer)
        with torch.cuda.stream(refill):
            torch.cuda._sleep(5_000_000)
            x[0].fill_(7)
    if sample_sizes:
        with torch.cuda.stream(producer):
            sizes_ready = gate.submit_table_size_read(lambda: x[1].fill_(3))
    with gate(refill_stream=next_refill):
        if sample_sizes:
            assert gate.is_table_size_read_current(sizes_ready)
        observed = x.clone()
    assert observed.tolist() == [7, 3 if sample_sizes else 0]


def test_table_size_reads_order_retries_and_the_next_writer():
    gate = TableAccessGate()
    first, second = torch.cuda.Stream(), torch.cuda.Stream()
    value = torch.zeros(1, device="cuda")
    first.wait_stream(torch.cuda.current_stream())

    def interrupted_read():
        torch.cuda._sleep(50_000_000)
        value.fill_(1)
        raise ValueError("interrupted")

    with torch.cuda.stream(first), pytest.raises(ValueError, match="interrupted"):
        gate.submit_table_size_read(interrupted_read)
    with torch.cuda.stream(second):
        first_read = gate.submit_table_size_read(lambda: value.add_(2))
    with torch.cuda.stream(first):
        sizes_ready = gate.submit_table_size_read(lambda: value.mul_(2))
    with gate():
        assert not gate.is_table_size_read_current(first_read)
        assert gate.is_table_size_read_current(sizes_ready)
        observed = value.clone()
    with gate():
        assert not gate.is_table_size_read_current(sizes_ready)
    assert observed.item() == 6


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
        for stored, _, _, scores in model.tables.export_keys_values(keys.device, table_id=tid):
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
def test_gate_failure_stops_training(monkeypatch, operation):
    model, _ = make_model(DynamicEmbPoolingMode.NONE, "cache")

    class UnavailableGate(TableAccessGate):
        def __call__(self, **kwargs):
            raise RuntimeError("gate unavailable")

    with monkeypatch.context() as patch:
        patch.setattr(model.runtime, "table_gate", UnavailableGate())
        with pytest.raises(RuntimeError, match="gate unavailable"):
            if operation == "prefetch":
                model.prefetch(*batch(0))
            else:
                model.flush()
    assert model.runtime.num_queued_batches == 0
    for action in (model.flush, lambda: model.prefetch(*batch(0))):
        with pytest.raises(RuntimeError, match="table failed: gate unavailable"):
            action()


@pytest.mark.parametrize("stage", ["writeback", "reset"])
def test_cache_reset_failure_after_mutation_stops_training(monkeypatch, stage):
    model, _ = make_model(DynamicEmbPoolingMode.NONE, "cache")
    model(*batch(0)).sum().backward()
    owner, method = (
        (model, "_flush_cache") if stage == "writeback" else (model.cache, "reset")
    )
    mutate = getattr(owner, method)
    error = RuntimeError(f"{stage} failed")

    def fail_after_mutation():
        mutate()
        raise error

    with monkeypatch.context() as patch:
        patch.setattr(owner, method, fail_after_mutation)
        with pytest.raises(RuntimeError, match=str(error)):
            model.reset_cache_states()

    for action in (model.flush, model.reset_cache_states, lambda: model(*batch(1))):
        with pytest.raises(RuntimeError, match=str(error)) as caught:
            action()
        assert caught.value.__cause__ is error


def test_queued_forward_handoff_failure_stops_training(monkeypatch):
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
    with pytest.raises(RuntimeError, match="table failed: handoff failed"):
        model(*inputs)
    with pytest.raises(RuntimeError, match="handoff failed"):
        with model.exclusive_access():
            pytest.fail("exclusive entry should have failed")


def test_handoff_failure_after_early_gather_stops_training(monkeypatch):
    from dynamicemb.lookup.prefetch import PrefetchState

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


@pytest.mark.parametrize("stage", ["state", "enqueue", "score"])
def test_prefetch_publication_failure_after_pinning_stops_training(monkeypatch, stage):
    model, counter = make_model(
        DynamicEmbPoolingMode.NONE, "cache", score_strategy=DynamicEmbScoreStrategy.STEP
    )

    def fail(*args, **kwargs):
        raise RuntimeError("publication failed")

    with monkeypatch.context() as patch:
        if stage == "state":
            patch.setattr("dynamicemb.lookup.prefetch.PrefetchState", fail)
        elif stage == "enqueue":
            patch.setattr(model.runtime, "enqueue_prefetch", fail)
        else:
            patch.setattr(model, "_update_score", fail)
        with pytest.raises(RuntimeError, match="publication failed"):
            model.prefetch(*batch(0))
    assert counter.any()
    assert model.runtime.num_queued_batches == (1 if stage == "score" else 0)
    with pytest.raises(RuntimeError, match="publication failed"):
        model.prefetch(*batch(0))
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
            monkeypatch.setattr("dynamicemb.lookup.output.gather_embedding", fail)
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


@pytest.mark.parametrize("layout", ["host", "hbm", "cache"])
def test_no_eviction_load_consumes_size_refresh(tmp_path, monkeypatch, layout):
    def new_model():
        return make_model(
            DynamicEmbPoolingMode.NONE, layout, score_strategy=DynamicEmbScoreStrategy.NO_EVICTION
        )[0]

    source = new_model()
    source(*batch(0)).sum().backward()
    source.dump(str(tmp_path))
    model = new_model()
    model.load(str(tmp_path))
    assert not model.tables.needs_size_refresh

    def unexpected_refresh(*args, **kwargs):
        pytest.fail("a completed load should not force a size copy on every batch")

    monkeypatch.setattr(model.tables, "collect_table_sizes", unexpected_refresh)
    # Both batches fit without growing. The first one reads the checkpoint.
    for index in (0, 1):
        keys, offsets = batch(index)
        output = model(keys, offsets)
        expected = keys.float()[:, None].expand(-1, DIM)
        if index == 0:
            expected = expected - 0.25
        torch.testing.assert_close(output, expected)
        output.sum().backward()


@pytest.mark.parametrize("layout", ["cache", "hybrid"])
def test_invalid_first_shard_preserves_optimizer_and_stops_training(tmp_path, layout):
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
    with pytest.raises(RuntimeError, match="table failed: .*number of scores"):
        model.load(str(tmp_path), optim=True)
    restored, _ = make_model(
        DynamicEmbPoolingMode.NONE, layout, optim=EmbOptimType.ADAM
    )
    restored.load(str(tmp_path), optim=True)
    assert restored._optimizer.get_opt_args() == source._optimizer.get_opt_args()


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


@pytest.mark.parametrize("read_result", [True, False])
def test_erase_worker_failure_stops_submissions(monkeypatch, read_result):
    from unittest.mock import Mock

    model, _ = make_model(DynamicEmbPoolingMode.NONE, "cache")
    error = ValueError("erase failed")
    monkeypatch.setattr(model._storage, "erase_by_score", Mock(side_effect=error))
    handle = model.erase_by_score_async(DynamicEmbScoreStrategy.TIMESTAMP, 1)
    if read_result:
        with pytest.raises(ValueError) as caught:
            handle.result()
        assert caught.value is error
    else:
        del handle
        # Join the worker without inspecting its Future.
        model._eraser.shutdown()

    assert model.runtime.has_failed
    submit = Mock()
    monkeypatch.setattr(model._eraser, "submit", submit)
    with pytest.raises(RuntimeError, match="table failed") as failed:
        model.erase_by_score_async(DynamicEmbScoreStrategy.TIMESTAMP, 2)
    assert failed.value.__cause__ is error
    submit.assert_not_called()
    with pytest.raises(RuntimeError, match="erase failed"):
        model.prefetch(*batch(0))
    with pytest.raises(RuntimeError, match="erase failed"):
        model(*batch(0))


def test_queued_erase_skips_storage_after_worker_failure(monkeypatch):
    from threading import Event

    model, _ = make_model(DynamicEmbPoolingMode.NONE, "cache")
    release = Event()
    calls = []
    error = ValueError("first erase failed")

    def erase(threshold, *args, **kwargs):
        calls.append(threshold)
        assert release.wait(timeout=30)
        raise error

    monkeypatch.setattr(model._storage, "erase_by_score", erase)
    first = model.erase_by_score_async(DynamicEmbScoreStrategy.TIMESTAMP, 1)
    try:
        second = model.erase_by_score_async(DynamicEmbScoreStrategy.TIMESTAMP, 2)
    finally:
        release.set()
    with pytest.raises(ValueError, match="first erase failed"):
        first.wait()
    with pytest.raises(RuntimeError, match="table failed") as failed:
        second.wait()
    assert failed.value.__cause__ is error
    assert calls == [1]


def test_erase_checks_prior_completion_before_submit(monkeypatch):
    from unittest.mock import Mock

    model, _ = make_model(DynamicEmbPoolingMode.NONE, "cache")
    prior = Mock()
    prior.done.side_effect = RuntimeError("event query failed")
    submit = Mock(return_value=prior)
    monkeypatch.setattr(model._eraser, "submit", submit)
    model.erase_by_score_async(DynamicEmbScoreStrategy.TIMESTAMP, 1)
    with pytest.raises(RuntimeError, match="event query failed"):
        model.erase_by_score_async(DynamicEmbScoreStrategy.TIMESTAMP, 2)
    submit.assert_called_once()
    assert model.runtime.has_failed
    with pytest.raises(RuntimeError, match="event query failed"):
        with model.exclusive_access():
            pytest.fail("exclusive entry should have failed")
    prior.wait.assert_called_once_with()


def test_exclusive_access_finishes_all_waits_after_an_erase_fails(monkeypatch):
    from unittest.mock import Mock

    model, _ = make_model(DynamicEmbPoolingMode.NONE, "cache")
    pending = Mock()
    failed = Mock()
    failed.done.return_value = False
    failed.wait.side_effect = RuntimeError("erase failed")
    writeback = Mock()
    writeback.result.side_effect = RuntimeError("writeback failed")
    monkeypatch.setattr(model.tables.tables[0].buffers.host_writeback, "_pending", writeback)
    monkeypatch.setattr(model._eraser, "submit", Mock(side_effect=[failed, pending]))
    for threshold in (1, 2):
        model.erase_by_score_async(DynamicEmbScoreStrategy.TIMESTAMP, threshold)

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


@pytest.mark.parametrize("layout", PINNING_LAYOUTS)
@pytest.mark.parametrize("with_backward", [False, True])
def test_pin_release_failure_keeps_batch_active(monkeypatch, layout, with_backward):
    model, counter = make_model(DynamicEmbPoolingMode.NONE, layout)
    inputs = batch(0)
    model.prefetch(*inputs)
    owner = model.runtime.peek_prefetch().placement.slot_owner
    pinned = counter.clone()
    error = RuntimeError("pin release failed")

    def fail_release(slots, tids):
        raise error

    monkeypatch.setattr(owner, "decrement_counter", fail_release)
    with torch.set_grad_enabled(with_backward), pytest.raises(RuntimeError) as caught:
        output = model(*inputs)
        if with_backward:
            output.sum().backward()
    assert caught.value is error
    assert model.runtime.num_active_batches == 1
    torch.testing.assert_close(counter, pinned)
    with pytest.raises(RuntimeError, match="table failed") as failed:
        model.prefetch(*batch(1))
    assert failed.value.__cause__ is error


def test_queued_host_batches_grow_before_insert():
    model, _ = make_model(
        DynamicEmbPoolingMode.NONE, "host", score_strategy=DynamicEmbScoreStrategy.NO_EVICTION
    )
    state = model.tables._state
    # Each batch fits alone. Rechecking GPU sizes at P2 would miss all of P1.
    initial_rows = state.buffers.num_rows(0)
    n = initial_rows * 9 // 16
    keys = torch.arange(n, device="cuda")
    offsets = torch.tensor([0, n, 2 * n], device="cuda")
    batches = [(torch.cat((keys, keys + 10000)) + start, offsets) for start in (0, n)]
    forward = torch.cuda.current_stream()
    producer = torch.cuda.Stream()
    producer.wait_stream(forward)
    with torch.cuda.stream(producer):
        for inputs in batches:
            model.prefetch(*inputs, forward_stream=forward)
    assert state.estimated_table_sizes.tolist() == [0, 0]
    for inputs in batches:
        out = model(*inputs)
        check_values(out, inputs[0], DynamicEmbPoolingMode.NONE)
        out.sum().backward()
    assert state.key_index_map.row_counters_.tolist() == [2 * n, 2 * n]
    assert all(state.buffers.num_rows(tid) >= 2 * n for tid in range(2))
    with torch.no_grad():
        for inputs in batches:
            expected = inputs[0].float()[:, None].expand(-1, DIM) - 0.25
            torch.testing.assert_close(model(*inputs), expected)


@pytest.mark.parametrize("layout", ["host", "hybrid"])
@torch.no_grad()
def test_generic_size_refresh_runs_at_forward(layout):
    model, _ = make_model(DynamicEmbPoolingMode.NONE, layout)
    host = model.tables.tables[-1]
    host.collect_table_sizes_flag = True
    inputs = batch(0)
    model.prefetch(*inputs)
    assert host.collect_table_sizes_flag
    model(*inputs)
    assert not host.collect_table_sizes_flag
    assert host.estimated_table_sizes.tolist() == [16, 16]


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


@pytest.mark.parametrize("layout", ["cache", "hbm"])
def test_direct_gather_accepts_padded_output(layout):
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


@pytest.mark.parametrize(
    "layout,dtype",
    [("host", torch.float32), ("cache", torch.float16), ("hbm", torch.float16)],
)
def test_gather_from_unique_rejects_padded_output(layout, dtype):
    model, _ = make_model(DynamicEmbPoolingMode.NONE, layout)
    model.output_dtype = dtype
    inputs = batch(0)
    buf = torch.full((32, DIM + 4), -1.0, device="cuda", dtype=dtype)
    model.output_alloc = lambda *args: (buf[:, :DIM], None)
    with torch.no_grad(), pytest.raises(
        RuntimeError, match="gather_embedding requires a contiguous output"
    ):
        model(*inputs)
    assert (buf == -1).all()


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
