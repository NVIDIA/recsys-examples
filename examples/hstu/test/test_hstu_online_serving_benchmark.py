# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CPU-only tests for the HSTU online benchmark."""

import asyncio
import json
import sys
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import numpy as np
import pytest

AOTI_DIR = Path(__file__).resolve().parents[1] / "inference_aoti"
if str(AOTI_DIR) not in sys.path:
    sys.path.insert(0, str(AOTI_DIR))

import hstu_online_serving_benchmark as bench  # noqa: E402


def _batch(first_user):
    users = np.arange(first_user, first_user + 2)
    candidates = users % 3 + 1
    lengths = np.r_[candidates, users + 1, users + candidates]
    return [np.arange(lengths.sum()), lengths, candidates, users, 1 + 2 * users]


def test_mixed_cache_reuses_only_prewarmed_keys(monkeypatch):
    # Inspect the five input tensors before Triton serializes them.
    monkeypatch.setattr(bench.replay, "_make_input", lambda _, name, array: array)
    batches = [(i, _batch(2 * i)) for i in range(3)]
    cases, warm, mask = bench._prepare_point(batches, offset=10, fraction=0.5, seed=460)
    warm_ids = np.concatenate([batch[3] for batch in warm])
    assert len(warm_ids) == 3
    np.testing.assert_array_equal(warm_ids, np.arange(10, 16)[mask.ravel()])

    plan = bench._plan_calls(cases, mask, stride=10, passes=2, point=0, rate=100)
    assert len(plan) == 2 * len(batches)
    for i, (row, inputs) in enumerate(plan):
        cycle, batch = divmod(i, len(batches))
        original = batches[batch][1]
        keys = original[3] + 10
        expected = np.where(np.isin(keys, warm_ids), keys, keys + cycle * 10)
        np.testing.assert_array_equal(inputs[3], expected)
        for slot in (0, 1, 2, 4):
            np.testing.assert_array_equal(inputs[slot], original[slot])
        assert row["scheduled_ns"] == i * 10_000_000


def _run(respond, n, limit):
    batches = [(i, _batch(2 * i)) for i in range(n)]
    plan = bench._plan_calls(batches, np.zeros((n, 2), bool), 2 * n, 1, 0, 100)
    batch_by_id = {row["request_id"]: i for i, (row, _) in enumerate(plan)}
    refs = {i: np.asarray([i]) for i in range(n)}

    async def infer(request_id, **kwargs):
        return await respond(request_id, batch_by_id[request_id])

    return asyncio.run(
        bench._measure(SimpleNamespace(infer=infer), bench.MODEL, plan, refs, limit)
    )


def _result(request_id, value):
    return SimpleNamespace(
        get_response=lambda: {"id": request_id},
        as_numpy=lambda name: np.asarray([value]),
    )


def test_late_dispatch_does_not_shift_later_arrivals(monkeypatch):
    now = 0
    sleep = asyncio.sleep

    async def advance(seconds):
        nonlocal now
        await sleep(0)
        now += round(seconds * 1e9)
        if now == 10_000_000:
            now += 3_000_000  # Wake up 3 ms late for the second call.

    async def infer(request_id, i):
        return _result(request_id, i)

    monkeypatch.setattr(bench, "time", SimpleNamespace(perf_counter_ns=lambda: now))
    monkeypatch.setattr(asyncio, "sleep", advance)
    rows, _ = _run(infer, n=3, limit=3)
    assert [r["sent_ns"] for r in rows] == [0, 13_000_000, 20_000_000]


def test_concurrent_responses_and_overload(monkeypatch):
    sleep = asyncio.sleep
    monkeypatch.setattr(asyncio, "sleep", lambda seconds: sleep(0))

    async def infer(request_id, i):
        if i == 0:
            for _ in range(3):
                await sleep(0)  # Keep the first call in flight at the next arrival.
        return _result(request_id, i)

    rows, peak = _run(infer, n=2, limit=2)
    assert peak == 2 and rows[1]["end_ns"] < rows[0]["end_ns"]
    assert [r["status"] for r in rows] == ["ok", "ok"]

    rows, peak = _run(infer, n=2, limit=1)
    assert peak == 1
    assert [r["status"] for r in rows] == ["ok", "dropped"]


def test_failed_responses_are_excluded_from_successes():
    async def infer(request_id, i):
        if i == 1:
            raise asyncio.TimeoutError
        if i == 2:
            return _result("wrong-id", i)
        return _result(request_id, 0)  # Only batch 0 matches its reference.

    rows, _ = _run(infer, n=4, limit=4)
    summary = bench._summary(rows)
    assert summary["status_counts"] == {
        "ok": 1,
        "timeout": 1,
        "error": 1,
        "mismatch": 1,
    }
    assert summary["failure_fraction"] == 0.75
    assert summary["max_abs_diff"] is None


@pytest.mark.parametrize("failure", ["dropped", "timeout", "error", "mismatch"])
def test_sweep_failure_handling(monkeypatch, tmp_path, failure):
    batches = [(i, _batch(2 * i)) for i in range(2)]
    refs = {i: np.zeros(1) for i, _ in batches}
    workload = ((2, _batch(4)), batches, refs, 6)
    monkeypatch.setattr(bench, "_load_workload", lambda _: workload)
    monkeypatch.setattr(bench, "_queue_stats", AsyncMock(return_value=None))
    sleep = asyncio.sleep
    monkeypatch.setattr(asyncio, "sleep", lambda seconds: sleep(0))

    async def infer(request_id, **kwargs):
        if request_id == "hstu-p0-b0":
            if failure == "timeout":
                raise asyncio.TimeoutError
            if failure == "error":
                raise RuntimeError("inference failed")
            if failure == "mismatch":
                return _result(request_id, 1)
            # Keep the only slot busy until the second arrival is dropped.
            for _ in range(3):
                await sleep(0)
        return _result(request_id, 0)

    def client(**kwargs):
        return nullcontext(SimpleNamespace(infer=infer))

    monkeypatch.setattr(bench.aio, "InferenceServerClient", client)
    out = tmp_path / "results"
    args = bench._parse_args(
        ["--output_dir", str(out), "--request_rates", "100", "200"]
    )
    args.prewarm_fractions = [0.0]
    args.max_inflight = 1
    assert asyncio.run(bench._benchmark(args)) == 1

    def read_rows(name):
        return [json.loads(line) for line in (out / name).read_text().splitlines()]

    points = read_rows("summary.jsonl")
    expected_rates = [100, 200] if failure == "dropped" else [100]
    assert [p["request_rate"] for p in points] == expected_rates
    assert points[0]["status_counts"] == {"ok": 1, failure: 1}
    assert failure in [row["status"] for row in read_rows("point_0000.jsonl")]
    if failure == "dropped":
        assert points[1]["status_counts"] == {"ok": 2}
    else:
        assert not (out / "point_0001.jsonl").exists()


def test_latency_origins_and_throughput_after_drain():
    ms = 1_000_000
    rows = [
        dict(status="ok", scheduled_ns=0, sent_ns=ms, end_ns=5 * ms, max_abs_diff=0),
        dict(
            status="ok",
            scheduled_ns=10 * ms,
            sent_ns=11 * ms,
            end_ns=25 * ms,
            max_abs_diff=0,
        ),
    ]
    summary = bench._summary(rows)
    assert summary["actual_send_rate"] == 100
    assert summary["successful_calls_per_s"] == 80
    assert summary["drain_ms"] == 14
    assert summary["send_lag_ms"]["p99"] == 1
    assert summary["client_latency_ms"] == dict(p50=9, p95=13.5, p99=13.9, max=14)
    assert summary["scheduled_latency_ms"]["p99"] == 14.9


def test_queue_time_requires_matching_counters():
    before = ("1", 100, 6_000_000)
    after = ("1", 102, 10_000_000)
    assert bench._queue_ms(before, after, 2) == 2
    assert bench._queue_ms(before, after, 1) is None
    assert bench._queue_ms(before, ("2", 102, 10_000_000), 2) is None
