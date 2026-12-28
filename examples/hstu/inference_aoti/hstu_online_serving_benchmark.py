# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Open-loop benchmark for the Triton HSTU KV-cache example."""

import argparse
import asyncio
import gc
import json
import math
import sys
import time
from collections import Counter
from collections.abc import Sequence
from itertools import product
from pathlib import Path
from typing import Any

import numpy as np
import test_tritonserver_aoti_hstu_model as replay
from tritonclient.http import aio

MODEL = "hstu_gr_ranking_kvcache"
Record = dict[str, Any]
Call = tuple[Record, list[aio.InferInput]]
QueueStats = tuple[str, int, int]


def _load_workload(
    directory: Path,
) -> tuple[replay.InputCase, list[replay.InputCase], dict[int, np.ndarray], int]:
    source = replay._load_input_cases(directory, "kv-cache")
    if len(source) < 2:
        raise ValueError("Need at least one full batch and a final warmup batch")
    batch_size = replay._logical_batch_size(source[0][1])
    warmup, batches = replay._prepare_request_plan(source, batch_size)
    replay._validate_cache_phase_user_ids(warmup, batches)
    # Preserve the original batch boundaries so exported logits remain applicable.
    dump_indices = {i: index for i, (index, _) in enumerate(source[:-1])}
    refs = replay._reference_logits(directory, dump_indices)
    if refs is None:
        raise ValueError("Missing compiled logits. Run the KV-cache AOTI export first.")
    ids = np.concatenate([arrays[3] for _, arrays in source])
    return warmup, batches, refs, int(ids.max()) - int(ids.min()) + 1


def _prepare_point(
    batches: list[replay.InputCase],
    offset: int,
    fraction: float,
    seed: int,
) -> tuple[list[replay.InputCase], list[list[np.ndarray]], np.ndarray]:
    # Only the lookup keys change between points. All features and logits stay fixed.
    cases = replay._offset_input_case_user_ids(batches, offset)
    samples = list(replay._iter_input_samples(cases))
    mask = np.zeros(len(samples), dtype=bool)
    order = np.random.default_rng(seed).permutation(len(samples))
    mask[order[: round(fraction * len(samples))]] = True
    warm = [sample for sample, chosen in zip(samples, mask) if chosen]
    size = len(cases[0][1][3])
    prewarm = [
        replay._merge_samples(warm[i : i + size]) for i in range(0, len(warm), size)
    ]
    return cases, prewarm, mask.reshape(-1, size)


def _inputs(arrays: list[np.ndarray]) -> list[aio.InferInput]:
    return replay._make_inputs(aio, arrays, "kv-cache")


def _plan_calls(
    cases: list[replay.InputCase],
    mask: np.ndarray,
    stride: int,
    passes: int,
    point: int,
    rate: float,
) -> list[Call]:
    """Cycle through original batches without turning first visits into repeats."""
    # Share the read-only inputs across passes to avoid copying long histories.
    inputs = [_inputs(arrays) for _, arrays in cases]
    plan: list[Call] = []
    for cycle in range(passes):
        shifted = replay._offset_input_case_user_ids(cases, cycle * stride)
        for i, arrays in shifted:
            call = inputs[i]
            if cycle and not mask[i].all():
                # Keep prewarmed keys and give every other visit a fresh key.
                # INPUT__3 controls KV lookup. User features stay in INPUT__0.
                original_ids = cases[i][1][3]
                ids = np.where(mask[i], original_ids, arrays[3])
                call = call.copy()
                call[3] = replay._make_input(aio, "INPUT__3", ids)
            sequence = len(plan)
            record = dict(
                request_id=f"hstu-p{point}-b{sequence}",
                batch_index=i,
                pass_index=cycle,
                scheduled_ns=round(sequence * 1e9 / rate),
                history_lengths=arrays[4].tolist(),
                num_candidates=arrays[2].tolist(),
                prewarmed=mask[i].tolist(),
                status="dropped",
            )
            plan.append((record, call))
    return plan


async def _infer(
    client: aio.InferenceServerClient,
    model: str,
    inputs: list[aio.InferInput],
    request_id: str,
) -> np.ndarray:
    result = await client.infer(
        model_name=model,
        inputs=inputs,
        outputs=[aio.InferRequestedOutput("OUTPUT__0")],
        request_id=request_id,
    )
    if result.get_response().get("id") != request_id:
        raise ValueError("Mismatched response ID")
    logits = result.as_numpy("OUTPUT__0")
    if logits is None:
        raise ValueError("Missing OUTPUT__0")
    return logits


async def _queue_stats(
    client: aio.InferenceServerClient, model: str
) -> QueueStats | None:
    """Read cumulative counters for a single loaded version, when available."""
    try:
        response = await client.get_inference_statistics(model_name=model)
        (stats,) = response["model_stats"]
        queue = stats["inference_stats"]["queue"]
        return stats["version"], int(queue["count"]), int(queue["ns"])
    except Exception as error:
        print(f"Triton queue stats unavailable ({error})", file=sys.stderr)
        return None


def _queue_ms(
    before: QueueStats | None, after: QueueStats | None, count: int
) -> float | None:
    """Return mean queue time only when the counters cover this point."""
    if before is None or after is None or count <= 0:
        return None
    version, calls, queue_ns = before
    new_version, new_calls, new_queue_ns = after
    if new_version != version or new_calls - calls != count:
        return None
    if new_queue_ns < queue_ns:
        return None
    return (new_queue_ns - queue_ns) / count / 1e6


async def _measure(
    client: aio.InferenceServerClient,
    model: str,
    plan: list[Call],
    refs: dict[int, np.ndarray],
    limit: int,
) -> tuple[list[Record], int]:
    """Dispatch against absolute deadlines across passes, without pausing to drain."""
    inflight = peak = 0

    async def call(row: Record, inputs: list[aio.InferInput]) -> None:
        nonlocal inflight, peak
        # Another call may finish between task creation and dispatch.
        if inflight >= limit:
            return
        inflight += 1
        peak = max(peak, inflight)
        row["sent_ns"] = time.perf_counter_ns() - start
        try:
            row["logits"] = await _infer(client, model, inputs, row["request_id"])
        except asyncio.TimeoutError:
            row["status"] = "timeout"
        except Exception as error:
            row.update(status="error", error=str(error))
        finally:
            row["end_ns"] = time.perf_counter_ns() - start
            inflight -= 1

    pending: set[asyncio.Task] = set()
    # A full cyclic collection can block many arrival deadlines. Defer it
    # only while this standalone client is dispatching and draining a point.
    auto_gc = gc.isenabled()
    if auto_gc:
        gc.collect()
        gc.disable()
    try:
        start = time.perf_counter_ns()
        for row, inputs in plan:
            delay = start + row["scheduled_ns"] - time.perf_counter_ns()
            await asyncio.sleep(max(0, delay / 1e9))
            task = asyncio.create_task(call(row, inputs))
            pending.add(task)
            task.add_done_callback(pending.discard)
        await asyncio.gather(*pending)
    finally:
        if auto_gc:
            gc.enable()

    # Compare after draining so validation cannot delay subsequent arrivals.
    records = [row for row, _ in plan]
    for row in records:
        logits = row.pop("logits", None)
        if logits is None:
            continue
        checker = replay.LogitsCheck()
        checker.compare(row["request_id"], logits, refs[row["batch_index"]])
        if not checker.failures:
            row.update(status="ok", max_abs_diff=checker.max_abs_diff)
        else:
            row.update(status="mismatch", error=checker.failures[-1])
    return records, peak


def _percentiles(values: list[int]) -> dict[str, float] | None:
    if not values:
        return None
    p50, p95, p99 = np.percentile(values, [50, 95, 99]) / 1e6
    return dict(p50=float(p50), p95=float(p95), p99=float(p99), max=max(values) / 1e6)


def _summary(records: Sequence[Record]) -> Record:
    ok = [r for r in records if r["status"] == "ok"]
    sent = [r for r in records if "sent_ns" in r]
    counts = Counter(r["status"] for r in records)
    duration = max(r["end_ns"] if "end_ns" in r else r["scheduled_ns"] for r in records)
    last_send = max((r["sent_ns"] for r in sent), default=0)
    span = last_send - min((r["sent_ns"] for r in sent), default=0)
    return dict(
        planned_calls=len(records),
        sent_calls=len(sent),
        actual_send_rate=(len(sent) - 1) * 1e9 / span if span > 0 else None,
        send_span_ms=span / 1e6,
        inflight_at_last_send=sum(r["end_ns"] > last_send for r in sent),
        drain_ms=(max((r["end_ns"] for r in sent), default=0) - last_send) / 1e6,
        successful_calls=len(ok),
        max_abs_diff=(
            None
            if counts["mismatch"]
            else max((r["max_abs_diff"] for r in ok), default=None)
        ),
        status_counts=dict(counts),
        failure_fraction=(len(records) - len(ok)) / len(records),
        duration_ms=duration / 1e6,
        successful_calls_per_s=len(ok) * 1e9 / duration if duration else 0,
        client_latency_ms=_percentiles([r["end_ns"] - r["sent_ns"] for r in ok]),
        scheduled_latency_ms=_percentiles(
            [r["end_ns"] - r["scheduled_ns"] for r in ok]
        ),
        send_lag_ms=_percentiles([r["sent_ns"] - r["scheduled_ns"] for r in sent]),
    )


async def _benchmark(args: argparse.Namespace) -> int:
    warmup, batches, refs, stride = _load_workload(args.dump_dir)
    args.output_dir.mkdir(parents=True, exist_ok=False)
    exit_code = 0
    # The first inference can take much longer than the measured request timeout.
    async with (
        aio.InferenceServerClient(
            url=args.url,
            conn_limit=args.max_inflight,
            conn_timeout=replay.CLIENT_TIMEOUT_SECONDS,
        ) as setup,
        aio.InferenceServerClient(
            url=args.url,
            conn_limit=args.max_inflight,
            conn_timeout=args.timeout_seconds,
        ) as client,
    ):
        for i in range(replay.WARMUP_COUNT):
            await _infer(setup, args.model_name, _inputs(warmup[1]), f"warmup-{i}")
        sweep = product(range(args.repeats), args.prewarm_fractions, args.request_rates)
        offset = 0
        for point, (repeat, fraction, rate) in enumerate(sweep):
            # N calls span N-1 intervals. Round up to whole passes to preserve
            # the export's length distribution and the configured prewarm mix.
            passes = math.ceil((args.min_duration_seconds * rate + 1) / len(batches))
            cases, prewarm, mask = _prepare_point(batches, offset, fraction, args.seed)
            plan = _plan_calls(cases, mask, stride, passes, point, rate)
            for i, arrays in enumerate(prewarm):
                await _infer(
                    setup,
                    args.model_name,
                    _inputs(arrays),
                    f"prewarm-p{point}-b{i}",
                )
            before = await _queue_stats(setup, args.model_name)
            records, peak = await _measure(
                client, args.model_name, plan, refs, args.max_inflight
            )
            after = await _queue_stats(setup, args.model_name)
            summary = _summary(records)
            summary.update(
                model_name=args.model_name,
                point=point,
                repeat=repeat,
                seed=args.seed,
                request_rate=rate,
                min_duration_seconds=args.min_duration_seconds,
                prewarm_fraction=fraction,
                prewarmed_users=int(mask.sum()),
                users_per_pass=int(mask.size),
                passes=passes,
                user_id_stride=stride,
                batch_size=mask.shape[1],
                prewarm_calls=len(prewarm),
                user_id_offset=offset,
                peak_inflight=peak,
                max_inflight=args.max_inflight,
                timeout_seconds=args.timeout_seconds,
                server_queue_mean_ms=_queue_ms(before, after, len(records))
                if not summary["failure_fraction"]
                else None,
            )
            replay._write_profile_records(
                args.output_dir / f"point_{point:04d}.jsonl", records
            )
            with (args.output_dir / "summary.jsonl").open("a", encoding="utf-8") as f:
                print(json.dumps(summary, sort_keys=True), file=f)
            print(json.dumps(summary), flush=True)
            statuses = summary["status_counts"]
            if statuses.keys() - {"ok", "dropped"}:
                # A timed-out RPC could still be executing on the server.
                return 1
            if "dropped" in statuses:
                # Dropped calls never reached Triton, so the sweep can continue.
                exit_code = 1
            # Skip every key range used by this point, including later passes.
            offset += passes * stride
    return exit_code


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dump_dir",
        type=Path,
        default=replay.SCRIPT_DIR / "export_test_dump",
    )
    parser.add_argument(
        "--output_dir",
        type=Path,
        required=True,
        help="New directory for per-point JSONL files",
    )
    parser.add_argument("--url", default="localhost:8000")
    parser.add_argument("--model_name", default=MODEL)
    parser.add_argument(
        "--request_rates",
        nargs="+",
        type=float,
        required=True,
        help="Triton calls per second",
    )
    parser.add_argument(
        "--prewarm_fractions",
        nargs="+",
        type=float,
        default=[0.0, 0.5, 1.0],
        help="Fraction of users prewarmed once and reused across passes in a point",
    )
    parser.add_argument("--seed", type=int, default=460)
    parser.add_argument(
        "--min_duration_seconds",
        type=float,
        default=0,
        help="Minimum scheduled span per point, rounded up to full passes (default: one pass)",
    )
    parser.add_argument(
        "--repeats", type=int, default=1, help="Repeat the entire sweep"
    )
    parser.add_argument(
        "--max_inflight",
        type=int,
        default=256,
        help="Drop arrivals above this many outstanding calls (default: 256)",
    )
    parser.add_argument(
        "--timeout_seconds",
        type=float,
        default=replay.CLIENT_TIMEOUT_SECONDS,
        help="Timeout for each measured call in seconds (default: %(default)s)",
    )
    args = parser.parse_args(argv)
    if not all(
        math.isfinite(x) and x > 0 for x in [*args.request_rates, args.timeout_seconds]
    ):
        parser.error("rates and timeout must be finite and positive")
    if not math.isfinite(args.min_duration_seconds) or args.min_duration_seconds < 0:
        parser.error("min_duration_seconds must be finite and nonnegative")
    if not all(0 <= x <= 1 for x in args.prewarm_fractions):
        parser.error("prewarm fractions must be in [0, 1]")
    if args.repeats < 1 or args.seed < 0 or args.max_inflight < 1:
        parser.error(
            "repeats and max_inflight must be positive, seed must be nonnegative"
        )
    return args


if __name__ == "__main__":
    raise SystemExit(asyncio.run(_benchmark(_parse_args())))
