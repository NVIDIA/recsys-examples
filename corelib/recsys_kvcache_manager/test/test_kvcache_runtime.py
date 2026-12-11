# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0
"""Tests of the native KV-cache runtime against a real FlexKV server.

Scenarios cover the request lifecycle and rollback, injected transfer failures,
loss of the FlexKV server, cache capacity and concurrent requests. Each runs in
its own process with its own FlexKV server. Needs CUDA, FlexKV and a built
kvcache_manager_ops.so. From the repository root:

    pytest corelib/recsys_kvcache_manager/test/test_kvcache_runtime.py

or one scenario:

    python corelib/recsys_kvcache_manager/test/test_kvcache_runtime.py \
        --library corelib/recsys_kvcache_manager/build/kvcache_manager_ops.so \
        --scenario lifecycle --output /tmp/kv-test

Under pytest, KVCACHE_MANAGER_OPS_LIB names the library (default: the path
above), and KVCACHE_TEST_REQUIRE=1 fails instead of skipping when a
prerequisite is missing.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import signal
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

import torch

PAGE = 32
LAYERS = 2
HEADS = 2
DIM = 16
PAGES = 12

# Scenario name -> (failure injection, extra runtime YAML entries).
SCENARIOS = {
    "lifecycle": ("", {}),
    "onboard_failure": ("onboard_fail=1", {}),
    "onboard_stall": ("onboard_stall=1", {}),
    "host_loss": ("", {"flexkv_rpc_timeout_ms": 2000}),
    "host_loss_fail_close": (
        "",
        {"flexkv_rpc_timeout_ms": 2000, "host_kvstorage_fail_policy": "fail_close"},
    ),
    # Reaping only on demand keeps the stalled transfer unobserved.
    "host_loss_quarantine": (
        "onboard_stall=1",
        {"flexkv_rpc_timeout_ms": 2000, "offload_reap_interval_us": 60_000_000},
    ),
    "concurrency": ("", {"request_timeout_ms": 300}),
}

# runtime_stats() fields.
(
    SENT,
    COMPLETED,
    FAILED,
    DROPPED,
    PENDING,
    QUARANTINED,
    ROLLBACKS,
    LOG_DROPPED,
    HOST_DISABLED,
    USER_WAITS,
    REVOKED,
) = range(11)


def start_server(directory: Path, extra: dict):
    os.environ["FLEXKV_ENABLE_MPS"] = "0"
    os.environ["FLEXKV_SERVER_CLIENT_MODE"] = "1"
    os.environ.setdefault("FLEXKV_LOG_LEVEL", "WARNING")
    from flexkv.common.config import CacheConfig, ModelConfig
    from flexkv.server.server import KVServer

    model = ModelConfig(
        num_layers=LAYERS,
        num_kv_heads=HEADS,
        head_size=DIM,
        dtype=torch.bfloat16,
        tp_size=1,
        dp_size=1,
    )
    cache = CacheConfig(
        tokens_per_block=PAGE,
        num_cpu_blocks=1024,
        num_tmp_cpu_blocks=16,
        num_local_blocks=1024,
        enable_ssd=False,
        enable_p2p_cpu=False,
        enable_p2p_ssd=False,
    )
    receive = f"ipc://{directory}/server.sock"
    register = f"ipc://{directory}/register.sock"
    settings = {
        "server_recv_port": receive,
        "gpu_register_port": register,
        "num_layers": LAYERS,
        "num_kv_heads": HEADS,
        "head_size": DIM,
        "tokens_per_page": PAGE,
        "tokens_per_chunk": PAGE,
        "num_primary_cache_pages": PAGES,
        "num_buffer_pages": 0,
        "max_batch_size": 4,
        "max_sequence_length": 128,
        "device_idx": 0,
        "dtype": "bfloat16",
        "host_kvstorage_backend": "flexkv",
        "onload_timeout_ms": 10000.0,
        "host_kvstorage_fail_policy": "fail_open",
    }
    settings.update(extra)
    path = directory / "runtime.yaml"
    path.write_text("".join(f"{key}: {value}\n" for key, value in settings.items()))
    os.environ["KVCACHE_MANAGER_CONFIG_FILE"] = str(path)
    server = KVServer.create_server(
        model_config=model,
        cache_config=cache,
        server_recv_port=receive,
        gpu_register_port=register,
        inherit_env=True,
    )
    time.sleep(3)  # the HSTU helper uses the same startup allowance
    return server


class Fixture:
    def __init__(self):
        self.ops = torch.ops.kvcache_manager_ops
        self.anchor = torch.empty(0, dtype=torch.int64)
        self.ops.init_kvcache(self.anchor)

    def request(self, ids, lengths):
        ids = torch.tensor(ids, dtype=torch.int64)
        lengths = torch.tensor(lengths, dtype=torch.int64)
        lookup = self.ops.lookup(ids, lengths, ids)
        allocation = self.ops.allocate(ids, lengths, lookup[1], lookup[5])
        return self.onboard(ids, lengths, lookup, allocation)

    def onboard(self, ids, lengths, lookup, allocation):
        launched = self.ops.onboard_launch(
            ids, lengths, lookup, allocation[0], allocation[2]
        )
        tables = self.ops.onboard_wait(launched[2], allocation[0])
        return ids, lengths, lookup, allocation, tables

    @staticmethod
    def coordinates(request, row):
        allocation = request[3]
        offsets = allocation[2].cpu().tolist()
        pages = allocation[0][offsets[row] : offsets[row + 1]].long()
        positions = torch.arange(int(request[1][row]), device="cuda")
        return pages[positions // PAGE], positions % PAGE

    @staticmethod
    def expected(uid, length, layer):
        # BF16 values that vary with user, layer, token, K/V and channel.
        token = torch.arange(length, device="cuda").remainder(7).view(-1, 1, 1, 1)
        kind = torch.arange(2, device="cuda").view(1, 2, 1, 1)
        channel = torch.arange(DIM, device="cuda").remainder(4).view(1, 1, 1, -1)
        return (
            ((uid % 8) * 16 + layer * 4 + token + kind + channel / 4)
            .expand(length, 2, HEADS, DIM)
            .to(torch.bfloat16)
        )

    def fill_missing(self, request, *, delay=False):
        """Writes the tokens the cache did not supply, like the model's append."""
        for row, (uid, length) in enumerate(
            zip(request[0].tolist(), request[1].tolist())
        ):
            cached = int(request[2][1][row])
            page, position = self.coordinates(request, row)
            expected = [self.expected(uid, length, layer) for layer in range(LAYERS)]
            if delay:
                torch.cuda._sleep(20_000_000)
            for layer, table in enumerate(request[4]):
                table[page[cached:], :, position[cached:], :, :] = expected[layer][
                    cached:
                ]
        return self.ops.request_finish(request[4][0][0, 0, 0, 0, :])

    def check(self, request):
        for row, (uid, length) in enumerate(
            zip(request[0].tolist(), request[1].tolist())
        ):
            page, position = self.coordinates(request, row)
            for layer, table in enumerate(request[4]):
                actual = table[page, :, position, :, :]
                torch.testing.assert_close(
                    actual, self.expected(uid, length, layer), rtol=0, atol=0
                )
        return self.ops.request_finish(request[4][0][0, 0, 0, 0, :])

    def serve(self, ids, lengths):
        """Runs one complete, committed request and returns it."""
        request = self.request(ids, lengths)
        self.fill_missing(request)
        self.check(request)
        return request

    def offload(self, request, dependency, *, explicit_mappings=False):
        ids, lengths, lookup, allocation, _ = request
        mappings = [torch.tensor([-1], dtype=torch.int64)]
        if explicit_mappings:
            pages, offsets = allocation[0].cpu().long(), allocation[2].cpu().tolist()
            mappings = [
                (
                    pages[offsets[row] : offsets[row + 1], None] * PAGE
                    + torch.arange(PAGE)[None, :]
                ).flatten()[:length]
                for row, length in enumerate(lengths.tolist())
            ]
        return self.ops.offload_launch(
            ids,
            lengths,
            lookup[1],
            lookup[5],
            lookup[2],
            lookup[3],
            allocation[0],
            allocation[2],
            mappings,
            dependency,
        )

    def publish(self, request, **kwargs):
        dependency = self.ops.request_finish(request[4][0][0, 0, 0, 0, :])
        handles = self.offload(request, dependency, **kwargs)
        rows = self.flush()
        return handles, rows

    def evict(self, ids):
        self.ops.evict_kvcache(torch.tensor(ids, dtype=torch.int64), True, self.anchor)

    def flush(self):
        return self.ops.offload_flush(self.anchor)

    def stats(self):
        return self.ops.runtime_stats(self.anchor).tolist()


def expect_error(fn, fragment):
    try:
        fn()
    except RuntimeError as exc:
        assert fragment in str(exc), str(exc)
        return str(exc)
    raise AssertionError(f"expected an error containing {fragment!r}")


@torch.inference_mode()
def lifecycle(f):
    checks = []
    source = torch.ones(3, device="cuda")
    assert f.ops.request_finish(source).data_ptr() != source.data_ptr()
    checks.append("request_finish_returns_fresh_storage")

    request = f.request([11, 22], [64, 64])
    assert request[2][1].tolist() == [0, 0]
    f.fill_missing(request)
    f.check(request)
    checks.append("cold_fill")

    hit = f.request([11, 22], [64, 64])
    assert hit[2][1].tolist() == [64, 64]
    f.check(hit)
    checks.append("gpu_hit")

    before = f.stats()
    handles, rows = f.publish(hit)
    assert all(handle >= 0 for handle in handles.tolist()), handles
    assert sorted(row[0] for row in rows.tolist()) == [11, 22], rows
    # A GPU hit with no new complete page publishes nothing.
    again = f.request([11, 22], [64, 64])
    f.check(again)
    handles, _ = f.publish(again)
    assert handles.tolist() == [-1, -1], handles
    stats = [after - prior for after, prior in zip(f.stats(), before)]
    assert stats[SENT] == 2 and stats[COMPLETED] == 2 and stats[FAILED] == 0, stats
    checks.append("publish_once")

    # A batch larger than the cache fails before it changes anything.
    expect_error(
        lambda: f.request([2, 3, 4, 5], [128, 128, 128, 128]), "cache_capacity_busy"
    )
    hit = f.request([11, 22], [64, 64])
    assert hit[2][1].tolist() == [64, 64], hit[2][1]
    f.check(hit)
    checks.append("oversized_batch_rejected_before_mutation")

    expect_error(lambda: f.request([9, 9], [64, 64]), "more than once")
    checks.append("duplicate_users_rejected")

    # Two CPU hits exercise batched (merged) FlexKV task completion.
    f.evict([11, 22])
    two_cpu_hits = f.request([11, 22], [64, 64])
    assert two_cpu_hits[2][3].tolist() == [0, 0], two_cpu_hits[2][3]
    assert two_cpu_hits[2][5].tolist() == [64, 64], two_cpu_hits[2][5]
    f.check(two_cpu_hits)
    checks.append("merged_two_cpu_hits")

    # A non-page-aligned suffix is computed locally. The CPU tier stores only
    # complete pages, so the next restore must recompute the right suffix.
    partial = f.request([11], [79])
    assert partial[2][1].tolist() == [64]
    f.fill_missing(partial)
    f.check(partial)
    handles, _ = f.publish(partial)
    assert handles.tolist() == [-1], handles  # no new complete page
    f.evict([11])
    restore = f.request([11], [96])
    assert restore[2][1].tolist() == [64], restore[2][1]
    f.fill_missing(restore)
    f.check(restore)
    handles, _ = f.publish(restore, explicit_mappings=True)
    assert handles.tolist()[0] >= 0, handles
    f.evict([11])
    checks.append("partial_cpu_prefix_and_append")

    mixed = f.request([22, 11, 33], [64, 96, 32])
    assert mixed[2][1].tolist() == [64, 96, 0], mixed[2][1]
    assert mixed[2][3][0].item() == 64
    assert mixed[2][5][1].item() == 96
    f.fill_missing(mixed)
    f.check(mixed)
    checks.append("gpu_cpu_miss_mix")

    # A request that allocates but never commits is rolled back at the next
    # lookup: its unwritten pages must not be served as a GPU hit.
    grown = f.request([33], [96])
    assert grown[2][1].tolist() == [32]
    retried = f.request([33], [96])
    assert retried[2][1].tolist() == [32], retried[2][1]
    f.fill_missing(retried)
    f.check(retried)
    checks.append("uncommitted_request_rolled_back")

    # Queue writes on a non-default producer stream. Publication may read the
    # pages only after the producer finishes, even under allocation pressure.
    delayed = f.request([44], [96])
    producer = torch.cuda.Stream()
    producer.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(producer):
        dependency = f.fill_missing(delayed, delay=True)
        f.offload(delayed, dependency)
    pressure = f.request([55, 66, 77], [128, 128, 128])
    f.fill_missing(pressure)
    f.check(pressure)
    f.flush()
    f.evict([44])
    restored = f.request([44], [96])
    assert restored[2][1].tolist() == [96]
    f.check(restored)
    checks.append("producer_event_and_allocator_pressure")

    # A shorter history is recomputed, and its user is not published again.
    shorter = f.request([44], [64])
    assert shorter[2][1].tolist() == [0] and shorter[2][5].tolist() == [0], shorter[2]
    f.fill_missing(shorter)
    f.check(shorter)
    handles, _ = f.publish(shorter)
    assert handles.tolist() == [-1], handles
    checks.append("shrunk_history_recomputed_and_untrusted")

    final = f.request([88], [64])
    dependency = f.fill_missing(final, delay=True)
    f.offload(final, dependency)
    # No flush: shutdown drains the producer and the transfer itself.
    f.ops.shutdown_runtime(f.anchor)
    checks.append("shutdown_with_pending_publication")
    return checks


@torch.inference_mode()
def onboard_failure(f):
    f.publish(f.serve([5], [64]))
    f.evict([5])
    expect_error(lambda: f.request([5], [64]), "injected onboard failure")
    # The failed request's pages are rolled back, not served as a GPU hit.
    retry = f.request([5], [64])
    assert retry[2][3].tolist() == [0], retry[2][3]
    assert retry[2][5].tolist() == [64], retry[2][5]
    f.check(retry)
    return ["onboard_failure_rolled_back"]


@torch.inference_mode()
def onboard_stall(f):
    f.publish(f.serve([5], [64]))
    f.evict([5])
    expect_error(lambda: f.request([5], [64]), "injected stall")
    retry = f.request([5], [64])
    assert retry[2][3].tolist() == [0], retry[2][3]
    f.check(retry)
    # The stalled transfer's pages return once FlexKV reports it finished:
    # a batch that needs the whole cache must fit again.
    f.serve([61, 62, 63], [128, 128, 128])
    assert f.stats()[QUARANTINED] == 0, f.stats()
    return ["onboard_stall_quarantined_and_released"]


@torch.inference_mode()
def host_loss(f, server):
    f.publish(f.serve([8], [64]))
    f.evict([8])
    server.shutdown()
    # fail_open: the lookup's FlexKV error disables the CPU tier and the
    # request is served by recomputation.
    lost = f.request([8], [64])
    assert lost[2][5].tolist() == [0], lost[2][5]
    f.fill_missing(lost)
    f.check(lost)
    hit = f.request([8], [64])
    assert hit[2][1].tolist() == [64]
    f.check(hit)
    dependency = f.ops.request_finish(hit[4][0][0, 0, 0, 0, :])
    assert f.offload(hit, dependency).tolist() == [-1]
    # No onboard transfer is outstanding, so shutdown frees the storage
    # (compare host_loss_quarantine). The request tables are views of it.
    storage = hit[4][0].untyped_storage().data_ptr()
    del lost, hit, dependency
    gc.collect()
    f.ops.shutdown_runtime(f.anchor)
    state = cuda_block_state(storage)
    assert state != "active_allocated", state
    return ["host_loss_fail_open", "host_loss_shutdown_frees_storage"]


@torch.inference_mode()
def host_loss_fail_close(f, server):
    f.publish(f.serve([8], [64]))
    f.evict([8])
    f.serve([9], [64])
    # Users 11 and 12 hold three pages each; their first two are published.
    for uid in (11, 12):
        f.publish(f.serve([uid], [64]))
        f.serve([uid], [96])
    server.shutdown()
    # fail_close: any request that may need the CPU tier fails...
    expect_error(lambda: f.request([8], [64]), "Timed out")
    expect_error(lambda: f.request([8], [64]), "fail_close")
    # ...while GPU hits and never-published users are still served.
    hit = f.request([9], [64])
    assert hit[2][1].tolist() == [64]
    f.check(hit)
    f.serve([10], [64])
    # Without the CPU tier, eviction takes whole users: the three pages come
    # from user 11 (least recently used), and 12 stays a full GPU hit.
    f.serve([13, 14], [128, 32])
    expect_error(lambda: f.request([11], [96]), "fail_close")
    hit = f.request([12], [96])
    assert hit[2][1].tolist() == [96], hit[2][1]
    f.check(hit)
    f.ops.shutdown_runtime(f.anchor)
    return ["host_loss_fail_close", "host_loss_evicts_whole_users"]


def cuda_block_state(address):
    """State of the caching-allocator block that holds a device address."""
    for segment in torch.cuda.memory_snapshot():
        for block in segment["blocks"]:
            if block["address"] <= address < block["address"] + block["size"]:
                return block["state"]
    return None


@torch.inference_mode()
def host_loss_quarantine(f, server):
    served = f.serve([5], [64])
    storage = served[4][0].untyped_storage().data_ptr()
    f.publish(served)
    del served
    f.evict([5])
    f.publish(f.serve([6], [64]))
    f.evict([6])
    expect_error(lambda: f.request([5], [64]), "injected stall")
    assert f.stats()[QUARANTINED] == 1, f.stats()
    server.shutdown()
    # fail_open: the lookup's FlexKV error disables the CPU tier before the
    # stalled GET is seen to finish, and the request is recomputed...
    lost = f.request([6], [64])
    f.fill_missing(lost)
    f.check(lost)
    del lost
    stats = f.stats()
    assert stats[HOST_DISABLED] == 1 and stats[QUARANTINED] == 1, stats
    # ...so FlexKV may still write its pages: shutdown keeps the storage.
    f.ops.shutdown_runtime(f.anchor)
    gc.collect()
    state = cuda_block_state(storage)
    assert state == "active_allocated", state
    return ["host_loss_quarantine_keeps_storage"]


def run_threads(*targets):
    """Runs each target on its own thread and CUDA stream, like Triton model
    instances, and re-raises the first failure."""
    errors = []

    def wrap(target):
        def run():
            try:
                with torch.inference_mode(), torch.cuda.stream(torch.cuda.Stream()):
                    target()
            except BaseException as exc:  # noqa: BLE001 - re-raised below
                errors.append(exc)

        return run

    threads = [threading.Thread(target=wrap(target)) for target in targets]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    if errors:
        raise errors[0]


@torch.inference_mode()
def concurrency(f):
    checks = []
    base = f.stats()

    # Requests of different threads run at the same time on their own streams.
    both_open = threading.Barrier(2, timeout=30)

    def serve_open(ids):
        def run():
            request = f.request(ids, [64] * len(ids))
            both_open.wait()
            f.fill_missing(request)
            f.check(request)

        return run

    run_threads(serve_open([1, 2]), serve_open([3, 4]))
    assert f.stats()[USER_WAITS] == base[USER_WAITS], f.stats()
    checks.append("disjoint_requests_overlap")

    # A request for a user another request holds waits for its commit, then
    # reads the pages on its own stream only after the writer's kernels: the
    # delayed writes below land after the commit returns.
    writer_open = threading.Event()
    times = {}

    def writer():
        request = f.request([5], [64])
        writer_open.set()
        time.sleep(0.2)
        times["commit"] = time.monotonic()
        f.fill_missing(request, delay=True)

    def reader():
        writer_open.wait(30)
        request = f.request([5], [64])
        times["lookup"] = time.monotonic()
        assert request[2][1].tolist() == [64], request[2][1]
        f.check(request)

    run_threads(writer, reader)
    assert times["lookup"] > times["commit"], times
    assert f.stats()[USER_WAITS] == base[USER_WAITS] + 1, f.stats()
    checks.append("shared_user_waits_for_commit_and_kernels")

    # Pages freed while their last request's kernels still run are reused on
    # another stream only after those kernels: user 6's delayed writes must
    # not land in the pages of 7, 8 and 9, which need the whole cache.
    def recycle():
        request = f.request([6], [64])
        f.fill_missing(request, delay=True)

        def reuse():
            batch = f.request([7, 8, 9], [128, 128, 128])
            f.fill_missing(batch)
            torch.cuda.synchronize()
            f.check(batch)

        run_threads(reuse)

    run_threads(recycle)
    checks.append("cross_stream_page_reuse_waits")

    # A request that stops calling operators while another request needs its
    # users is revoked after request_timeout_ms (300 ms here); its next
    # operator fails.
    stalled, resume = threading.Event(), threading.Event()
    outcome = {}

    def stall():
        f.request([10], [64])  # allocated, never written or committed
        stalled.set()
        resume.wait(30)
        try:
            f.ops.request_finish(torch.ones(1, device="cuda"))
        except RuntimeError as exc:
            outcome["error"] = str(exc)

    def take_over():
        stalled.wait(30)
        started = time.monotonic()
        request = f.request([10], [64])
        outcome["waited"] = time.monotonic() - started
        assert request[2][1].tolist() == [0], request[2][1]  # rolled back, not a hit
        f.fill_missing(request)
        f.check(request)
        resume.set()

    run_threads(stall, take_over)
    assert outcome["waited"] >= 0.25, outcome
    assert "request_timeout_ms" in outcome.get("error", ""), outcome
    assert f.stats()[REVOKED] == base[REVOKED] + 1, f.stats()
    checks.append("stalled_request_rolled_back")

    # A revoked request may be slow rather than failed. Pages it may still
    # write stay out of use until its thread is back: its late writes for
    # user 41 must not land in the pages of 42-44, which need the whole cache.
    f.evict([8, 9, 10])
    revoked_before = f.stats()[REVOKED]
    slow_open, slow_done = threading.Event(), threading.Event()
    outcome = {}

    def slow():
        request = f.request([41], [128])  # 4 pages, not written yet
        slow_open.set()
        deadline = time.monotonic() + 30
        while f.stats()[REVOKED] == revoked_before:
            assert time.monotonic() < deadline, "the slow request was never revoked"
            time.sleep(0.01)
        time.sleep(0.2)  # its model writes the pages late
        try:
            f.fill_missing(request)
        except RuntimeError as exc:
            outcome["slow"] = str(exc)
        torch.cuda.current_stream().synchronize()
        slow_done.set()

    def grow():
        slow_open.wait(30)
        batch = f.request([42, 43, 44], [128, 128, 128])
        f.fill_missing(batch)
        slow_done.wait(30)
        torch.cuda.synchronize()
        f.check(batch)

    run_threads(slow, grow)
    assert "request_timeout_ms" in outcome.get("slow", ""), outcome
    checks.append("revoked_request_late_writes_isolated")

    # A batch that needs pages of users a running request holds waits for
    # that request to commit.
    held = threading.Event()
    times = {}

    def holder():
        request = f.request([11, 12], [128, 128])  # 8 of the 12 pages
        held.set()
        time.sleep(0.2)
        times["commit"] = time.monotonic()
        f.fill_missing(request)

    def grower():
        held.wait(30)
        request = f.request([13, 14], [128, 128])
        times["allocated"] = time.monotonic()
        f.fill_missing(request)
        f.check(request)

    run_threads(holder, grower)
    assert times["allocated"] > times["commit"], times
    checks.append("capacity_waits_for_running_request")

    # Two requests that each need pages of the other's users cannot both
    # proceed: the second to wait fails at once instead of timing out.
    f.evict(list(range(1, 15)))
    f.serve([21, 22], [96, 96])
    f.serve([23, 24], [96, 96])  # 12 of 12 pages
    looked_up = threading.Barrier(2, timeout=30)
    outcome = {}

    def grow(name, ids, delay):
        def run():
            ids_t, lengths = torch.tensor(ids), torch.tensor([128, 128])
            lookup = f.ops.lookup(ids_t, lengths, ids_t)
            looked_up.wait()
            time.sleep(delay)
            started = time.monotonic()
            try:
                allocation = f.ops.allocate(ids_t, lengths, lookup[1], lookup[5])
            except RuntimeError as exc:
                outcome[name] = (str(exc), time.monotonic() - started)
                return
            outcome[name] = ("allocated", time.monotonic() - started)
            request = f.onboard(ids_t, lengths, lookup, allocation)
            f.fill_missing(request)
            f.check(request)

        return run

    run_threads(grow("first", [21, 22], 0.0), grow("second", [23, 24], 0.2))
    assert outcome["first"][0] == "allocated", outcome
    assert (
        "cache_capacity_busy" in outcome["second"][0] and outcome["second"][1] < 1.0
    ), outcome
    checks.append("mutual_capacity_wait_fails_fast")
    return checks


def run_scenario(args):
    os.environ.pop("KVCACHE_MANAGER_OPS_LIB_DIR", None)
    os.environ["KVCACHE_MANAGER_OPS_LIB"] = str(args.library.resolve())
    faults, extra = SCENARIOS[args.scenario]
    if faults:
        os.environ["KVCACHE_MANAGER_FAULTS"] = faults
    torch.ops.load_library(str(args.library.resolve()))
    assert torch.cuda.is_available(), "CUDA required"
    args.output.mkdir(parents=True, exist_ok=True)
    result = {"scenario": args.scenario, "checks": []}
    server = f = None
    try:
        with tempfile.TemporaryDirectory(prefix="recsys-kv-") as directory:
            server = start_server(Path(directory), extra)
            f = Fixture()
            if args.scenario.startswith("host_loss"):
                result["checks"] += globals()[args.scenario](f, server)
                server = None
            else:
                result["checks"] += globals()[args.scenario](f)
            result["passed"] = True
    except BaseException as exc:
        result.update(passed=False, error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        if f is not None:
            try:
                f.ops.shutdown_runtime(f.anchor)
            except BaseException as exc:
                result.update(passed=False, cleanup_error=f"runtime shutdown: {exc}")
        if server is not None:
            server.shutdown()
        (args.output / "result.json").write_text(json.dumps(result, indent=2) + "\n")
        print(json.dumps(result, indent=2), flush=True)
    if not result.get("passed"):
        raise SystemExit(1)


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--library", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--scenario", default="lifecycle", choices=sorted(SCENARIOS))
    run_scenario(parser.parse_args())


# --------------------------------------------------------------------------
# pytest entry point: one subprocess per scenario.
# --------------------------------------------------------------------------


def _library():
    path = os.environ.get("KVCACHE_MANAGER_OPS_LIB")
    if path:
        return Path(path)
    return Path(__file__).resolve().parents[1] / "build" / "kvcache_manager_ops.so"


try:
    import pytest
except ImportError:  # running as a script
    pytest = None

if pytest is not None:

    @pytest.mark.parametrize("scenario", sorted(SCENARIOS))
    def test_runtime(scenario, tmp_path):
        # KVCACHE_TEST_REQUIRE=1 (CI) fails instead of skipping.
        missing = (
            pytest.fail
            if os.environ.get("KVCACHE_TEST_REQUIRE") == "1"
            else pytest.skip
        )
        library = _library()
        if not torch.cuda.is_available() or not library.exists():
            missing(
                "needs CUDA and a built kvcache_manager_ops.so (KVCACHE_MANAGER_OPS_LIB)"
            )
        try:
            import flexkv  # noqa: F401
        except ImportError as exc:
            missing(f"needs FlexKV: {exc}")
        command = [
            sys.executable,
            __file__,
            "--library",
            str(library),
            "--output",
            str(tmp_path),
            "--scenario",
            scenario,
        ]
        # Own session and a log file: FlexKV server children orphaned by a
        # failed scenario are killed instead of holding a pipe open.
        log = tmp_path / "scenario.log"
        with log.open("w") as output:
            process = subprocess.Popen(
                command, stdout=output, stderr=subprocess.STDOUT, start_new_session=True
            )
            try:
                returncode = process.wait(timeout=900)
            except subprocess.TimeoutExpired:
                returncode = "timed out after 900 s"
            finally:
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
        assert returncode == 0, f"exit {returncode}\n" + log.read_text()[-8000:]


if __name__ == "__main__":
    main()
