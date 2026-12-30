# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Row exchange, host transfers and scheduling of initialization and gather."""

from __future__ import annotations

import pytest
import torch
from dynamicemb.lookup.prefetch_executor import (
    GatherMode,
    GatherPlan,
    InitializationPlan,
    PrefetchConfig,
    PrefetchExecutor,
    PrefetchStreams,
)
from dynamicemb.state.exchange import CacheRefill, CacheWriteback, ExchangePlan, RowExchange

from dynamicemb_extensions import FlatTablesView, exchange_flat_table_rows
from buffer_helpers import make, idx

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


def test_prefetch_streams_are_lazy_and_reused():
    device = torch.device("cuda", torch.cuda.current_device())
    streams = PrefetchStreams(device)
    assert streams.num_sms == torch.cuda.get_device_properties(device).multi_processor_count
    assert "auxiliary_stream" not in vars(streams)
    assert "refill_stream" not in vars(streams)
    auxiliary = streams.auxiliary_stream
    refill = streams.refill_stream
    assert streams.auxiliary_stream is auxiliary
    assert streams.refill_stream is refill
    assert auxiliary != refill
    assert auxiliary.device == refill.device == device
    # Rotate through the ordinary PyTorch pool after the internal streams exist.
    pooled = {torch.cuda.Stream(device=device).cuda_stream for _ in range(96)}
    assert auxiliary.cuda_stream not in pooled
    assert refill.cuda_stream not in pooled
    other = PrefetchStreams(device)
    assert len({s.cuda_stream for s in (
        auxiliary, refill, other.auxiliary_stream, other.refill_stream,
    )}) == 4


def test_prefetch_config_checks_wait_only_when_pdl_is_enabled(monkeypatch):
    monkeypatch.delenv("DYNAMICEMB_SEQUENCE_PDL", raising=False)
    monkeypatch.setenv("DYNAMICEMB_PDL_COMBINED_WAIT", "invalid")
    assert PrefetchConfig.from_env().gather_mode is GatherMode.AUXILIARY_STREAM
    monkeypatch.setenv("DYNAMICEMB_SEQUENCE_PDL", "1")
    with pytest.raises(ValueError, match="DYNAMICEMB_PDL_COMBINED_WAIT"):
        PrefetchConfig.from_env()
    monkeypatch.delenv("DYNAMICEMB_PDL_COMBINED_WAIT")
    assert PrefetchConfig.from_env().gather_mode is GatherMode.PDL_HOST_WAIT


def test_explicit_prefetch_uses_separate_refill_by_default(monkeypatch):
    monkeypatch.delenv("DYNAMICEMB_PREFETCH_REFILL_STREAM", raising=False)
    assert PrefetchConfig.from_env().use_refill_stream
    monkeypatch.setenv("DYNAMICEMB_PREFETCH_REFILL_STREAM", "0")
    assert not PrefetchConfig.from_env().use_refill_stream


@pytest.mark.parametrize(
    "exchange_bytes, fresh, deferred, expected",
    [
        (None, False, False, 40),
        (None, False, True, 320),
        (0, True, False, 17),
        (0, False, False, 0),
        (1999, False, True, 0),
        (2000, False, True, 320),
        (3199, False, False, 0),
        (3200, False, False, 640),
        (15999, False, False, 640),
        (16000, False, False, 40),
        (16000, False, True, 320),
        (16000, True, True, 17),
    ],
)
def test_auxiliary_gather_blocks(exchange_bytes, fresh, deferred, expected):
    config = PrefetchConfig(fresh_gather_max_blocks=17)
    assert config.auxiliary_gather_blocks(
        80,
        has_fresh_rows=fresh,
        has_deferred_writeback=deferred,
        num_output_rows=100,
        exchange_bytes=exchange_bytes,
    ) == expected


def make_executor(cache, storage, *, explicit_prefetch=False, refill_stream=None):
    return PrefetchExecutor(
        RowExchange(storage, cache, explicit_prefetch=explicit_prefetch), None, None,
        config=PrefetchConfig.from_env(),
        streams=PrefetchStreams(cache.device),
        refill_stream=refill_stream,
    )


@pytest.mark.parametrize("num_reads,num_victims", [(3, 1), (1, 3)])
def test_sequence_exchange_bytes(num_reads, num_victims):
    cache = make("fixed", (8,), (128,), (384,))
    executor = make_executor(cache, cache)
    slots = idx([0, 1, 2, -1])
    tids = torch.zeros_like(slots)
    reverse = idx([1, 1, 0, 2, 3])
    output = torch.empty((reverse.numel(), 128), device=cache.device)
    gather = GatherPlan(slots, tids, reverse, output)
    read_rows = idx([*range(num_reads), -1])
    plan = ExchangePlan(
        CacheRefill(read_rows, read_rows, tids[:num_reads + 1], num_reads),
        CacheWriteback(slots[:num_victims], tids[:num_victims], cache.tensor(0)[:num_victims]),
    )
    # The larger direction includes both Adam moments. Missing rows are
    # counted by num_reads without inspecting the device-side mask.
    assert executor._sequence_exchange_bytes(gather, plan) == 3 * 384 * 4
    assert executor._sequence_exchange_bytes(gather, None) == 0
    unique = GatherPlan(slots, tids, None, output[:slots.numel()])
    assert executor._sequence_exchange_bytes(unique, plan) is None
    mixed = make("fixed", (8, 8), (64, 128), (192, 384))
    assert make_executor(mixed, mixed)._sequence_exchange_bytes(gather, plan) is None


def exchange_rows(
    storage,
    cache,
    rows,
    tids,
    slots,
    write_rows,
    write_tids,
    values,
    *,
    num_reads=None,
    **kwargs,
):
    # These tests exercise the transfer directly, including skipped rows.
    plan = ExchangePlan(
        CacheRefill(rows, slots, tids, rows.numel() if num_reads is None else num_reads),
        CacheWriteback(write_rows, write_tids, values),
    )
    RowExchange(storage, cache).submit(plan, **kwargs)


@pytest.mark.parametrize("dim", [7, 128])
def test_sequence_hits_join_the_producer_before_cache_reuse(dim):
    cache = make("fixed", (2,), (dim,), (dim,))
    producer = torch.cuda.Stream()
    producer.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(producer):
        slots, tids = idx([0, -1]), idx([0, 0])
        # More output rows than fit in one grid, including repeated hits and misses.
        n = 32769
        reverse = torch.arange(n, device="cuda") % 2
        output = torch.full((n, dim), -1.0, device="cuda")
        cache.tensor(0)[0].fill_(3.0)
        make_executor(cache, cache).submit(
            gather=GatherPlan(slots, tids, reverse, output)
        )
        cache.tensor(0)[0].zero_()
    torch.cuda.current_stream().wait_stream(producer)
    assert (output[::2] == 3.0).all()
    assert (output[1::2] == -1.0).all()


@pytest.mark.parametrize("dim", [7, 128])
@pytest.mark.parametrize("fill_miss", [False, True])
def test_pdl_sequence_only_reads_pinned_hits(dim, fill_miss, monkeypatch):
    monkeypatch.setenv("DYNAMICEMB_SEQUENCE_PDL", "1")
    cache = make("fixed", (2,), (dim,), (dim,))
    storage = make("fixed", (1,), (dim,), (dim,))
    producer = torch.cuda.Stream()
    producer.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(producer):
        storage.tensor(0).fill_(5)
        cache.tensor(0).fill_(3)
        reverse = torch.arange(32769, device="cuda") % 2
        output = torch.full((reverse.numel(), dim), -7.0, device="cuda")
        sequence = GatherPlan(idx([0, -1]), idx([0, 0]), reverse, output)
        empty = idx([])
        rows = idx([0]) if fill_miss else empty
        executor = make_executor(cache, storage)
        executor.submit(
            exchange=ExchangePlan(
                CacheRefill(rows, rows + 1, rows, rows.numel()),
                CacheWriteback(empty, empty, output[:0]),
            ),
            gather=sequence,
        )
        assert "auxiliary_stream" not in vars(executor.streams)
        cache.tensor(0)[0].zero_()
    torch.cuda.current_stream().wait_stream(producer)
    assert (output[::2] == 3).all()
    assert (output[1::2] == -7).all()
    assert (cache.tensor(0)[1] == (5 if fill_miss else 3)).all()


@pytest.mark.parametrize(
    "emb_dims, value_dims",
    [
        ((4, 8), (12, 8)),  # rows that fit the registers of a warp
        ((4, 520), (12, 520)),  # a row too wide for them: copied one by one
        ((3, 8), (5, 8)),  # not a multiple of 4: copied element by element
    ],
)
def test_exchange_preserves_skipped_rows_and_writes_victims(emb_dims, value_dims):
    storage = make("host", (200, 300), emb_dims, value_dims)
    cache = make("fixed", (60, 70), emb_dims, value_dims)
    assert storage.same_layout_as(cache)
    assert not storage.same_layout_as(make("fixed", (60, 70), (4, 8), (8 + value_dims[0], 8)))
    for t in range(2):
        storage.store(
            t,
            idx(range(storage.num_rows(t))),
            torch.randn(storage.num_rows(t), value_dims[t], device="cuda"),
        )
    before = [storage.load(t, idx(range(storage.num_rows(t)))).clone() for t in range(2)]

    # 20 rows to read (some skipped with -1) from the first 100 rows of storage, into
    # distinct slots of the cache, and 20 rows to write back to the rows from 100 on
    # (some skipped), so no row is both read and written.
    gen = torch.Generator().manual_seed(0)
    read_tids = (torch.rand(20, generator=gen) < 0.5).long().cuda()
    read_rows = torch.randperm(100, generator=gen)[:20].cuda()
    read_rows[::7] = -1
    cache_slots = torch.randperm(60, generator=gen)[:20].cuda()
    write_tids = (torch.rand(20, generator=gen) < 0.5).long().cuda()
    write_rows = (100 + torch.randperm(100, generator=gen)[:20]).cuda()
    write_rows[3::5] = -1
    padded = torch.randn(20, storage.max_value_dim, device="cuda")
    exchange_rows(
        storage,
        cache,
        read_rows,
        read_tids,
        cache_slots,
        write_rows,
        write_tids,
        padded,
        num_reads=17,
    )
    torch.cuda.synchronize()

    expect_storage = [b.clone() for b in before]
    for i in range(20):
        t = int(write_tids[i])
        r = int(write_rows[i])
        if r < 0:
            continue
        e = emb_dims[t]
        row = padded[i]
        expect_storage[t][r] = torch.cat(
            [
                row[:e],
                row[storage.max_emb_dim : storage.max_emb_dim + value_dims[t] - e],
            ]
        )
    for t in range(2):
        torch.testing.assert_close(
            storage.load(t, idx(range(storage.num_rows(t)))), expect_storage[t]
        )
    for i in range(20):
        t = int(read_tids[i])
        r = int(read_rows[i])
        if r < 0:
            continue
        torch.testing.assert_close(cache.load(t, idx([int(cache_slots[i])]))[0], before[t][r])


@pytest.mark.parametrize("value_dim", [128, 384])
@pytest.mark.parametrize("schedule", ["serial", "side", "pdl"])
def test_host_writeback_across_chunks_after_growth(value_dim, schedule, monkeypatch):
    """Distinct streams, negative rows, sequence hits, and full optimizer payloads."""
    monkeypatch.setenv("DYNAMICEMB_HOST_WRITEBACK", "1")
    monkeypatch.setenv("DYNAMICEMB_SEQUENCE_PDL", "1" if schedule == "pdl" else "0")
    # End with a partial chunk. The larger payload also reuses the staging window.
    chunk = (8 << 20) // (value_dim * 4)
    n = chunk * (2 if value_dim == 128 else 16) + 19
    storage = make("host", (8, n), (128, 128), (value_dim, value_dim))
    cache = make("fixed", (8, 8), (128, 128), (value_dim, value_dim))
    assert storage.grow_to(0, n)
    rows = torch.arange(n, device="cuda")
    tids = rows % 2
    # Read untouched rows; the evicted payload goes back to distinct rows.
    writes = rows.clone()
    writes[0:2] = -1
    values = torch.randn(n, value_dim, device="cuda")
    source = torch.randn(2, value_dim, device="cuda")
    hit = torch.randn(2, value_dim, device="cuda")
    for t in range(2):
        storage.store(t, idx([t]), source[t : t + 1])
        cache.store(t, idx([1]), hit[t : t + 1])
    output = torch.full((3, 128), -7.0, device="cuda")
    sequence = GatherPlan(idx([1, -1]), idx([1, 0]), idx([0, 1, 0]), output)
    producer = torch.cuda.Stream()
    producer.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(producer):
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as prof:
            read_rows = idx([0, 1, -1])
            read_tids = idx([0, 1, 0])
            slots = idx([0, 0, 2])
            if schedule == "serial":
                exchange_rows(
                    storage,
                    cache,
                    read_rows,
                    read_tids,
                    slots,
                    writes,
                    tids,
                    values,
                    num_reads=2,
                    gather=sequence,
                )
            else:
                make_executor(cache, storage).submit(
                    exchange=ExchangePlan(
                        CacheRefill(read_rows, slots, read_tids, 2),
                        CacheWriteback(writes, tids, values),
                    ),
                    gather=sequence,
                )
    ran_on_host = "dynamicemb::host_writeback" in {event.key for event in prof.key_averages()}
    assert ran_on_host == (torch.get_num_threads() >= 4)
    torch.cuda.current_stream().wait_stream(producer)
    for t in range(2):
        selected = rows[(tids == t) & (writes >= 0)]
        torch.testing.assert_close(storage.load(t, selected), values[selected], rtol=0, atol=0)
        torch.testing.assert_close(storage.load(t, idx([t])), source[t : t + 1], rtol=0, atol=0)
        torch.testing.assert_close(cache.load(t, idx([0])), source[t : t + 1], rtol=0, atol=0)
    torch.testing.assert_close(output[[0, 2]], hit[1, :128].expand(2, -1))
    assert (output[1] == -7).all()


@pytest.mark.parametrize("next_access", ["exchange", "grow", "export"])
def test_background_writeback_is_visible_to_next_backing_access(monkeypatch, next_access):
    from threading import Event

    monkeypatch.setenv("DYNAMICEMB_BACKGROUND_WRITEBACK", "1")
    monkeypatch.setenv("DYNAMICEMB_HOST_WRITEBACK", "1")
    if torch.get_num_threads() < 4:
        pytest.skip("host writeback requires four scatter workers")
    n = (8 << 20) // 512 + 1
    storage = make("host", (n,), (128,), (128,))
    cache = make("fixed", (2,), (128,), (128,))
    rows = torch.arange(n, device="cuda")
    tids = torch.zeros_like(rows)
    values = torch.randn(n, 128, device="cuda")
    started, release = Event(), Event()
    run = storage.host_writeback._run

    def delayed(finish):
        started.set()
        assert release.wait(20)
        run(finish)

    monkeypatch.setattr(storage.host_writeback, "_run", delayed)
    consumer = torch.cuda.Stream()
    try:
        exchange_rows(
            storage,
            cache,
            rows[:0],
            tids[:0],
            rows[:0],
            rows,
            tids,
            values,
        )
        assert started.wait(5)
        assert not storage.host_writeback._pending.done()
        consumer.wait_stream(torch.cuda.current_stream())
    finally:
        release.set()
    with torch.cuda.stream(consumer):
        if next_access == "grow":
            assert storage.grow_to(0, n + 3)
        elif next_access == "export":
            exported = storage.tensor(0)
            assert not storage.host_writeback.use_background(True)
            torch.testing.assert_close(exported, values, rtol=0, atol=0)
        # The just-evicted last row is immediately requested on another stream.
        exchange_rows(
            storage,
            cache,
            rows[-1:],
            tids[:1],
            rows[:1],
            rows[:0],
            tids[:0],
            values[:0],
        )
        torch.testing.assert_close(cache.load(0, rows[:1]), values[-1:], rtol=0, atol=0)
    torch.cuda.current_stream().wait_stream(consumer)


def test_background_writeback_failure_surfaces_before_backing_read(monkeypatch):
    monkeypatch.setenv("DYNAMICEMB_BACKGROUND_WRITEBACK", "1")
    monkeypatch.setenv("DYNAMICEMB_HOST_WRITEBACK", "1")
    if torch.get_num_threads() < 4:
        pytest.skip("host writeback requires four scatter workers")
    n = (8 << 20) // 512
    storage = make("host", (n,), (128,), (128,))
    cache = make("fixed", (2,), (128,), (128,))
    rows = torch.arange(n, device="cuda")
    tids = torch.zeros_like(rows)
    values = torch.zeros(n, 128, device="cuda")
    rows[-1] = n
    exchange_rows(
        storage,
        cache,
        rows[:0],
        tids[:0],
        rows[:0],
        rows,
        tids,
        values,
    )
    for _ in range(2):
        with pytest.raises(RuntimeError, match="outside its table"):
            storage.load(0, tids[:1])


def test_host_writeback_auto_selects_narrow_rows(monkeypatch):
    monkeypatch.delenv("DYNAMICEMB_HOST_WRITEBACK", raising=False)
    storage = make("host", (8,), (128,), (128,))
    wide = make("host", (8,), (128,), (384,))
    assert storage.host_writeback.tables_for(False)
    assert wide.host_writeback.tables_for(True)
    assert not wide.host_writeback.tables_for(False)
    monkeypatch.setenv("DYNAMICEMB_HOST_WRITEBACK", "0")
    assert not make("host", (8,), (128,), (128,)).host_writeback.tables_for(True)
    assert storage.grow_to(0, 16)
    table = storage.host_writeback.tables_for(True)[0]
    assert table.shape == (16, 128) and table.data_ptr() == storage.tensor(0).data_ptr()


def test_host_writeback_graph_replays_changed_victims():
    n = 16384
    storage = make("host", (n,), (128,), (128,))
    cache = make("fixed", (1,), (128,), (128,))
    rows = torch.arange(n, device="cuda")
    tids = torch.zeros_like(rows)
    values = torch.ones(n, 128, device="cuda")
    empty = rows[:0]
    exchange_rows(storage, cache, empty, empty, empty, rows, tids, values)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        exchange_rows(storage, cache, empty, empty, empty, rows, tids, values)
    values.fill_(3)
    graph.replay()
    torch.testing.assert_close(storage.load(0, rows), values, rtol=0, atol=0)


@pytest.mark.parametrize("policy", ["base", "thp"])
@pytest.mark.parametrize("region_bytes", [4096, 512 << 10, 2 << 20])
def test_exchange_across_regions_after_host_growth(policy, region_bytes, monkeypatch):
    monkeypatch.setenv("DYNAMICEMB_HOST_PAGE_POLICY", policy)
    # A 4100-byte row straddles base pages. Read rows straddling a 2 MiB
    # boundary as well, including one in the newly mapped tail.
    width = 1025
    storage = make("host", (1024,), (width,), (width,))
    cache = make("fixed", (4,), (width,), (width,))
    initial = torch.randn(1024, width, device="cuda")
    storage.tensor(0).copy_(initial)
    assert storage.grow_to(0, 2048)
    tail = torch.randn_like(initial)
    storage.tensor(0)[1024:].copy_(tail)
    address = storage.tensor(0).data_ptr()
    row_bytes = width * initial.element_size()

    def crossing(start):
        boundary = ((address + start * row_bytes) // (2 << 20) + 1) * (2 << 20)
        if (boundary - address) % row_bytes == 0:
            boundary += 2 << 20
        return (boundary - address) // row_bytes

    prefix_row, tail_row = crossing(0), crossing(1024)
    write = torch.randn(2, width, device="cuda")
    exchange_rows(
        storage,
        cache,
        idx([prefix_row, tail_row]),
        idx([0, 0]),
        idx([0, 1]),
        idx([1023, 2047]),
        idx([0, 0]),
        write,
        region_bytes=region_bytes,
    )
    torch.testing.assert_close(cache.tensor(0)[0], initial[prefix_row], rtol=0, atol=0)
    torch.testing.assert_close(cache.tensor(0)[1], tail[tail_row - 1024], rtol=0, atol=0)
    torch.testing.assert_close(storage.tensor(0)[idx([1023, 2047])], write, rtol=0, atol=0)


@pytest.mark.parametrize("dim", [7, 128])
@pytest.mark.parametrize("exchange_active", [False, True])
@pytest.mark.parametrize(
    "wait,mode",
    [
        (None, GatherMode.AUXILIARY_STREAM),
        ("host", GatherMode.PDL_HOST_WAIT),
        ("event", GatherMode.PDL_EVENT_WAIT),
        ("before", GatherMode.PDL_WAIT_BEFORE_EXCHANGE),
    ],
)
def test_gather_waits_for_fresh_rows(dim, exchange_active, wait, mode, monkeypatch):
    monkeypatch.setenv("DYNAMICEMB_SEQUENCE_PDL", "0" if wait is None else "1")
    if wait is not None:
        monkeypatch.setenv("DYNAMICEMB_PDL_COMBINED_WAIT", wait)
    # The gather reads one hit and the freshly initialized slots, skipping
    # the last slot even if a concurrent exchange fills it from backing.
    n = 8192
    cache = make("fixed", (n + 2,), (dim,), (3 * dim,))
    storage = make("fixed", (1,), (dim,), (3 * dim,))
    storage.tensor(0).fill_(13)
    slots = torch.arange(n + 2, device=cache.device)
    fresh = slots[1:-1]
    tids = torch.zeros_like(slots)
    visible = slots.clone()
    visible[-1] = -1
    reverse = slots.flip(0).repeat(3)
    empty = slots[:0]
    read = slots[:1] if exchange_active else empty
    for mean in (3.0, -2.0):
        cache.tensor(0).fill_(-9)
        output = torch.full((reverse.numel(), dim), -17.0, device=cache.device)
        rows = torch.zeros((n, 3 * dim), device=cache.device)
        rows[:, :dim].fill_(mean)

        order = []

        def initialize(plan):
            order.append(("fresh", torch.cuda.current_stream()))
            torch.cuda._sleep(2_000_000)
            cache.store_from_padded(plan.cache_slots, plan.table_ids, rows)

        def initialize_rejected():
            order.append(("rejected", torch.cuda.current_stream()))

        executor = make_executor(cache, storage)
        assert executor.config.gather_mode is mode
        monkeypatch.setattr(executor, "initialize_cache_rows", initialize)
        executor.submit(
            exchange=ExchangePlan(
                CacheRefill(read, slots[-1:] if exchange_active else empty, read, read.numel()),
                CacheWriteback(empty, empty, cache.tensor(0)[:0]),
            ),
            initialization=InitializationPlan(fresh, tids[1:-1], fresh),
            gather=GatherPlan(visible, tids, reverse, output),
            initialize_rejected=initialize_rejected,
        )
        auxiliary = executor.streams.auxiliary_stream
        assert order == [("fresh", auxiliary), ("rejected", auxiliary)]
        expected = torch.full_like(output, mean)
        expected[reverse == 0] = -9
        expected[reverse == n + 1] = -17
        torch.testing.assert_close(output, expected, atol=0, rtol=0)
        assert torch.count_nonzero(cache.tensor(0)[1:-1, dim:]) == 0
        assert (cache.tensor(0)[-1] == (13 if exchange_active else -9)).all()


@pytest.mark.parametrize(
    "mode,explicit_prefetch,background,num_reads,use_cpu",
    [
        ("auto", True, True, 16384, True),
        ("auto", False, True, 16384, False),
        ("auto", True, False, 16384, True),
        ("auto", True, True, 16383, False),
        ("cpu", False, False, 16384, True),
        ("gpu", True, True, 16384, False),
    ],
)
def test_exchange_selects_host_reader_per_batch(
    monkeypatch, mode, explicit_prefetch, background, num_reads, use_cpu
):
    # A 128-float row reaches the 8 MiB threshold at 16,384 backing reads.
    monkeypatch.setenv("DYNAMICEMB_HOST_READ", mode)
    monkeypatch.setenv("DYNAMICEMB_HOST_WRITEBACK", "1")
    monkeypatch.setenv("DYNAMICEMB_BACKGROUND_WRITEBACK", str(int(background)))
    storage = make("host", (8,), (128,), (128,))
    cache = make("fixed", (8,), (128,), (128,))
    reader = object()
    monkeypatch.setattr(storage.host_reader, "get_or_create", lambda dest: reader)
    exchange = RowExchange(storage, cache, explicit_prefetch=explicit_prefetch)
    assert storage.host_writeback.use_background(explicit_prefetch) is background
    assert exchange._select_host_reader(num_reads) is (reader if use_cpu else None)


@pytest.mark.parametrize("value_dim", [128, 384])
def test_explicit_cpu_exchange_then_inline_on_same_table(monkeypatch, value_dim):
    import os
    from dynamicemb.state import host_row_io

    for name in ("HOST_READ", "HOST_WRITEBACK", "BACKGROUND_WRITEBACK"):
        monkeypatch.delenv("DYNAMICEMB_" + name, raising=False)
    monkeypatch.setattr(host_row_io, "gather_cores", lambda device: [min(os.sched_getaffinity(0))])
    n = 16384
    storage = make("host", (2 * n,), (128,), (value_dim,))
    cache = make("fixed", (n,), (128,), (value_dim,))
    writer = storage.host_writeback
    expected = torch.randn(n, value_dim, device="cuda")
    victims = torch.randn_like(expected)
    rows = torch.arange(n, device="cuda")
    tids = torch.zeros_like(rows)
    # Borrow the view internally. Exporting a persistent alias disables background writes.
    storage.store_from_padded(rows, tids, expected)
    explicit = RowExchange(storage, cache, explicit_prefetch=True)
    inline = RowExchange(storage, cache)
    assert writer.use_background(True) and not writer.use_background(False)
    assert writer.tables_for(True)
    assert inline._select_host_reader(n) is None
    assert bool(writer.tables_for(False)) == (value_dim == 128)
    plan = ExchangePlan(
        CacheRefill(rows, rows, tids, n),
        CacheWriteback(rows + n, tids, victims),
    )
    plan, reader = explicit.prepare(plan)
    assert reader is not None
    explicit.submit(plan, host_reader=reader)
    if torch.get_num_threads() >= 4:
        assert writer._pending is not None
    torch.testing.assert_close(cache.tensor(0), expected, rtol=0, atol=0)
    # Forward uses GPU reads and must join the preceding batch's CPU scatter.
    inline.submit(ExchangePlan(
        CacheRefill(rows + n, rows, tids, n),
        CacheWriteback(rows[:0], tids[:0], victims[:0]),
    ))
    assert writer._pending is None
    torch.testing.assert_close(cache.tensor(0), victims, rtol=0, atol=0)


@pytest.mark.parametrize("cache_kind", ["fixed", "device"])
def test_chunked_host_read_preserves_skipped_slots_and_grown_rows(monkeypatch, cache_kind):
    from dynamicemb.state import host_row_io

    # This tests row movement and stream ordering even on small CPU allocations.
    import os

    monkeypatch.setattr(host_row_io, "gather_cores", lambda device: [min(os.sched_getaffinity(0))])
    monkeypatch.setenv("DYNAMICEMB_HOST_READ", "cpu")
    n = 65539  # two complete chunks and a partial one that reuses the first buffer
    st = make("host", rows=(n - 7,), emb_dims=(128,), value_dims=(128,))
    cache = make(cache_kind, rows=(n,), emb_dims=(128,), value_dims=(128,))
    ids = torch.arange(n, device="cuda")
    tids = torch.zeros_like(ids)
    skipped = ids % 11 == 0
    rr = torch.where(skipped, -1, ids)
    cache.tensor(0).fill_(-1)
    st.tensor(0).copy_(ids[: n - 7, None].float())
    exchange = RowExchange(st, cache, explicit_prefetch=True)
    for length in (n - 7, n):
        if length == n:
            assert st.grow_to(0, n)
            st.tensor(0)[-7:].copy_(ids[-7:, None].float())
        reader = exchange._select_host_reader(length)
        assert reader is not None
        empty = tids[:0]
        values = torch.empty((0, 128), device="cuda")
        exchange_rows(
            st,
            cache,
            rr[:length],
            tids[:length],
            ids[:length],
            empty,
            empty,
            values,
            num_reads=length - (length + 10) // 11,
            host_reader=reader,
        )
        expected = rr[:length, None].expand(-1, 128)
        assert torch.equal(cache.tensor(0)[:length], expected)
    if cache_kind == "device":
        assert cache.grow_to(0, n + 1)
        assert exchange._select_host_reader(n) is not reader


@pytest.mark.parametrize("background", [False, True])
def test_deferred_writeback_runs_once_after_auxiliary_failure(monkeypatch, background):
    """A failed initializer must not strand the victim snapshot or drop its writer."""
    from dynamicemb.state import exchange

    monkeypatch.setenv("DYNAMICEMB_BACKGROUND_WRITEBACK", str(int(background)))
    storage = make("host")
    cache = make()
    executor = make_executor(cache, storage)
    empty = idx([])
    plan = ExchangePlan(
        CacheRefill(empty, empty, empty, 0),
        CacheWriteback(idx([1]), idx([0]), torch.zeros(1, 12, device="cuda")),
    )
    order = []

    def transfer(*args, **kwargs):
        assert kwargs["defer_host_writeback"]
        order.append("exchange")
        return lambda: order.append("writeback")

    def fail():
        order.append("initialize")
        raise RuntimeError("initializer failed")

    monkeypatch.setattr(exchange, "_exchange_rows", transfer)
    with pytest.raises(RuntimeError, match="initializer failed"):
        executor.submit(exchange=plan, initialize_rejected=fail)
    storage.wait_for_writeback()
    assert order == ["exchange", "initialize", "writeback"]


def test_exchange_rejects_invalid_write_values():
    storage, cache = make(), make()
    empty, row = idx([]), idx([0])
    args = (
        storage.flat_tables_view(),
        cache.flat_tables_view(),
        empty,
        empty,
        empty,
        row,
        row,
    )
    values = torch.empty(
        1, 2 * storage.max_value_dim, device="cuda", dtype=storage.dtype
    )
    with pytest.raises(RuntimeError, match="contiguous columns"):
        exchange_flat_table_rows(*args, values[:, ::2])
    # Table 0 has 12 elements, but its 8 state elements start at column 8.
    with pytest.raises(RuntimeError, match="at least 16 columns"):
        exchange_flat_table_rows(*args, values[:, :12])
    with pytest.raises(RuntimeError, match="same dtype"):
        exchange_flat_table_rows(*args, values.half())


@pytest.mark.parametrize("value_dim", [12, 520])  # register staging and wide-row copy
@pytest.mark.parametrize("offset, row_padding", [(1, 0), (0, 4), (0, 1)])
def test_exchange_writes_sliced_victims(value_dim, offset, row_padding):
    storage = make(value_dims=(value_dim, 8))
    cache = make(value_dims=(value_dim, 8))
    empty = idx([])
    width = storage.max_value_dim
    # A contiguous slice can still start one element past a vec4 boundary.
    data = torch.arange(
        2 * (width + row_padding) + offset, device="cuda", dtype=storage.dtype
    )
    values = data[offset:].view(2, -1)[:, :width]
    exchange_flat_table_rows(
        storage.flat_tables_view(),
        cache.flat_tables_view(),
        empty,
        empty,
        empty,
        idx([0, 1]),
        idx([0, 0]),
        values,
    )
    expected = torch.cat((values[:, :4], values[:, 8:]), dim=1)
    torch.testing.assert_close(storage.tensor(0)[:2], expected)


def test_exchange_refill_without_write_columns():
    storage, cache = make(), make()
    empty, row = idx([]), idx([0])
    storage.tensor(0)[0].fill_(7)
    cache.tensor(0)[0].zero_()
    exchange_flat_table_rows(
        storage.flat_tables_view(),
        cache.flat_tables_view(),
        row,
        row,
        row,
        empty,
        empty,
        torch.empty(0, 0, device="cuda", dtype=storage.dtype),
    )
    torch.testing.assert_close(cache.tensor(0)[0], storage.tensor(0)[0])


def test_exchange_preserves_table_ids_above_uint16():
    read_tid, write_tid = 65536, 65537
    n = write_tid + 1
    # If either ID is truncated, the copy kernel sees a four-element row.
    emb_dims = torch.full((n,), 4, dtype=torch.int64, device="cuda")
    value_dims = emb_dims.clone()
    emb_dims[read_tid] = value_dims[read_tid] = 12
    value_dims[write_tid] = 8
    storage = torch.zeros(n, 12, device="cuda")
    cache = torch.zeros_like(storage)
    offsets = torch.arange(n, device="cuda") * storage.stride(0) * storage.element_size()

    def view(buffer):
        return FlatTablesView(
            offsets + buffer.data_ptr(),
            value_dims,
            emb_dims,
            12,
            16,
            True,
            buffer.dtype,
        )

    source = torch.arange(1, 13, device="cuda", dtype=storage.dtype)
    storage[read_tid] = source
    victim = torch.arange(1, 17, device="cuda", dtype=storage.dtype).reshape(1, 16)
    row = idx([0])
    exchange_flat_table_rows(
        view(storage),
        view(cache),
        row,
        idx([read_tid]),
        row,
        row,
        idx([write_tid]),
        victim,
    )
    torch.testing.assert_close(cache[read_tid], source)
    # Four embedding elements and four state elements after the padded embedding.
    torch.testing.assert_close(storage[write_tid, :8], torch.cat((victim[0, :4], victim[0, 12:])))


@pytest.mark.parametrize("cpu", [False, True])
@pytest.mark.parametrize("valid", [0, 2])
@pytest.mark.parametrize("separate_stream", [False, True])
def test_exchange_plan_filters_both_source_and_destination(
    monkeypatch, cpu, valid, separate_stream
):
    from types import SimpleNamespace

    from dynamicemb.state import exchange
    from dynamicemb.state.exchange import CacheRefill, CacheWriteback, ExchangePlan

    rows = torch.tensor([-1, 7, 9, 10], device="cuda")
    slots = torch.tensor([2, -1, 3, 4], device="cuda")
    if valid == 0:
        slots[2:] = -1
    tids = torch.arange(4, device="cuda")
    empty = tids[:0]
    calls = []

    producer = torch.cuda.current_stream()
    refill = torch.cuda.Stream() if separate_stream else None

    def reader(self, count):
        assert torch.cuda.current_stream() == producer
        assert count == valid and self.explicit_prefetch
        return object() if cpu and count else None

    def transfer(self, plan, **kwargs):
        assert torch.cuda.current_stream() == (refill if separate_stream else producer)
        r, s, t, count = plan.refill
        assert count == valid
        calls.append(True)
        mask = (rows >= 0) & (slots >= 0)
        assert mask.sum().item() == valid
        if cpu and valid:
            assert kwargs["host_reader"] is not None
            torch.testing.assert_close((r, t, s), (rows[mask], tids[mask], slots[mask]))
        else:
            assert kwargs["host_reader"] is None
            torch.testing.assert_close((r, t, s), (rows, tids, slots))

    monkeypatch.setattr(exchange.RowExchange, "_select_host_reader", reader)
    monkeypatch.setattr(exchange.RowExchange, "submit", transfer)
    plan = ExchangePlan(CacheRefill(rows, slots, tids, valid), CacheWriteback(empty, empty, empty))
    make_executor(
        SimpleNamespace(device=rows.device),
        SimpleNamespace(),
        explicit_prefetch=True,
        refill_stream=refill,
    ).submit(exchange=plan)
    assert calls == [True]
