# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Tests of MixedDimBuffers: one [rows, value_dim] buffer per table, tables of
# different embedding dimensions, and the row kernels addressed through them.
#
# Run (from ``corelib/dynamicemb``)::
#   python -m pytest test/unit_tests/test_mixed_dim_buffers.py -q

from __future__ import annotations

from typing import Sequence

import pytest
import torch
from dynamicemb.lookup.prefetch_executor import (
    InitializationPlan,
    PrefetchExecutor,
    GatherPlan,
)
from dynamicemb.state.exchange import CacheRefill, CacheWriteback, ExchangePlan, RowExchange
from dynamicemb.state.mixed_dim_buffers import MixedDimBuffers, PaddedBuffer
from dynamicemb.types import CopyMode
from dynamicemb_extensions import PaddedBufferView

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


def make(
    kind: str = "fixed",
    rows: Sequence[int] = (32, 48),
    emb_dims: Sequence[int] = (4, 8),
    value_dims: Sequence[int] = (12, 8),  # table 0 also has 8 floats of optimizer state
) -> MixedDimBuffers:
    return MixedDimBuffers(
        emb_dims,
        value_dims,
        rows,
        torch.float32,
        torch.device("cuda", torch.cuda.current_device()),
        kind,
    )


def idx(x) -> torch.Tensor:
    return torch.tensor(x, dtype=torch.int64, device="cuda")


def exchange_rows(
    storage, cache, rows, tids, slots, write_rows, write_tids, values,
    *, num_reads=None, **kwargs,
):
    # These tests exercise the transfer directly, including skipped rows.
    plan = ExchangePlan(
        CacheRefill(rows, slots, tids, rows.numel() if num_reads is None else num_reads),
        CacheWriteback(write_rows, write_tids, values),
    )
    RowExchange(storage, cache).submit(plan, **kwargs)


def test_dimensions_and_view():
    b = make()
    assert b.num_tables == 2 and b.kind == "fixed" and b.on_device
    # Table 0 has 8 floats of state, which start after the padded 8-wide embedding.
    assert b.max_emb_dim == 8 and b.max_value_dim == 16
    assert [b.emb_dim(t) for t in range(2)] == [4, 8]
    assert [b.value_dim(t) for t in range(2)] == [12, 8]
    assert [b.num_rows(t) for t in range(2)] == [32, 48]
    assert b.all_dims_vec4  # every dimension is a multiple of 4
    assert not make(emb_dims=(3, 8), value_dims=(5, 8)).all_dims_vec4

    view = b.flat_tables_view()
    assert view.dtype == torch.float32
    assert view.max_emb_dim == 8 and view.max_value_dim == 16 and view.all_dims_vec4
    assert view.value_dims.tolist() == [12, 8] and view.emb_dims.tolist() == [4, 8]
    assert view.ptrs.tolist() == [b.tensor(t).data_ptr() for t in range(2)]
    padded = b.padded_buffer_view()
    assert padded.max_emb_dim == 8 and padded.max_value_dim == 16
    assert padded.emb_dims.tolist() == [4, 8] and padded.all_dims_vec4
    assert tuple(b.tensor(0).shape) == (32, 12) and tuple(b.tensor(1).shape) == (48, 8)
    # What load_to_padded(EMBEDDING) returns has no optimizer state.
    emb_only = b.padded_buffer_view(CopyMode.EMBEDDING)
    assert emb_only is b.padded_buffer_view(CopyMode.EMBEDDING)  # built once
    assert emb_only is not b.padded_buffer_view(CopyMode.VALUE)
    assert b.padded_buffer_view() is b.padded_buffer_view(CopyMode.VALUE)
    assert emb_only.max_emb_dim == 8 and emb_only.max_value_dim == 8
    assert emb_only.emb_dims.tolist() == [4, 8]


def test_a_padded_row_fits_the_widest_state_after_the_widest_embedding():
    b = make()
    rows = idx([0, 1, 2])
    table_ids = idx([0, 0, 1])
    out = b.load_to_padded(rows, table_ids, CopyMode.VALUE)
    assert tuple(out.shape) == (3, 16)
    assert b.padded_buffer_view().max_value_dim == 16
    # No table's value row can be wider than a padded one.
    assert b.max_value_dim >= max(b.value_dims_list)


def test_the_constructor_checks_its_inputs():
    dev = torch.device("cuda", torch.cuda.current_device())
    with pytest.raises(ValueError, match="one embedding dim"):
        MixedDimBuffers([4], [4, 8], [8], torch.float32, dev, "fixed")
    with pytest.raises(ValueError, match="at least as wide"):
        MixedDimBuffers([8], [4], [8], torch.float32, dev, "fixed")
    with pytest.raises(ValueError, match="kind"):
        MixedDimBuffers([4], [4], [8], torch.float32, dev, "nope")


# (emb_dims, value_dims): the first is vec4-aligned, the second is not, so the scalar
# kernels get a round trip of their own.
ALIGNED = ((4, 8), (12, 24))
UNALIGNED = ((3, 5), (9, 15))


@pytest.mark.parametrize(
    "emb_dims,value_dims", [ALIGNED, UNALIGNED], ids=["vec4", "scalar"]
)
def test_store_then_load_round_trips_every_table_in_its_own_width(emb_dims, value_dims):
    # A padded row is [embedding, zero-padded to max_emb_dim][optimizer state], so the
    # widest row needs max_emb_dim + the largest optimizer width (e.g. 8 + 16 = 24).
    # Adam-like: the optimizer state is twice the embedding.
    b = make(emb_dims=emb_dims, value_dims=value_dims)
    assert b.all_dims_vec4 == (emb_dims == ALIGNED[0])
    assert b.max_emb_dim == max(emb_dims) and b.max_value_dim == max(value_dims)
    rows = idx([0, 5, 7, 1, 2])
    table_ids = idx([0, 0, 0, 1, 1])
    vals = torch.randn(5, b.max_value_dim, device="cuda")
    b.store_from_padded(rows, table_ids, vals)

    mx = b.max_emb_dim
    got = b.load_to_padded(rows, table_ids, CopyMode.VALUE)
    assert tuple(got.shape) == (5, b.max_value_dim)
    for i, t in enumerate(table_ids.tolist()):
        e, o = b.emb_dim(t), b.value_dim(t) - b.emb_dim(t)
        torch.testing.assert_close(got[i, :e], vals[i, :e])
        torch.testing.assert_close(got[i, mx : mx + o], vals[i, mx : mx + o])
        # and it is in that table's own buffer, at that row, without the padding
        row = b.tensor(t)[rows[i].item()]
        torch.testing.assert_close(row[:e], vals[i, :e])
        torch.testing.assert_close(row[e:], vals[i, mx : mx + o])

    emb = b.load_to_padded(rows, table_ids, CopyMode.EMBEDDING)
    assert tuple(emb.shape) == (5, b.max_emb_dim)
    for i, t in enumerate(table_ids.tolist()):
        e = b.emb_dim(t)
        torch.testing.assert_close(emb[i, :e], vals[i, :e])


@pytest.mark.parametrize(
    "emb_dims,value_dims", [ALIGNED, UNALIGNED], ids=["vec4", "scalar"]
)
def test_a_padded_store_writes_only_the_columns_a_table_uses(emb_dims, value_dims):
    # Fill every buffer with a sentinel, store padded rows (as wide as the widest table)
    # and check that nothing but the stored rows of the stored tables changed: a table
    # narrower than the widest must not spill into the next row or into another table.
    b = make(emb_dims=emb_dims, value_dims=value_dims)
    for t in range(b.num_tables):
        b.tensor(t).fill_(-7.0)
    rows = idx([5, 6])
    table_ids = idx([0, 0])  # table 0 is the narrower one
    vals = torch.randn(2, b.max_value_dim, device="cuda")
    b.store_from_padded(rows, table_ids, vals)

    expected0 = torch.full_like(b.tensor(0), -7.0)
    mx = b.max_emb_dim
    e, o = b.emb_dim(0), b.value_dim(0) - b.emb_dim(0)
    for i, r in enumerate(rows.tolist()):
        expected0[r, :e] = vals[i, :e]
        expected0[r, e:] = vals[i, mx : mx + o]
    torch.testing.assert_close(b.tensor(0), expected0)
    assert (b.tensor(1) == -7.0).all()  # the other table is untouched


def test_loading_and_storing_whole_rows_of_one_table():
    b = make()
    rows = idx([3, 4])
    vals = torch.randn(2, 8, device="cuda")  # table 1 is 8 wide
    b.store(1, rows, vals)
    torch.testing.assert_close(b.load(1, rows), vals)
    torch.testing.assert_close(b.tensor(1)[rows], vals)
    # nothing to do, nothing to fail
    assert tuple(b.load(0, rows[:0]).shape) == (0, 12)
    b.store(0, rows[:0], torch.empty(0, 12, device="cuda"))
    empty = b.load_to_padded(rows[:0], rows[:0], CopyMode.VALUE)
    assert tuple(empty.shape) == (0, b.max_value_dim)


def test_pad_puts_a_tables_rows_where_load_to_padded_finds_them():
    b = make()
    rows = idx([5, 6, 7])
    for table, emb in ((0, 4), (1, 8)):
        vals = torch.randn(3, b.value_dim(table), device="cuda")
        b.store(table, rows, vals)
        padded = b.pad(table, vals)
        assert tuple(padded.shape) == (3, b.max_value_dim)
        got = b.load_to_padded(rows, idx([table] * 3), CopyMode.VALUE)
        # Only the columns the table uses are written by a load; compare those.
        state = b.value_dim(table) - emb
        torch.testing.assert_close(padded[:, :emb], got[:, :emb])
        torch.testing.assert_close(
            padded[:, b.max_emb_dim : b.max_emb_dim + state],
            got[:, b.max_emb_dim : b.max_emb_dim + state],
        )
        assert padded[:, emb : b.max_emb_dim].eq(0).all()


def test_a_one_dimensional_value_is_a_column():
    b = make(emb_dims=(1, 1), value_dims=(1, 1))
    rows = idx([0, 1])
    b.store_from_padded(rows, idx([0, 1]), torch.tensor([2.0, 3.0], device="cuda"))
    got = b.load_to_padded(rows, idx([0, 1]), CopyMode.VALUE)
    torch.testing.assert_close(got[:, 0], torch.tensor([2.0, 3.0], device="cuda"))


@pytest.mark.parametrize("kind", ["device", "host"])
def test_an_extendable_buffer_grows_and_keeps_its_rows(kind):
    b = make(kind)
    assert b.kind == kind and b.on_device == (kind == "device")
    rows = idx([0, 1])
    vals = torch.randn(2, 8, device="cuda")
    b.store(1, rows, vals)
    other_rows = idx([2, 3])  # table 0 must come through a growth of table 1 intact
    other = torch.randn(2, 12, device="cuda")
    b.store(0, other_rows, other)

    before = b.flat_tables_view()  # taken before the growth
    assert not b.grow_to(1, 10)  # it has 48 already
    assert b.flat_tables_view() is before  # nothing changed, so nothing is rebuilt
    assert b.grow_to(1, 100)
    assert b.flat_tables_view() is not before  # a growth rebuilds the view
    assert b.num_rows(1) >= 100
    # the pointers the kernels use follow the buffers, in a view taken earlier too
    assert b.ptrs.tolist() == [b.tensor(t).data_ptr() for t in range(2)]
    assert before.ptrs.tolist() == b.ptrs.tolist()
    assert b.flat_tables_view().ptrs.tolist() == b.ptrs.tolist()
    torch.testing.assert_close(b.load(1, rows), vals)
    torch.testing.assert_close(b.load(0, other_rows), other)
    assert b.num_rows(0) == 32
    # and the grown part is addressable
    b.store(1, idx([99]), torch.ones(1, 8, device="cuda"))
    torch.testing.assert_close(b.load(1, idx([99])), torch.ones(1, 8, device="cuda"))


def test_a_fixed_pool_does_not_grow():
    b = make("fixed")
    assert not b.grow_to(0, 10)  # already big enough: nothing to do
    with pytest.raises(NotImplementedError):
        b.grow_to(0, 100)
    assert b.num_rows(0) == 32


def test_indices_on_the_host_are_accepted():
    b = make()
    rows = torch.tensor([1, 2], dtype=torch.int32)  # a key map's, on the host
    vals = torch.randn(2, 8, device="cuda")
    b.store(1, rows, vals)
    torch.testing.assert_close(b.load(1, rows), vals)
    got = b.load_to_padded(
        rows, torch.tensor([1, 1], device="cuda"), CopyMode.EMBEDDING
    )
    torch.testing.assert_close(got[:, :8], vals)


def test_an_fp8_buffer_stores_encoded_values():
    from dynamicemb.utils import FP8_STORAGE_DTYPE, decode_table_values

    b = MixedDimBuffers(
        (4,),
        (4,),
        (8,),
        FP8_STORAGE_DTYPE,
        torch.device("cuda", torch.cuda.current_device()),
        "fixed",
    )
    rows = idx([0, 3])
    vals = torch.tensor(
        [[0.5, -0.25, 0.125, 1.0]] * 2, dtype=torch.float16, device="cuda"
    )
    b.store(0, rows, vals)
    # the buffer holds codes of value * scale, not the plain cast
    torch.testing.assert_close(
        decode_table_values(b.load(0, rows), torch.float16), vals
    )
    b.store_from_padded(rows, idx([0, 0]), vals)
    torch.testing.assert_close(
        decode_table_values(b.load(0, rows), torch.float16), vals
    )


def test_gather_emb_by_entry_gathers_and_skips_negative_rows():
    b = make(emb_dims=(4, 8), value_dims=(12, 24))
    vals = torch.randn(3, b.max_value_dim, device="cuda")
    b.store_from_padded(
        idx([0, 1, 2]), idx([0, 1, 1]), vals
    )  # table 0 row 0; table 1 rows 1, 2

    # entries: 0 -> (row 0, table 0), 1 -> (row -1, missing), 2 -> (row 2, table 1)
    rows, table_ids = idx([0, -1, 2]), idx([0, 1, 1])
    # output row i takes entry entry_of_row[i]
    entry = idx([2, 0, 1])
    out = torch.full((3, b.max_emb_dim), -7.0, device="cuda")
    b.gather_emb_by_entry(rows, table_ids, entry, out)

    torch.testing.assert_close(out[0], vals[2, :8])  # row 2 of table 1, 8 wide
    torch.testing.assert_close(out[1, :4], vals[0, :4])  # row 0 of table 0, 4 wide
    assert (out[1, 4:] == -7.0).all()  # past its width: untouched
    assert (out[2] == -7.0).all()  # the missing row: left as it was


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
        PrefetchExecutor(cache, cache, None, None).submit(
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
        PrefetchExecutor(cache, storage, None, None).submit(
            exchange=ExchangePlan(
                CacheRefill(rows, rows + 1, rows, rows.numel()),
                CacheWriteback(empty, empty, output[:0]),
            ),
            gather=sequence,
        )
        cache.tensor(0)[0].zero_()
    torch.cuda.current_stream().wait_stream(producer)
    assert (output[::2] == 3).all()
    assert (output[1::2] == -7).all()
    assert (cache.tensor(0)[1] == (5 if fill_miss else 3)).all()


def _padded_view(emb_dims, max_value_dim, device="cuda"):
    return PaddedBufferView(
        torch.tensor(emb_dims, dtype=torch.int64, device=device),
        max(emb_dims),
        max_value_dim,
        all(d % 4 == 0 for d in emb_dims),
    )


def test_padded_buffer_finds_the_parts_of_a_row():
    view = _padded_view([4, 8], 12)
    rows = PaddedBuffer.empty(view, 3, torch.float16, torch.device("cuda"))
    assert (
        rows.has_state
        and not PaddedBuffer.empty(
            _padded_view([8], 8), 1, torch.float16, torch.device("cuda")
        ).has_state
    )
    assert rows.values.shape == (3, 12) and rows.values.dtype == torch.float16
    assert rows.max_emb_dim == 8 and rows.max_value_dim == 12

    rows.values.zero_()
    rows.emb().fill_(1)
    rows.state().fill_(2)
    # Both are views of the rows, not copies, and they split a row at max_emb_dim.
    assert rows.values[:, :8].eq(1).all() and rows.values[:, 8:].eq(2).all()
    assert rows.emb().shape == (3, 8) and rows.state().shape == (3, 4)


def test_padded_buffer_rejects_values_of_the_wrong_width():
    with pytest.raises(ValueError):
        PaddedBuffer(torch.zeros(3, 10, device="cuda"), _padded_view([4, 8], 12))


@pytest.mark.parametrize(
    "emb_dims, value_dims",
    [
        ((4, 8), (12, 8)),  # rows that fit the registers of a warp
        ((4, 520), (12, 520)),  # a row too wide for them: copied one by one
        ((3, 8), (5, 8)),  # not a multiple of 4: copied element by element
    ],
)
def test_exchange_rows_reads_into_the_cache_and_writes_back_in_one_kernel(
    emb_dims, value_dims
):
    storage = make("host", (200, 300), emb_dims, value_dims)
    cache = make("fixed", (60, 70), emb_dims, value_dims)
    assert storage.same_layout_as(cache)
    assert not storage.same_layout_as(
        make("fixed", (60, 70), (4, 8), (8 + value_dims[0], 8))
    )
    for t in range(2):
        storage.store(
            t,
            idx(range(storage.num_rows(t))),
            torch.randn(storage.num_rows(t), value_dims[t], device="cuda"),
        )
    before = [
        storage.load(t, idx(range(storage.num_rows(t)))).clone() for t in range(2)
    ]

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
        torch.testing.assert_close(
            cache.load(t, idx([int(cache_slots[i])]))[0], before[t][r]
        )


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
        with torch.profiler.profile(
            activities=[torch.profiler.ProfilerActivity.CPU]
        ) as prof:
            read_rows = idx([0, 1, -1])
            read_tids = idx([0, 1, 0])
            slots = idx([0, 0, 2])
            if schedule == "serial":
                exchange_rows(
                    storage, cache, read_rows, read_tids, slots, writes, tids, values,
                    num_reads=2, gather=sequence,
                )
            else:
                PrefetchExecutor(cache, storage, None, None).submit(
                    exchange=ExchangePlan(
                        CacheRefill(read_rows, slots, read_tids, 2),
                        CacheWriteback(writes, tids, values),
                    ),
                    gather=sequence,
                )
    ran_on_host = "dynamicemb::host_writeback" in {
        event.key for event in prof.key_averages()
    }
    assert ran_on_host == (torch.get_num_threads() >= 4)
    torch.cuda.current_stream().wait_stream(producer)
    for t in range(2):
        selected = rows[(tids == t) & (writes >= 0)]
        torch.testing.assert_close(
            storage.load(t, selected), values[selected], rtol=0, atol=0
        )
        torch.testing.assert_close(
            storage.load(t, idx([t])), source[t : t + 1], rtol=0, atol=0
        )
        torch.testing.assert_close(
            cache.load(t, idx([0])), source[t : t + 1], rtol=0, atol=0
        )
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
            storage, cache, rows[:0], tids[:0], rows[:0], rows, tids, values,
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
            assert not storage.host_writeback.background
            torch.testing.assert_close(exported, values, rtol=0, atol=0)
        # The just-evicted last row is immediately requested on another stream.
        exchange_rows(
            storage, cache, rows[-1:], tids[:1], rows[:1], rows[:0], tids[:0],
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
        storage, cache, rows[:0], tids[:0], rows[:0], rows, tids, values,
    )
    for _ in range(2):
        with pytest.raises(RuntimeError, match="outside its table"):
            storage.load(0, tids[:1])


def test_host_writeback_auto_selects_narrow_rows(monkeypatch):
    monkeypatch.delenv("DYNAMICEMB_HOST_WRITEBACK", raising=False)
    storage = make("host", (8,), (128,), (128,))
    wide = make("host", (8,), (128,), (384,))
    assert storage.host_writeback.tables and not wide.host_writeback.tables
    monkeypatch.setenv("DYNAMICEMB_HOST_WRITEBACK", "0")
    assert not make("host", (8,), (128,), (128,)).host_writeback.tables
    assert storage.grow_to(0, 16)
    table = storage.host_writeback.tables[0]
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
    torch.testing.assert_close(
        cache.tensor(0)[1], tail[tail_row - 1024], rtol=0, atol=0
    )
    torch.testing.assert_close(
        storage.tensor(0)[idx([1023, 2047])], write, rtol=0, atol=0
    )


@pytest.mark.parametrize("dim", [7, 128])
@pytest.mark.parametrize("exchange_active", [False, True])
@pytest.mark.parametrize("wait", ["host", "event", "before"])
def test_pdl_gather_waits_for_fresh_rows(dim, exchange_active, wait, monkeypatch):
    monkeypatch.setenv("DYNAMICEMB_SEQUENCE_PDL", "1")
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

        def initialize(plan):
            torch.cuda._sleep(2_000_000)
            cache.store_from_padded(plan.cache_slots, plan.table_ids, rows)

        executor = PrefetchExecutor(cache, storage, None, None)
        monkeypatch.setattr(executor, "initialize_cache_rows", initialize)
        executor.submit(
            exchange=ExchangePlan(
                CacheRefill(read, slots[-1:] if exchange_active else empty, read, read.numel()),
                CacheWriteback(empty, empty, cache.tensor(0)[:0]),
            ),
            initialization=InitializationPlan(fresh, tids[1:-1], fresh),
            gather=GatherPlan(visible, tids, reverse, output),
        )
        expected = torch.full_like(output, mean)
        expected[reverse == 0] = -9
        expected[reverse == n + 1] = -17
        torch.testing.assert_close(output, expected, atol=0, rtol=0)
        assert torch.count_nonzero(cache.tensor(0)[1:-1, dim:]) == 0
        assert (cache.tensor(0)[-1] == (13 if exchange_active else -9)).all()


@pytest.mark.parametrize(
    "mode,read_ahead,background,num_reads,use_cpu",
    [
        ("auto", True, True, 16384, True),
        ("auto", False, True, 16384, False),
        ("auto", True, False, 16384, False),
        ("auto", True, True, 16383, False),
        ("cpu", False, False, 16384, True),
        ("gpu", True, True, 16384, False),
    ],
)
def test_exchange_selects_host_reader_per_batch(
    monkeypatch, mode, read_ahead, background, num_reads, use_cpu
):
    # A 128-float row reaches the 8 MiB threshold at 16,384 backing reads.
    monkeypatch.setenv("DYNAMICEMB_HOST_READ", mode)
    monkeypatch.setenv("DYNAMICEMB_HOST_WRITEBACK", "1")
    monkeypatch.setenv("DYNAMICEMB_BACKGROUND_WRITEBACK", str(int(background)))
    storage = make("host", (8,), (128,), (128,))
    cache = make("fixed", (8,), (128,), (128,))
    reader = object()
    monkeypatch.setattr(storage.host_reader, "get_or_create", lambda dest: reader)
    exchange = RowExchange(storage, cache, read_ahead=read_ahead)
    assert exchange._select_host_reader(num_reads) is (reader if use_cpu else None)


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
    st.tensor(0).copy_(ids[:n-7, None].float())
    exchange = RowExchange(st, cache, read_ahead=True)
    for length in (n - 7, n):
        if length == n:
            assert st.grow_to(0, n)
            st.tensor(0)[-7:].copy_(ids[-7:, None].float())
        reader = exchange._select_host_reader(length)
        assert reader is not None
        empty = tids[:0]
        values = torch.empty((0, 128), device="cuda")
        exchange_rows(st, cache, rr[:length], tids[:length], ids[:length],
                      empty, empty, values, num_reads=length - (length + 10) // 11,
                      host_reader=reader)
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
    executor = PrefetchExecutor(cache, storage, None, None)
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
