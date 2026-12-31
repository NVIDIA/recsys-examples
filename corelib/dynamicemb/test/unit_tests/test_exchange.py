# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""GPU row exchange."""

from __future__ import annotations

import pytest
import torch
from dynamicemb.state.exchange import CacheRefill, CacheWriteback, ExchangePlan, RowExchange

from dynamicemb_extensions import FlatTablesView, exchange_flat_table_rows
from buffer_helpers import make, idx

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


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
