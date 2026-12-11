# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""TorchRec dense kernels and EC/EBC fallback share the same row contract."""

import gc
import weakref
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.nn.functional as F
from dynamicemb import DynamicEmbPoolingMode
from dynamicemb.dense_lookup import DenseLookup
from dynamicemb.state.extendable_buffer import DeviceExtendableBuffer
from dynamicemb.torchrec_lookup import TorchRecLookup


@pytest.mark.parametrize(
    "dtype,padding",
    [(torch.float32, 0), (torch.float16, 16), (torch.bfloat16, 1)],
    ids=["contiguous", "whole-row-padding", "fallback-padding"],
)
def test_persistent_weight_view_tracks_growth_replacement_and_owner(dtype, padding):
    dim, rows = 8, 4
    device = torch.device("cuda", torch.cuda.current_device())
    buffer = DeviceExtendableBuffer((rows, dim + padding), dtype, device)
    lookup = TorchRecLookup([dim], [0], DynamicEmbPoolingMode.NONE, device)
    indices = torch.tensor([1, 3, 1], device=device)
    offsets = torch.tensor([0, 3], device=device)
    batch = SimpleNamespace(reverse_indices=indices)
    with torch.no_grad(), patch.object(buffer, "tensor", wraps=buffer.tensor) as read:
        first = lookup.persistent_weights(buffer)
        first.fill_(3)
        first[:, 0] = 9
        torch.testing.assert_close(
            lookup(first, batch, offsets, torch.float32), first[indices].float()
        )
        assert lookup.persistent_weights(buffer) is first
        assert read.call_count == 1
        # CUDA optimizer writes must be visible through the cached view.
        first.add_(2)
        torch.testing.assert_close(
            lookup(lookup.persistent_weights(buffer), batch, offsets, torch.float32),
            first[indices].float(),
        )
        assert read.call_count == 1
        buffer.extend((rows, dim + padding))
        grown = lookup.persistent_weights(buffer)
        assert read.call_count == 2 and grown.shape == (2 * rows, dim)
        assert grown.data_ptr() == first.data_ptr()
        grown[rows:].fill_(17)
        batch.reverse_indices = torch.tensor([6, 1, 7], device=device)
        torch.testing.assert_close(
            lookup(grown, batch, offsets, torch.float32),
            grown[batch.reverse_indices].float(),
        )
    del read
    owner_ref = weakref.ref(buffer)
    del buffer
    gc.collect()
    assert owner_ref() is None
    # A same-shape replacement cannot reuse the former owner's borrowed view.
    replacement = DeviceExtendableBuffer((2 * rows, dim + padding), dtype, device)
    with torch.no_grad():
        current = lookup.persistent_weights(replacement)
        assert current is not grown
        current.fill_(23)
        torch.testing.assert_close(
            lookup(current, batch, offsets, torch.float32),
            torch.full((3, dim), 23.0, device=device),
        )


# One case per dispatch boundary, not a cross product of independent knobs.
F32, F16, BF16 = torch.float32, torch.float16, torch.bfloat16
NONE, SUM, MEAN = (
    DynamicEmbPoolingMode.NONE,
    DynamicEmbPoolingMode.SUM,
    DynamicEmbPoolingMode.MEAN,
)


@pytest.mark.parametrize(
    "dtype,output_dtype,dim,padding,mode,weighted",
    [
        pytest.param(F32, F32, 4, 0, NONE, False, id="dense-sequence"),
        pytest.param(F16, BF16, 8, 16, NONE, False, id="dense-strided"),
        pytest.param(F16, F16, 4096, 0, NONE, False, id="dense-wide-sequence"),
        pytest.param(F32, BF16, 2048, 0, SUM, False, id="dense-pooled-limit"),
        pytest.param(F16, F32, 8, 16, SUM, False, id="dense-sum-half"),
        pytest.param(F32, F16, 12, 0, MEAN, False, id="dense-mean"),
        pytest.param(F16, F16, 8, 0, SUM, True, id="dense-weighted"),
        pytest.param(F32, BF16, 7, 0, NONE, False, id="ec-odd-width"),
        pytest.param(BF16, F32, 8, 0, NONE, False, id="ec-bfloat16"),
        pytest.param(F16, F32, 8, 1, NONE, False, id="ec-fractional-stride"),
        pytest.param(F32, F32, 2052, 0, SUM, False, id="ebc-over-dense-limit"),
        pytest.param(F16, BF16, 2052, 0, SUM, True, id="ebc-wide-weighted"),
        pytest.param(BF16, F16, 8, 0, MEAN, False, id="ebc-mean-bfloat16"),
        pytest.param(BF16, F32, 8, 0, SUM, True, id="ebc-weighted-bfloat16"),
        pytest.param(F16, BF16, 8, 1, SUM, False, id="ebc-fractional-stride"),
    ],
)
def test_dense_lookup_and_fallback_match_reference(
    dtype, output_dtype, dim, padding, mode, weighted
):
    device = torch.device("cuda", torch.cuda.current_device())
    full = (
        (torch.arange(9 * (dim + padding), device=device).float() / 64)
        .reshape(9, dim + padding)
        .to(dtype)
    )
    # Nonzero storage offset and distinct optimizer/padding columns.
    weights = full[1:7, :dim]
    before = full.clone()
    indices = torch.tensor([3, 1, 3, 2, 4, 1, 3], device=device)
    offsets = torch.tensor([0, 2, 4, 4, 7], device=device)
    sample_weights = torch.arange(1, 8, device=device).float() / 4 if weighted else None
    batch = SimpleNamespace(reverse_indices=indices)
    adapter = TorchRecLookup([dim], [0, 0], mode, device)
    dense = (
        dim % 4 == 0
        and padding % dim == 0
        and dtype != torch.bfloat16
        and (mode == DynamicEmbPoolingMode.NONE or dim <= 2048)
    )
    backend = adapter._dense_module(weighted) if dense else adapter._module(weighted)
    name = "_operation" if dense else "forward"
    with torch.no_grad(), patch.object(
        backend, name, wraps=getattr(backend, name)
    ) as call:
        actual = adapter(weights, batch, offsets, output_dtype, sample_weights)
    assert call.call_count == 1
    if mode == DynamicEmbPoolingMode.NONE:
        expected = weights[indices].to(output_dtype)
    else:
        expected = (
            F.embedding_bag(
                indices,
                weights.float(),
                offsets,
                mode="sum" if mode == DynamicEmbPoolingMode.SUM else "mean",
                per_sample_weights=sample_weights,
                include_last_offset=True,
            )
            .view(2, 2, dim)
            .transpose(0, 1)
            .reshape(2, 2 * dim)
            .to(output_dtype)
        )
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(full, before, rtol=0, atol=0)


def test_dense_lookup_flat_view_stops_at_last_embedding():
    dim, rows, stride = 8, 6, 24
    flat = torch.arange((rows - 1) * stride + dim, device="cuda").float()
    weights = flat.as_strided((rows, dim), (stride, 1))
    indices = torch.tensor([rows - 1, 0], device="cuda")
    offsets = torch.tensor([0, 2], device="cuda")
    lookup = DenseLookup(dim, DynamicEmbPoolingMode.NONE, False, weights.device)
    actual = lookup.forward(weights, indices, offsets, torch.float32, None)
    torch.testing.assert_close(actual, weights[indices], rtol=0, atol=0)


@pytest.mark.parametrize(
    "output_dtype,weighted", [(torch.float32, False), (torch.float16, True)]
)
def test_dense_half_pooling_accumulates_before_output_cast(output_dtype, weighted):
    weights = torch.tensor([60000.0, -60000.0], device="cuda", dtype=torch.float16)
    weights = weights[:, None].repeat(1, 8)
    indices = torch.tensor([0, 0, 1, 1], device="cuda")
    offsets = torch.tensor([0, 4], device="cuda")
    sample_weights = torch.ones(4, device="cuda") if weighted else None
    lookup = TorchRecLookup([8], [0], DynamicEmbPoolingMode.SUM, weights.device)
    with torch.no_grad():
        actual = lookup(
            weights,
            SimpleNamespace(reverse_indices=indices),
            offsets,
            output_dtype,
            sample_weights,
        )
    # A half accumulator would overflow before the negative values cancel.
    torch.testing.assert_close(actual, torch.zeros_like(actual), rtol=0, atol=0)


def test_dense_lookup_waits_for_metadata_initialization():
    source, consumer = torch.cuda.Stream(), torch.cuda.Stream()
    weights = torch.arange(4096, device="cuda").float().reshape(512, 8)
    indices = torch.tensor([0, 1], device="cuda")
    offsets = torch.tensor([0, 2], device="cuda")
    # Lazy loading a first CUDA kernel may synchronize the device and hide a
    # missing metadata dependency. Warm the exact operation before delaying it.
    warm = DenseLookup(8, DynamicEmbPoolingMode.NONE, False, weights.device)
    warm.forward(weights, indices, offsets, torch.float32, None)
    torch.cuda.synchronize()
    consumer.wait_stream(torch.cuda.current_stream())

    def delayed_zeros(shape, **kwargs):
        value = torch.full((shape,), 1024, **kwargs)
        source.synchronize()
        torch.cuda._sleep(100_000_000)
        value.zero_()
        return value

    with torch.cuda.stream(source), patch(
        "dynamicemb.dense_lookup.torch.zeros", new=delayed_zeros
    ):
        lookup = DenseLookup(8, DynamicEmbPoolingMode.NONE, False, weights.device)
    with torch.cuda.stream(consumer):
        actual = lookup.forward(weights, indices, offsets, torch.float32, None)
    consumer.synchronize()
    torch.testing.assert_close(actual, weights[indices], rtol=0, atol=0)


def test_dense_lookup_metadata_survives_drop_after_repeated_stream_use():
    source, consumer = torch.cuda.Stream(), torch.cuda.Stream()
    weights = torch.arange(4096, device="cuda").float().reshape(512, 8)
    indices = torch.tensor([0, 1], device="cuda")
    offsets = torch.tensor([0, 2], device="cuda")
    consumer.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(source):
        lookup = DenseLookup(8, DynamicEmbPoolingMode.NONE, False, weights.device)
    ref = weakref.ref(lookup)
    with torch.cuda.stream(consumer):
        first = lookup.forward(weights, indices, offsets, torch.float32, None)
        torch.cuda._sleep(100_000_000)
        second = lookup.forward(weights, indices, offsets, torch.float32, None)
    del lookup
    assert ref() is None
    with torch.cuda.stream(source):
        reuse = [
            torch.full((1,), 1024, device="cuda", dtype=torch.int64) for _ in range(32)
        ]
    consumer.synchronize()
    torch.testing.assert_close(first, weights[indices], rtol=0, atol=0)
    torch.testing.assert_close(second, weights[indices], rtol=0, atol=0)
    assert len(reuse) == 32


def test_concurrent_fallback_calls_use_their_own_rows():
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event, current_thread

    device = torch.device("cuda", torch.cuda.current_device())
    adapter = TorchRecLookup([8], [0], DynamicEmbPoolingMode.NONE, device)
    rows = [
        torch.full((2, 8), value, device=device, dtype=torch.bfloat16)
        for value in (11, 22)
    ]
    batch = SimpleNamespace(reverse_indices=torch.tensor([1, 0], device=device))
    offsets = torch.tensor([0, 2], device=device)
    expected = [adapter(w, batch, offsets, torch.float32).cpu() for w in rows]
    module = adapter._module(False)
    a_entered, a_done, b_started, b_enqueued = (Event() for _ in range(4))

    def before_lookup(_module, _args):
        if current_thread().name.startswith("request-a"):
            a_entered.set()
            assert b_started.wait(10)
            # On the old implementation B binds its rows and reaches its
            # post-hook while A is paused. With serialization B cannot enter.
            b_enqueued.wait(1)

    def after_lookup(_module, _args, _out):
        if current_thread().name.startswith("request-b"):
            b_enqueued.set()
            assert a_done.wait(10)

    def lookup(i):
        with torch.cuda.device(device):
            if i == 1:
                b_started.set()
            try:
                return adapter(rows[i], batch, offsets, torch.float32).cpu()
            finally:
                if i == 0:
                    a_done.set()

    with (
        module.register_forward_pre_hook(before_lookup),
        module.register_forward_hook(after_lookup),
        ThreadPoolExecutor(1, thread_name_prefix="request-a") as a_pool,
        ThreadPoolExecutor(1, thread_name_prefix="request-b") as b_pool,
    ):
        a = a_pool.submit(lookup, 0)
        assert a_entered.wait(10)
        b = b_pool.submit(lookup, 1)
        actual = [a.result(15), b.result(15)]
    for result, reference in zip(actual, expected):
        torch.testing.assert_close(result, reference)


def test_fallback_restores_weights_when_offsets_fail_validation():
    device = torch.device("cuda", torch.cuda.current_device())
    adapter = TorchRecLookup([8], [0], DynamicEmbPoolingMode.SUM, device)
    table = adapter._module(False).embedding_bags["table_0"]
    original = table.weight.data, table.num_embeddings
    rows = torch.ones((2, 8), device=device)
    batch = SimpleNamespace(reverse_indices=torch.tensor([0, 1], device=device))
    bad_offsets = torch.tensor([0, 2], device=device, dtype=torch.float32)
    # BF16 routes to EBC. Promoted rows must not escape even if input validation fails.
    with pytest.raises(AssertionError, match="offsets must be of integer type"):
        adapter(rows.bfloat16(), batch, bad_offsets, torch.float32)
    assert table.weight.data_ptr() == original[0].data_ptr()
    assert table.num_embeddings == original[1]


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16])
def test_dense_declines_a_misaligned_view(dtype):
    device = torch.device("cuda", torch.cuda.current_device())
    adapter = TorchRecLookup([8], [0], DynamicEmbPoolingMode.NONE, device)
    matrix = torch.arange(64, device=device, dtype=dtype).view(4, 16)
    indices = torch.tensor([3, 1, 0, 2], device=device)
    batch = SimpleNamespace(reverse_indices=indices)
    offsets = torch.tensor([0, 4], device=device)
    # Identical shapes and strides; only the starting column differs.
    for start in (0, 1):
        rows = matrix[:, start : start + 8]
        actual = adapter(rows, batch, offsets, dtype)
        torch.testing.assert_close(actual, rows[indices])


def test_mixed_dim_sequence_lookup_is_explicitly_rejected():
    device = torch.device("cuda", torch.cuda.current_device())
    with pytest.raises(ValueError, match="uniform embedding dim"):
        TorchRecLookup([8, 16], [0, 1], DynamicEmbPoolingMode.NONE, device)


@pytest.mark.parametrize("weight_dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("emb_dtype", [torch.float16, torch.bfloat16])
def test_weighted_pooling_accepts_low_precision_sample_weights(emb_dtype, weight_dtype):
    device = torch.device("cuda", torch.cuda.current_device())
    weights = (torch.arange(48, device=device).float() / 16).view(6, 8).to(emb_dtype)
    indices = torch.tensor([0, 2, 1, 5, 3], device=device)
    offsets = torch.tensor([0, 2, 3, 3, 5], device=device)
    sample_weights = (torch.arange(1, 6, device=device).float() / 4).to(weight_dtype)
    adapter = TorchRecLookup([8], [0, 0], DynamicEmbPoolingMode.SUM, device)
    with torch.no_grad():
        actual = adapter(
            weights,
            SimpleNamespace(reverse_indices=indices),
            offsets,
            torch.float32,
            sample_weights,
        )
    expected = (
        F.embedding_bag(
            indices,
            weights.float(),
            offsets,
            mode="sum",
            per_sample_weights=sample_weights.float(),
            include_last_offset=True,
        )
        .view(2, 2, 8)
        .transpose(0, 1)
        .reshape(2, 16)
    )
    torch.testing.assert_close(actual, expected)


@pytest.mark.parametrize("empty_middle_table", [False, True])
def test_mixed_dim_pooled_fallback_matches_reference(empty_middle_table):
    device = torch.device("cuda", torch.cuda.current_device())
    dims = [4, 8, 12]
    feature_table_map = [0, 1, 2]
    max_d = max(dims)
    # Compact unique rows laid out per table: t0 has 2 rows, t1 has 0 or 2 rows, t2 has 2 rows.
    unique_sizes = [2, 0, 2] if empty_middle_table else [2, 2, 2]
    total_unique = sum(unique_sizes)
    unique_embs = (
        (torch.arange(total_unique * max_d, device=device).float() + 1) / 32
    ).view(total_unique, max_d).to(torch.float16)
    unique_table_ids = torch.cat(
        [torch.full((n,), t, device=device, dtype=torch.int64) for t, n in enumerate(unique_sizes)]
    )
    if empty_middle_table:
        # 3 features x batch_size 2 = 6 bags; feature 1 (table 1) is empty.
        indices = torch.tensor([0, 1, 0, 2, 3], device=device, dtype=torch.int64)
        offsets = torch.tensor([0, 2, 3, 3, 3, 4, 5], device=device, dtype=torch.int64)
    else:
        indices = torch.tensor([0, 1, 0, 2, 3, 4, 5], device=device, dtype=torch.int64)
        offsets = torch.tensor([0, 2, 3, 4, 5, 6, 7], device=device, dtype=torch.int64)
    sample_weights = (torch.arange(1, indices.numel() + 1, device=device).float() / 4).half()
    batch = SimpleNamespace(
        reverse_indices=indices,
        unique_sizes=unique_sizes,
        unique_table_ids=unique_table_ids,
    )
    adapter = TorchRecLookup(dims, feature_table_map, DynamicEmbPoolingMode.SUM, device)
    with torch.no_grad():
        actual = adapter(unique_embs, batch, offsets, torch.float32, sample_weights)
    # Build per-table reference in batch-major [B, sum(dims)] order
    starts = [0, unique_sizes[0], unique_sizes[0] + unique_sizes[1]]
    parts = []
    for t, dim in enumerate(dims):
        f_off = offsets[2 * t : 2 * t + 3]
        local_off = f_off - f_off[0]
        local_idx = indices[f_off[0] : f_off[-1]] - starts[t]
        local_w = sample_weights[f_off[0] : f_off[-1]].float()
        w_t = unique_embs[starts[t] : starts[t] + unique_sizes[t], :dim].float()
        if local_idx.numel() == 0:
            parts.append(torch.zeros((2, dim), device=device, dtype=torch.float32))
        else:
            parts.append(
                F.embedding_bag(
                    local_idx,
                    w_t,
                    local_off,
                    mode="sum",
                    per_sample_weights=local_w,
                    include_last_offset=True,
                )
            )
    expected = torch.cat(parts, dim=1)
    torch.testing.assert_close(actual, expected)


def test_pooled_offsets_non_divisible_by_features_raises():
    device = torch.device("cuda", torch.cuda.current_device())
    adapter = TorchRecLookup([8], [0, 0], DynamicEmbPoolingMode.SUM, device)
    rows = torch.ones((2, 8), device=device)
    indices = torch.tensor([0, 1], device=device)
    bad_offsets = torch.tensor([0, 1, 1, 2], device=device)  # 3 bags for 2 features
    with pytest.raises(ValueError, match="incompatible with 2 features"):
        adapter(rows, SimpleNamespace(reverse_indices=indices), bad_offsets, torch.float32)


def test_persistent_weight_view_supports_mixed_dim_buffers_growth():
    from dynamicemb.state.mixed_dim_buffers import MixedDimBuffers

    device = torch.device("cuda", torch.cuda.current_device())
    buffers = MixedDimBuffers([8], [16], [4], torch.float32, device, "device")
    lookup = TorchRecLookup([8], [0], DynamicEmbPoolingMode.NONE, device)
    indices = torch.tensor([1, 3], device=device)
    offsets = torch.tensor([0, 2], device=device)
    batch = SimpleNamespace(reverse_indices=indices)
    with torch.no_grad():
        first = lookup.persistent_weights(buffers, 0)
        assert first.shape == (4, 8)
        first.fill_(5.0)
        assert lookup.persistent_weights(buffers, 0) is first
        buffers.grow_to(0, 8)
        grown = lookup.persistent_weights(buffers, 0)
        assert grown.shape == (8, 8) and grown is not first
        grown[4:].fill_(11.0)
        batch.reverse_indices = torch.tensor([1, 6], device=device)
        actual = lookup(grown, batch, offsets, torch.float32)
        torch.testing.assert_close(
            actual, torch.tensor([[5.0] * 8, [11.0] * 8], device=device)
        )


def test_weighted_non_sum_lookup_is_rejected():
    device = torch.device("cuda", torch.cuda.current_device())
    rows = torch.ones((2, 8), device=device)
    indices = torch.tensor([0, 1], device=device)
    offsets = torch.tensor([0, 2], device=device)
    weights = torch.ones(2, device=device)
    for mode in (DynamicEmbPoolingMode.NONE, DynamicEmbPoolingMode.MEAN):
        adapter = TorchRecLookup([8], [0], mode, device)
        with pytest.raises(ValueError, match="Weighted lookup is only supported with SUM"):
            adapter(rows, SimpleNamespace(reverse_indices=indices), offsets, torch.float32, weights)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("mode", [DynamicEmbPoolingMode.NONE, DynamicEmbPoolingMode.SUM, DynamicEmbPoolingMode.MEAN])
@pytest.mark.parametrize("batch_size", [0, 2])
def test_empty_batch_lookup_returns_expected_zero_or_empty_shape(dtype, mode, batch_size):
    device = torch.device("cuda", torch.cuda.current_device())
    adapter = TorchRecLookup([8], [0, 0], mode, device)
    empty_rows = torch.empty((0, 8), device=device, dtype=dtype)
    empty_idx = torch.empty((0,), device=device, dtype=torch.int64)
    offsets = torch.zeros((2 * batch_size + 1,), device=device, dtype=torch.int64)
    with torch.no_grad():
        actual = adapter(empty_rows, SimpleNamespace(reverse_indices=empty_idx), offsets, torch.float32)
    if mode == DynamicEmbPoolingMode.NONE:
        assert actual.shape == (0, 8)
    else:
        assert actual.shape == (batch_size, 16)
        if batch_size > 0:
            torch.testing.assert_close(actual, torch.zeros_like(actual), rtol=0, atol=0)


@pytest.mark.parametrize(
    "storage_dtype,dim,stride,pooling_mode,weighted",
    [
        (torch.bfloat16, 16, 24, DynamicEmbPoolingMode.SUM, False),
        (torch.bfloat16, 16, 24, DynamicEmbPoolingMode.SUM, True),
        (torch.bfloat16, 16, 24, DynamicEmbPoolingMode.MEAN, False),
        (torch.float16, 7, 12, DynamicEmbPoolingMode.SUM, False),
        (torch.float16, 7, 12, DynamicEmbPoolingMode.MEAN, False),
    ],
)
def test_pooled_fallback_gathers_requested_rows_before_fp32_promotion(
    storage_dtype, dim, stride, pooling_mode, weighted
):
    device = torch.device("cuda")
    num_rows = 131072
    backing = torch.randn((num_rows, stride), dtype=storage_dtype, device=device)
    borrowed = backing[:, :dim]
    indices = torch.tensor([10, 50000, 10, 131000], dtype=torch.int64, device=device)
    offsets = torch.tensor([0, 2, 4], dtype=torch.int64, device=device)
    weights = (
        torch.tensor([0.5, 1.5, 2.0, 0.25], dtype=torch.float32, device=device)
        if weighted
        else None
    )
    lookup = TorchRecLookup([dim], [0], pooling_mode, device)
    batch = SimpleNamespace(
        reverse_indices=indices,
        non_admitted_positions=None,
        unique_sizes=[num_rows],
        unique_table_ids=torch.zeros(num_rows, dtype=torch.int64, device=device),
    )

    # Warm up cached TorchRec module once before measuring allocation delta.
    _ = lookup(borrowed, batch, offsets, torch.float32, weights, indices=indices)
    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)
    before = torch.cuda.memory_allocated(device)
    actual = lookup(borrowed, batch, offsets, torch.float32, weights, indices=indices)
    peak_delta = torch.cuda.max_memory_allocated(device) - before

    expected = torch.nn.functional.embedding_bag(
        indices,
        borrowed.float(),
        offsets[:-1],
        mode="sum" if pooling_mode == DynamicEmbPoolingMode.SUM else "mean",
        per_sample_weights=weights,
    )
    torch.testing.assert_close(actual, expected)
    # Full-table fp32 copy of 131072 x dim would exceed 3.5 MB; gathering only
    # 4 rows keeps the temporary workspace well under 1 MB.
    assert peak_delta < 1024 * 1024

    # Empty request on a large low-precision borrowed table also avoids full copy.
    empty_idx = torch.empty(0, dtype=torch.int64, device=device)
    empty_offsets = torch.zeros(3, dtype=torch.int64, device=device)
    empty_w = torch.empty(0, dtype=torch.float32, device=device) if weighted else None
    empty_batch = SimpleNamespace(
        reverse_indices=empty_idx,
        non_admitted_positions=None,
        unique_sizes=[num_rows],
        unique_table_ids=torch.zeros(num_rows, dtype=torch.int64, device=device),
    )
    torch.cuda.reset_peak_memory_stats(device)
    before_empty = torch.cuda.memory_allocated(device)
    actual_empty = lookup(
        borrowed, empty_batch, empty_offsets, torch.float32, empty_w, indices=empty_idx
    )
    assert torch.cuda.max_memory_allocated(device) - before_empty < 1024 * 1024
    assert actual_empty.shape == (2, dim)
    assert (actual_empty == 0).all()
