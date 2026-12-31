# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import pytest
import torch
from dynamicemb_extensions import (
    expand_table_ids_cuda,
    flagged_compact,
    segmented_unique_cuda,
)


def make_segmented_range(table_assignments: torch.Tensor, num_tables: int, device):
    """Sort keys by table and return (sort_indices, segmented_range)."""
    sort_idx = torch.argsort(table_assignments, stable=True)
    sorted_assignments = table_assignments[sort_idx]
    counts = torch.bincount(sorted_assignments, minlength=num_tables).to(torch.int64)
    segmented_range = torch.zeros(num_tables + 1, dtype=torch.int64, device=device)
    segmented_range[1:] = torch.cumsum(counts, dim=0)
    return sort_idx, segmented_range


@pytest.fixture
def setup_device():
    assert torch.cuda.is_available()
    device_id = 0
    return torch.device(f"cuda:{device_id}")


# ============================================================================
# Segmented Unique Tests
# ============================================================================


@pytest.mark.parametrize("dtype", [torch.int64, torch.uint64])
@pytest.mark.parametrize("mode", ["none", "count", "sum", "min", "max"])
def test_segmented_unique_deterministic(setup_device, monkeypatch, dtype, mode):
    # Duplicates span blocks, with the same key on both sides of an empty table.
    edge = 2**64 - 1 if dtype == torch.uint64 else -(2**63)
    left = [9, edge, 4, 9, 2] * 1501
    right = [2, 9, 2, edge] * 1031
    raw = left + right + [9]
    offsets = [0, 0, len(left), len(left), len(raw) - 1, len(raw), len(raw)]
    expected_keys = [9, edge, 4, 2, 2, 9, edge, 9]
    expected_reverse = [0, 1, 2, 0, 3] * 1501 + [4, 5, 4, 6] * 1031 + [7]
    weights = [(i * 37) % 113 - 55 for i in range(len(raw))]
    grouped = [[] for _ in expected_keys]
    for j, value in zip(expected_reverse, weights):
        grouped[j].append(value)
    combine = {"count": len, "max": max, "min": min}.get(mode, sum)
    expected_freq = [combine(group) for group in grouped]

    keys = torch.tensor(raw, dtype=dtype, device=setup_device)
    ranges = torch.tensor(offsets, device=setup_device)
    freq = None
    if mode != "none":
        freq = torch.tensor(
            [] if mode == "count" else weights, dtype=torch.int64, device=setup_device
        )
    reduce = mode if mode in ("min", "max") else "sum"
    monkeypatch.delenv("DEMB_DETERMINISM_MODE", raising=False)
    segmented_unique_cuda(keys, ranges, len(offsets) - 1, freq, reduce)
    monkeypatch.setenv("DEMB_DETERMINISM_MODE", "ON")
    for stream in (torch.cuda.current_stream(), torch.cuda.Stream()):
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            n, unique, reverse, ends, reduced = segmented_unique_cuda(
                keys, ranges, len(offsets) - 1, freq, reduce
            )
            assert n.item() == len(expected_keys)
            assert unique[: len(expected_keys)].tolist() == expected_keys
            assert reverse.tolist() == expected_reverse
            assert ends.tolist() == [0, 0, 4, 4, 7, 8, 8]
            if mode == "none":
                assert reduced.numel() == 0
            else:
                assert reduced[: len(expected_keys)].tolist() == expected_freq


def _reduction_cases():
    yield pytest.param(
        "frequency_count", "count", torch.int64, False, id="frequency_count"
    )
    yield pytest.param(
        "custom_frequency", "sum", torch.int64, False, id="custom_frequency"
    )
    for case in ("random_small", "random_large"):
        for mode in ("sum", "min", "max"):
            yield pytest.param(case, mode, torch.int64, False, id=f"{case}-{mode}")
    for mode in ("count", "sum", "min", "max"):
        yield pytest.param("warp", mode, torch.int64, False, id=f"warp-{mode}")
        yield pytest.param("warp", mode, torch.int64, True, id=f"warp-stable-{mode}")
        yield pytest.param("block", mode, torch.int64, False, id=f"block-int64-{mode}")
        yield pytest.param(
            "block", mode, torch.uint64, False, id=f"block-uint64-{mode}"
        )


def _reduction_inputs(case, device):
    if case == "warp":
        # Non-contiguous duplicates, a table boundary inside the first warp
        # and a partial final warp.
        i = torch.arange(1031, device=device)
        offsets = torch.tensor([0, 13, 13, i.numel()], device=device)
        weights = torch.where(i % 2 == 0, 2**35 + i, -(2**36 + i))
        return i % 3, offsets, weights

    if case == "block":
        # More distinct keys than shared slots per slice, with duplicates
        # across warps, an empty table and a partial final block.
        n = 2**20 + 13
        i = torch.arange(n, device=device)
        offsets = torch.tensor([0, n // 2, n // 2, n], device=device)
        weights = torch.where(i % 3 == 0, 2**40 + i, -(2**39 + i))
        return i % 509, offsets, weights

    num_keys, num_tables, key_range = {
        "frequency_count": (100_000, 4, 1000),
        "custom_frequency": (1000, 2, 100),
        "random_small": (1000, 3, 100),
        "random_large": (200_000, 3, 5000),
    }[case]
    rng = torch.Generator(device=device).manual_seed(42)
    keys = torch.randint(key_range, (num_keys,), generator=rng, device=device)
    tids = torch.randint(num_tables, (num_keys,), generator=rng, device=device)
    order, offsets = make_segmented_range(tids, num_tables, device)
    if case == "custom_frequency":
        weights = torch.full_like(keys, 2)
    elif case == "frequency_count":
        weights = keys[:0]
    else:
        weights = torch.randint(2**40, (num_keys,), generator=rng, device=device)
    return keys[order], offsets, weights


def _assert_segmented_reduction(keys, offsets, values, mode, result):
    num_unique, unique_keys, reverse, unique_offsets, frequencies = result
    assert unique_keys.dtype == keys.dtype
    assert frequencies.dtype == torch.int64
    assert frequencies.shape == reverse.shape == keys.shape
    assert unique_offsets.shape == offsets.shape
    input_bounds = offsets.tolist()
    output_bounds = unique_offsets.tolist()
    assert output_bounds[0] == 0
    assert output_bounds[-1] == num_unique.item()
    # Index only the valid prefix. The uint64 test keys also fit in int64.
    keys = keys.long()
    unique_keys = unique_keys[: output_bounds[-1]].long()

    # Build the reference within each input table, independent of the kernel's
    # reverse indices and the order in which it emitted the unique keys.
    reduce = {"count": "sum", "sum": "sum", "min": "amin", "max": "amax"}[mode]
    for tid, (start, end) in enumerate(zip(input_bounds, input_bounds[1:])):
        table_keys = keys[start:end]
        distinct, group = torch.unique(table_keys, return_inverse=True)
        lo, hi = output_bounds[tid : tid + 2]
        assert hi - lo == distinct.numel(), f"table {tid}: wrong unique count"
        indices = reverse[start:end]
        assert (
            (lo <= indices) & (indices < hi)
        ).all(), f"table {tid}: invalid reverse index"
        torch.testing.assert_close(unique_keys[indices], table_keys)

        weights = torch.ones_like(table_keys) if mode == "count" else values[start:end]
        expected = torch.empty_like(distinct)
        expected.scatter_reduce_(0, group, weights, reduce=reduce, include_self=False)
        torch.testing.assert_close(frequencies[indices], expected[group])


@pytest.mark.parametrize("case, mode, dtype, stable", list(_reduction_cases()))
def test_segmented_unique_reduction(
    setup_device, monkeypatch, case, mode, dtype, stable
):
    if stable:
        monkeypatch.setenv("DEMB_DETERMINISM_MODE", "ON")
    else:
        monkeypatch.delenv("DEMB_DETERMINISM_MODE", raising=False)

    keys, offsets, weights = _reduction_inputs(case, setup_device)
    keys = keys.to(dtype)
    values = weights[:0] if mode == "count" else weights
    args = (keys, offsets, offsets.numel() - 1, values)
    if case in ("frequency_count", "custom_frequency"):
        result = segmented_unique_cuda(*args)  # Exercise the default sum.
    else:
        result = segmented_unique_cuda(*args, "sum" if mode == "count" else mode)
    _assert_segmented_reduction(keys, offsets, values, mode, result)


@pytest.mark.parametrize("keep_num_valid", [False, True])
def test_unique_batch_keeps_table_local_counts_and_max_scores(keep_num_valid):
    from dynamicemb.lookup.embedding_batch import EmbeddingBatch
    from dynamicemb.lookup.unique import deduplicate_batch

    raw = EmbeddingBatch(
        keys=torch.tensor([3, 5, 3, 3, 3], device="cuda"),
        frequencies=torch.tensor([1, 2, 3, 4, 5], device="cuda", dtype=torch.int32),
        customized_scores=torch.tensor([-5, 6, -7, 9, 10], device="cuda"),
    )
    unique_batch, reverse, sizes = deduplicate_batch(
        raw, raw.keys.new_tensor([0, 3, 5]), keep_num_valid=keep_num_valid
    )
    assert sizes.is_cuda == keep_num_valid
    if keep_num_valid:
        assert unique_batch.num_valid.is_cuda and unique_batch.num_valid.item() == 3
        assert unique_batch.keys.numel() == raw.keys.numel()
    else:
        assert unique_batch.num_valid is None and unique_batch.keys.numel() == 3
    assert sizes.tolist() == [2, 1]
    torch.testing.assert_close(unique_batch.keys[reverse], raw.keys)
    assert unique_batch.tids[reverse].tolist() == [0, 0, 0, 1, 1]
    assert unique_batch.frequencies[reverse].tolist() == [4, 2, 4, 9, 9]
    assert unique_batch.customized_scores[reverse].tolist() == [-5, 6, -5, 10, 10]


def test_device_count_empty_batch():
    from dynamicemb.lookup.embedding_batch import EmbeddingBatch
    from dynamicemb.lookup.unique import deduplicate_batch

    raw = EmbeddingBatch(torch.empty(0, device="cuda", dtype=torch.long))
    unique_batch, reverse, sizes = deduplicate_batch(
        raw, raw.keys.new_tensor([0, 0, 0]), keep_num_valid=True
    )
    assert unique_batch.num_valid.is_cuda and unique_batch.num_valid.item() == 0
    assert sizes.is_cuda and sizes.tolist() == [0, 0]
    assert (
        unique_batch.keys.numel() == reverse.numel() == unique_batch.tids.numel() == 0
    )


def test_segmented_unique_basic(setup_device):
    """Test basic segmented unique operation with large input (1M keys)."""
    device = setup_device
    torch.cuda.get_device_properties(device).multi_processor_count

    num_tables = 10
    num_keys = 1_000_000
    num_unique_per_table = 10000  # Each table has ~10K unique keys

    # Generate keys with controlled uniqueness per table
    keys_raw = torch.randint(
        0, num_unique_per_table, (num_keys,), dtype=torch.int64, device=device
    )

    # Assign tables, sort keys by table to satisfy segmented_range contract
    table_assignments = torch.randint(
        0, num_tables, (num_keys,), dtype=torch.int64, device=device
    )
    sort_idx, segmented_range = make_segmented_range(
        table_assignments, num_tables, device
    )
    keys = keys_raw[sort_idx]

    (
        num_uniques,
        unique_keys,
        output_indices,
        table_offsets,
        freq_counters,
    ) = segmented_unique_cuda(keys, segmented_range, num_tables)
    torch.cuda.synchronize()

    # Check table offsets
    table_offsets_cpu = table_offsets.cpu()
    assert table_offsets_cpu[0].item() == 0, "First offset should be 0"

    # Verify offsets are non-decreasing
    for i in range(num_tables):
        assert (
            table_offsets_cpu[i + 1] >= table_offsets_cpu[i]
        ), "Table offsets should be non-decreasing"

    # Check that output indices correctly reconstruct keys
    unique_keys_cpu = unique_keys.cpu()
    output_indices_cpu = output_indices.cpu()
    keys_cpu = keys.cpu()

    reconstructed = unique_keys_cpu[output_indices_cpu]
    assert torch.equal(reconstructed, keys_cpu), "Reconstruction failed"

    # freq_counters should be empty when not requested
    assert (
        freq_counters.numel() == 0
    ), "freq_counters should be empty when not requested"

    total_unique = num_uniques.item()
    assert (
        total_unique == table_offsets_cpu[-1].item()
    ), "num_uniques should match table_offsets[-1]"
    print(
        f"Segmented unique basic test passed: {total_unique} unique from {num_keys} keys, {num_tables} tables"
    )


def test_segmented_unique_overlapping_keys(setup_device):
    """Test segmented unique with same keys in different tables (1M keys)."""
    device = setup_device
    torch.cuda.get_device_properties(device).multi_processor_count

    num_tables = 8
    num_keys = 1_000_000
    num_unique_keys = 1000  # Small unique key space to maximize overlaps

    # Same keys appear across all tables - should be counted separately per table
    keys_raw = torch.randint(
        0, num_unique_keys, (num_keys,), dtype=torch.int64, device=device
    )

    table_assignments = torch.randint(
        0, num_tables, (num_keys,), dtype=torch.int64, device=device
    )
    sort_idx, segmented_range = make_segmented_range(
        table_assignments, num_tables, device
    )
    keys = keys_raw[sort_idx]

    num_uniques, unique_keys, output_indices, table_offsets, _ = segmented_unique_cuda(
        keys, segmented_range, num_tables
    )
    torch.cuda.synchronize()

    table_offsets_cpu = table_offsets.cpu()

    # Each table should have at most num_unique_keys unique keys
    for i in range(num_tables):
        table_count = table_offsets_cpu[i + 1].item() - table_offsets_cpu[i].item()
        assert (
            table_count <= num_unique_keys
        ), f"Table {i} has more unique keys than possible"

    # Total unique count from table_offsets[num_tables]
    total_unique = table_offsets_cpu[num_tables].item()

    # Verify reconstruction
    unique_keys_cpu = unique_keys.cpu()
    output_indices_cpu = output_indices.cpu()
    keys_cpu = keys.cpu()

    reconstructed = unique_keys_cpu[output_indices_cpu]
    assert torch.equal(reconstructed, keys_cpu), "Reconstruction failed"

    print(
        f"Segmented unique overlapping keys test passed: {total_unique} unique from {num_keys} keys"
    )


def test_segmented_unique_empty_tables(setup_device):
    """Test segmented unique with some empty tables (1M keys)."""
    device = setup_device
    torch.cuda.get_device_properties(device).multi_processor_count

    num_tables = 10
    num_keys = 1_000_000

    # Assign keys only to active tables (tables 2, 5, 7 will be empty)
    active_tables = [0, 1, 3, 4, 6, 8, 9]
    active_tables_tensor = torch.tensor(active_tables, dtype=torch.int64, device=device)
    table_assignments = active_tables_tensor[
        torch.randint(
            0, len(active_tables), (num_keys,), dtype=torch.int64, device=device
        )
    ]

    keys_raw = torch.randint(0, 10000, (num_keys,), dtype=torch.int64, device=device)
    sort_idx, segmented_range = make_segmented_range(
        table_assignments, num_tables, device
    )
    keys = keys_raw[sort_idx]

    num_uniques, unique_keys, output_indices, table_offsets, _ = segmented_unique_cuda(
        keys, segmented_range, num_tables
    )
    torch.cuda.synchronize()

    table_offsets_cpu = table_offsets.cpu()

    # Check empty tables have 0 count
    empty_tables = [2, 5, 7]
    for t in empty_tables:
        count = table_offsets_cpu[t + 1].item() - table_offsets_cpu[t].item()
        assert count == 0, f"Table {t} should be empty, got {count} keys"

    # Check active tables have non-zero counts
    for t in active_tables:
        count = table_offsets_cpu[t + 1].item() - table_offsets_cpu[t].item()
        # Active tables should have some keys (unless extremely unlucky with random)
        # Just verify it doesn't exceed max possible
        assert count <= 10000, f"Table {t} has more unique keys than possible"

    # Verify reconstruction
    unique_keys_cpu = unique_keys.cpu()
    output_indices_cpu = output_indices.cpu()
    keys_cpu = keys.cpu()

    reconstructed = unique_keys_cpu[output_indices_cpu]
    assert torch.equal(reconstructed, keys_cpu), "Reconstruction failed"

    total_unique = num_uniques.item()
    print(
        f"Segmented unique empty tables test passed: {total_unique} unique, {len(empty_tables)} empty tables"
    )


def test_segmented_unique_empty_input(setup_device):
    """Test segmented unique with empty input."""
    device = setup_device
    torch.cuda.get_device_properties(device).multi_processor_count

    keys = torch.tensor([], dtype=torch.int64, device=device)
    num_tables = 3
    segmented_range = torch.zeros(num_tables + 1, dtype=torch.int64, device=device)

    (
        num_uniques,
        unique_keys,
        output_indices,
        table_offsets,
        freq_counters,
    ) = segmented_unique_cuda(keys, segmented_range, num_tables)
    torch.cuda.synchronize()

    assert unique_keys.numel() == 0, "Empty input should return empty unique keys"
    assert output_indices.numel() == 0, "Empty input should return empty indices"
    assert num_uniques.item() == 0, "Empty input should have 0 unique keys"
    assert (
        table_offsets.numel() == num_tables + 1
    ), "Table offsets should have num_tables+1 elements"
    assert torch.all(table_offsets == 0), "All offsets should be 0 for empty input"
    assert freq_counters.numel() == 0, "Empty input should return empty freq_counters"

    print("Segmented unique empty input test passed")


def test_segmented_unique_random(setup_device):
    """Test segmented unique with random data (1M keys)."""
    device = setup_device
    torch.cuda.get_device_properties(device).multi_processor_count

    num_tables = 16
    num_keys = 1_000_000

    keys_raw = torch.randint(0, 100000, (num_keys,), dtype=torch.int64, device=device)
    table_assignments = torch.randint(
        0, num_tables, (num_keys,), dtype=torch.int64, device=device
    )
    sort_idx, segmented_range = make_segmented_range(
        table_assignments, num_tables, device
    )
    keys = keys_raw[sort_idx]

    num_uniques, unique_keys, output_indices, table_offsets, _ = segmented_unique_cuda(
        keys, segmented_range, num_tables
    )
    torch.cuda.synchronize()

    # Verify reconstruction
    unique_keys_cpu = unique_keys.cpu()
    output_indices_cpu = output_indices.cpu()
    keys_cpu = keys.cpu()

    reconstructed = unique_keys_cpu[output_indices_cpu]
    assert torch.equal(reconstructed, keys_cpu), "Reconstruction failed for random test"

    # Verify table offsets are non-decreasing
    table_offsets_cpu = table_offsets.cpu()
    for i in range(num_tables):
        assert (
            table_offsets_cpu[i + 1] >= table_offsets_cpu[i]
        ), "Table offsets should be non-decreasing"

    total_unique = num_uniques.item()
    print(
        f"Segmented unique random test passed: {total_unique} unique from {num_keys} keys, {num_tables} tables"
    )


def test_segmented_unique_stress(setup_device):
    """Stress test with very large input (4M keys, many tables)."""
    device = setup_device
    torch.cuda.get_device_properties(device).multi_processor_count

    num_tables = 32
    num_keys = 4_000_000

    keys_raw = torch.randint(0, 500000, (num_keys,), dtype=torch.int64, device=device)
    table_assignments = torch.randint(
        0, num_tables, (num_keys,), dtype=torch.int64, device=device
    )
    sort_idx, segmented_range = make_segmented_range(
        table_assignments, num_tables, device
    )
    keys = keys_raw[sort_idx]

    # Warmup
    torch.cuda.synchronize()

    import time

    start = time.perf_counter()

    num_uniques, unique_keys, output_indices, table_offsets, _ = segmented_unique_cuda(
        keys, segmented_range, num_tables
    )
    torch.cuda.synchronize()

    elapsed = time.perf_counter() - start

    # Verify reconstruction
    unique_keys_cpu = unique_keys.cpu()
    output_indices_cpu = output_indices.cpu()
    keys_cpu = keys.cpu()

    reconstructed = unique_keys_cpu[output_indices_cpu]
    assert torch.equal(reconstructed, keys_cpu), "Reconstruction failed for stress test"

    total_unique = table_offsets.cpu()[-1].item()
    throughput = num_keys / elapsed / 1e6
    print(
        f"Segmented unique stress test: {total_unique} unique from {num_keys} keys in {elapsed*1000:.2f}ms ({throughput:.2f}M keys/s)"
    )


def test_expand_table_ids(setup_device):
    """Test expand_table_ids_cuda (identity mapping, local_batch_size=1)."""
    device = setup_device

    # 3 tables with 5, 8, 3 keys respectively; total 16 elements
    counts = torch.tensor([5, 8, 3], dtype=torch.int64)
    segmented_range = torch.zeros(4, dtype=torch.int64, device=device)
    segmented_range[1:] = torch.cumsum(counts, dim=0).to(device)
    num_elements = segmented_range[-1].item()

    table_ids = expand_table_ids_cuda(segmented_range, num_elements)
    torch.cuda.synchronize()

    assert table_ids.numel() == num_elements
    assert table_ids.dtype == torch.int64

    table_ids_cpu = table_ids.cpu()
    expected = torch.repeat_interleave(torch.arange(3), counts)
    assert torch.equal(
        table_ids_cpu, expected
    ), f"table_ids mismatch: {table_ids_cpu} vs {expected}"

    # Edge: empty input
    empty_ids = expand_table_ids_cuda(segmented_range, 0)
    assert empty_ids.numel() == 0

    print(f"expand_table_ids test passed: {num_elements} elements, 3 tables")


# ============================================================================
# Flagged Compact Tests
# ============================================================================


def _flagged_compact_reference(flags, inputs):
    """Pure-PyTorch reference for flagged_compact."""
    idx = torch.where(flags)[0]
    h_count = idx.numel()
    outputs = []
    for t in inputs:
        if t is None:
            outputs.append(None)
        else:
            outputs.append(t[idx])
    return h_count, idx, outputs


@pytest.mark.parametrize(
    "N, flag_mode, input_spec",
    [
        pytest.param(1000, "random", ["t", "t"], id="basic"),
        pytest.param(512, "all_true", ["t"], id="all_true"),
        pytest.param(512, "all_false", ["t"], id="all_false"),
        pytest.param(0, "random", ["t"], id="empty_input"),
        pytest.param(256, "random", [], id="no_inputs"),
        pytest.param(500, "random", ["t", None], id="optional_none"),
        pytest.param(300, "random", [None, "t", None, "t"], id="multiple_none"),
        pytest.param(4_000_000, "random", ["t", "t", "t"], id="large"),
        pytest.param(1000, "random", ["t"] * 6, id="max_inputs"),
        pytest.param(100, "all_true", ["t"], id="preserves_dtype"),
    ],
)
def test_flagged_compact(setup_device, N, flag_mode, input_spec):
    device = setup_device

    if N == 0:
        flags = torch.empty(0, dtype=torch.bool, device=device)
    elif flag_mode == "all_true":
        flags = torch.ones(N, dtype=torch.bool, device=device)
    elif flag_mode == "all_false":
        flags = torch.zeros(N, dtype=torch.bool, device=device)
    else:
        flags = torch.randint(0, 2, (N,), dtype=torch.bool, device=device)

    inputs = []
    for spec in input_spec:
        if spec is None:
            inputs.append(None)
        elif N == 0:
            inputs.append(torch.empty(0, dtype=torch.int64, device=device))
        else:
            inputs.append(
                torch.randint(0, 2**60, (N,), dtype=torch.int64, device=device)
            )

    h_count, indices, outputs = flagged_compact(flags, inputs)
    ref_count, ref_idx, ref_outputs = _flagged_compact_reference(flags, inputs)

    assert h_count == ref_count, f"count mismatch: {h_count} vs {ref_count}"
    assert torch.equal(indices, ref_idx), "indices mismatch"
    assert len(outputs) == len(ref_outputs)
    for i, (out, ref) in enumerate(zip(outputs, ref_outputs)):
        if ref is None:
            assert out is None, f"output {i} should be None"
        else:
            assert torch.equal(out, ref), f"output {i} mismatch"
            assert out.dtype == torch.int64, f"output {i} dtype mismatch"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])


@pytest.mark.parametrize("reduce", ["max", "min"])
def test_segmented_unique_reduce_without_input_frequencies(setup_device, reduce):
    """No input values: every occurrence counts as 1, so max/min of any key is 1."""
    device = setup_device
    keys = torch.tensor([5, 5, 7, 5, 9, 9], dtype=torch.int64, device=device)
    segmented_range = torch.tensor([0, 6], dtype=torch.int64, device=device)
    empty = torch.empty(0, dtype=torch.int64, device=device)
    num_uniques, _, _, _, freq = segmented_unique_cuda(
        keys, segmented_range, 1, empty, reduce
    )
    torch.cuda.synchronize()
    assert torch.equal(
        freq[: num_uniques.item()],
        torch.ones(num_uniques.item(), dtype=torch.int64, device=device),
    )


def test_segmented_unique_reduce_rejects_unknown(setup_device):
    device = setup_device
    keys = torch.tensor([1, 2], dtype=torch.int64, device=device)
    segmented_range = torch.tensor([0, 2], dtype=torch.int64, device=device)
    with pytest.raises(Exception, match="reduce must be"):
        segmented_unique_cuda(
            keys,
            segmented_range,
            1,
            torch.empty(0, dtype=torch.int64, device=device),
            "avg",
        )


@pytest.mark.parametrize("dtype", [torch.float32, torch.int32])
def test_segmented_unique_rejects_non_int64_frequencies(setup_device, dtype):
    device = setup_device
    keys = torch.tensor([1, 2, 1], dtype=torch.int64, device=device)
    segmented_range = torch.tensor([0, 3], dtype=torch.int64, device=device)
    freq = torch.ones(3, dtype=dtype, device=device)
    with pytest.raises(Exception, match="must be int64"):
        segmented_unique_cuda(keys, segmented_range, 1, freq)


def test_segmented_unique_rejects_non_contiguous_frequencies(setup_device):
    device = setup_device
    keys = torch.tensor([1, 2, 1], dtype=torch.int64, device=device)
    segmented_range = torch.tensor([0, 3], dtype=torch.int64, device=device)
    freq = torch.ones(6, dtype=torch.int64, device=device)[::2]
    with pytest.raises(Exception, match="must be contiguous"):
        segmented_unique_cuda(keys, segmented_range, 1, freq)
