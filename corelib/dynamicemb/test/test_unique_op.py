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
    compact_cache_lookup,
    compact_cache_misses,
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


@pytest.mark.parametrize("stable", [False, True])
@pytest.mark.parametrize("mode", ["count", "sum", "min", "max"])
def test_segmented_unique_warp_reduction(setup_device, monkeypatch, stable, mode):
    # The first warp spans two tables containing the same keys. The last
    # warp is partial, and each group contains non-contiguous lanes.
    if stable:
        monkeypatch.setenv("DEMB_DETERMINISM_MODE", "ON")
    else:
        monkeypatch.delenv("DEMB_DETERMINISM_MODE", raising=False)
    i = torch.arange(1031, device=setup_device)
    keys = i % 3
    offsets = torch.tensor([0, 13, 13, i.numel()], device=setup_device)
    weights = torch.where(i % 2 == 0, 2**35 + i, -(2**36 + i))
    values = weights[:0] if mode == "count" else weights
    n, _, reverse, ends, freq = segmented_unique_cuda(
        keys, offsets, 3, values, "sum" if mode == "count" else mode
    )
    assert n.item() == 6 and ends.tolist() == [0, 3, 3, 6]
    assert freq.dtype == torch.int64
    expected = torch.empty_like(weights)
    combine = {"sum": torch.sum, "min": torch.min, "max": torch.max}.get(mode)
    for table in (i < 13, i >= 13):
        for key in range(3):
            mask = table & (keys == key)
            expected[mask] = mask.sum() if combine is None else combine(weights[mask])
    torch.testing.assert_close(freq[reverse], expected)


@pytest.mark.parametrize("dtype", [torch.int64, torch.uint64])
@pytest.mark.parametrize("mode", ["count", "sum", "min", "max"])
def test_segmented_unique_block_reduction(setup_device, monkeypatch, dtype, mode):
    monkeypatch.delenv("DEMB_DETERMINISM_MODE", raising=False)
    # More distinct nodes than shared slots per slice, with duplicates across
    # warps, a partial final block and the same keys on both sides of a gap.
    n = 2**20 + 13
    split = n // 2
    i = torch.arange(n, device=setup_device)
    keys = i % 509
    offsets = torch.tensor([0, split, split, n], device=setup_device)
    weights = torch.where(i % 3 == 0, 2**40 + i, -(2**39 + i))
    values = weights[:0] if mode == "count" else weights
    count, unique, reverse, ends, freq = segmented_unique_cuda(
        keys.to(dtype), offsets, 3, values, "sum" if mode == "count" else mode
    )
    assert count.item() == 1018 and ends.tolist() == [0, 509, 509, 1018]
    assert torch.equal(unique[:1018].long()[reverse], keys)
    assert torch.equal(reverse >= 509, i >= split)
    # Use the input's table and key to compute the reference independently
    # of both the chain owner and the order of the compacted output.
    group = keys + (i >= split).long() * 509
    expected = torch.empty(1018, device=setup_device, dtype=torch.int64)
    expected.scatter_reduce_(
        0,
        group,
        torch.ones_like(i) if mode == "count" else weights,
        reduce={"min": "amin", "max": "amax"}.get(mode, "sum"),
        include_self=False,
    )
    assert torch.equal(freq[reverse], expected[group])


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


def test_segmented_unique_with_frequency_counters(setup_device):
    """Test segmented unique with frequency counting enabled."""
    device = setup_device
    torch.cuda.get_device_properties(device).multi_processor_count

    num_tables = 4
    num_keys = 100000

    keys_raw = torch.randint(0, 1000, (num_keys,), dtype=torch.int64, device=device)
    table_assignments = torch.randint(
        0, num_tables, (num_keys,), dtype=torch.int64, device=device
    )
    sort_idx, segmented_range = make_segmented_range(
        table_assignments, num_tables, device
    )
    keys = keys_raw[sort_idx]

    # Enable frequency counting by passing an empty tensor (numel==0)
    # This enables counting with each key occurrence counted as 1
    empty_freq_tensor = torch.empty(0, dtype=torch.int64, device=device)

    (
        num_uniques,
        unique_keys,
        output_indices,
        table_offsets,
        freq_counters,
    ) = segmented_unique_cuda(keys, segmented_range, num_tables, empty_freq_tensor)
    torch.cuda.synchronize()

    # freq_counters should have values
    total_unique = num_uniques.item()
    assert (
        freq_counters.numel() == num_keys
    ), "freq_counters should have num_keys elements"

    # Sum of frequencies should equal num_keys (each input counted once)
    freq_sum = freq_counters[:total_unique].sum().item()
    assert (
        freq_sum == num_keys
    ), f"Sum of frequencies should be {num_keys}, got {freq_sum}"

    # Verify reconstruction still works
    unique_keys_cpu = unique_keys.cpu()
    output_indices_cpu = output_indices.cpu()
    keys_cpu = keys.cpu()

    reconstructed = unique_keys_cpu[output_indices_cpu]
    assert torch.equal(
        reconstructed, keys_cpu
    ), "Reconstruction failed with freq counters"

    print(
        f"Segmented unique with frequency counters test passed: {total_unique} unique, freq_sum={freq_sum}"
    )


def test_segmented_unique_with_custom_frequencies(setup_device):
    """Test segmented unique with custom input frequencies."""
    device = setup_device
    torch.cuda.get_device_properties(device).multi_processor_count

    num_tables = 2
    num_keys = 1000

    keys_raw = torch.randint(0, 100, (num_keys,), dtype=torch.int64, device=device)
    table_assignments = torch.randint(
        0, num_tables, (num_keys,), dtype=torch.int64, device=device
    )
    sort_idx, segmented_range = make_segmented_range(
        table_assignments, num_tables, device
    )
    keys = keys_raw[sort_idx]

    # Custom frequencies: each key occurrence has frequency 2 (sorted same as keys)
    input_frequencies = torch.full((num_keys,), 2, dtype=torch.int64, device=device)

    (
        num_uniques,
        unique_keys,
        output_indices,
        table_offsets,
        freq_counters,
    ) = segmented_unique_cuda(keys, segmented_range, num_tables, input_frequencies)
    torch.cuda.synchronize()

    total_unique = num_uniques.item()

    # Sum of frequencies should equal 2 * num_keys (each input counted as 2)
    freq_sum = freq_counters[:total_unique].sum().item()
    assert (
        freq_sum == 2 * num_keys
    ), f"Sum of frequencies should be {2 * num_keys}, got {freq_sum}"

    # Verify reconstruction still works
    unique_keys_cpu = unique_keys.cpu()
    output_indices_cpu = output_indices.cpu()
    keys_cpu = keys.cpu()

    reconstructed = unique_keys_cpu[output_indices_cpu]
    assert torch.equal(
        reconstructed, keys_cpu
    ), "Reconstruction failed with custom freq"

    print(f"Segmented unique with custom frequencies test passed: freq_sum={freq_sum}")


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


@pytest.mark.parametrize("mode", ["empty", "all_hits", "resident", "all_new", "mixed"])
@pytest.mark.parametrize("with_scores", [False, True])
@pytest.mark.parametrize("with_backfills", [False, True])
def test_compact_cache_misses(setup_device, mode, with_scores, with_backfills):
    size = 0 if mode == "empty" else 16391
    positions = torch.arange(size, dtype=torch.int64, device=setup_device)
    keys = (positions * 7 + 3).view(torch.uint64)
    table_ids = positions // 4096
    founds = positions % 3 == 0
    storage_rows = torch.where(positions % 5 < 2, -1, positions)
    if mode == "all_hits":
        founds.fill_(True)
    elif mode == "all_new":
        founds.fill_(False)
        storage_rows.fill_(-1)
    elif mode == "resident":
        storage_rows = positions

    # Include scores whose high bit is set, since selection copies raw bits.
    scores = (-positions - 1).view(torch.uint64) if with_scores else None
    if with_backfills:
        misses, new, backfills = compact_cache_lookup(
            founds, keys, table_ids, storage_rows, scores, True
        )
        assert torch.equal(backfills, (founds & (storage_rows < 0)).nonzero().flatten())
    else:
        misses, new = compact_cache_misses(
            founds, keys, table_ids, storage_rows, scores
        )
    miss_pos = (~founds).nonzero().flatten()
    new_pos = (storage_rows[miss_pos] < 0).nonzero().flatten()
    new_unique_pos = miss_pos[new_pos]

    assert misses[0] == miss_pos.numel()
    assert torch.equal(misses[1], miss_pos)
    assert misses[2].dtype == keys.dtype
    assert torch.equal(misses[2].view(torch.int64), keys.view(torch.int64)[miss_pos])
    assert torch.equal(misses[3], table_ids[miss_pos])
    assert torch.equal(misses[4], storage_rows[miss_pos])
    assert new[0] == new_pos.numel()
    assert torch.equal(new[1], new_pos)
    assert new[2].dtype == keys.dtype
    assert torch.equal(new[2].view(torch.int64), keys.view(torch.int64)[new_unique_pos])
    assert torch.equal(new[3], table_ids[new_unique_pos])
    if scores is None:
        assert new[4] is None
    else:
        assert new[4].dtype == scores.dtype
        assert torch.equal(
            new[4].view(torch.int64), scores.view(torch.int64)[new_unique_pos]
        )


if __name__ == "__main__":
    pytest.main([__file__, "-v"])


@pytest.mark.parametrize("reduce", ["sum", "max", "min"])
@pytest.mark.parametrize("num_keys,key_range", [(1000, 100), (200000, 5000)])
def test_segmented_unique_reduce(setup_device, reduce, num_keys, key_range):
    """A repeated key's value is reduced by `reduce` (sum / max / min)."""
    device = setup_device
    num_tables = 3

    keys_raw = torch.randint(
        0, key_range, (num_keys,), dtype=torch.int64, device=device
    )
    table_assignments = torch.randint(
        0, num_tables, (num_keys,), dtype=torch.int64, device=device
    )
    sort_idx, segmented_range = make_segmented_range(
        table_assignments, num_tables, device
    )
    keys = keys_raw[sort_idx]
    # Large non-negative values: a narrower accumulator would lose bits.
    values = torch.randint(0, 2**40, (num_keys,), dtype=torch.int64, device=device)

    num_uniques, unique_keys, output_indices, _, freq = segmented_unique_cuda(
        keys, segmented_range, num_tables, values, reduce
    )
    torch.cuda.synchronize()

    total_unique = num_uniques.item()
    assert torch.equal(unique_keys[:total_unique][output_indices], keys)

    # Reference: reduce `values` into the unique slot each input maps to.
    ref_op = {"sum": "sum", "max": "amax", "min": "amin"}[reduce]
    init = {"sum": 0, "max": 0, "min": 2**62}[reduce]
    # Every unique slot has at least one occurrence, so include_self=False
    # leaves no slot at `init`.
    expected = torch.full((total_unique,), init, dtype=torch.int64, device=device)
    expected.scatter_reduce_(
        0, output_indices, values, reduce=ref_op, include_self=(reduce == "sum")
    )
    assert torch.equal(freq[:total_unique], expected)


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
