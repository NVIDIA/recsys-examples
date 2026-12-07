# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0

"""Deterministic embedding initialization and canonical training-row order.

A key's embedding is drawn by the thread that happens to process its position
in the unique op's output, and that output is filled with atomics. Under the
same seed, then, a key could still receive a different vector from run to run.
Deterministic mode draws the cuRAND seed from the PyTorch RNG, while upstream
lookup paths put rows in ``(table_id, key)`` order. These tests also cover canonicalized unique
rows and missing rows from external storage. The end-to-end test checks two
independent processes.

Run (from ``corelib/dynamicemb``)::

    python -m pytest test/unit_tests/test_initializer_determinism.py -q
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import dynamicemb.batched_dynamicemb_function as batched
import pytest
import torch
from dynamicemb import (
    DynamicEmbCheckMode,
    DynamicEmbInitializerArgs,
    DynamicEmbInitializerMode,
    DynamicEmbPoolingMode,
    DynamicEmbScoreStrategy,
    DynamicEmbTableOptions,
)
from dynamicemb.batched_dynamicemb_tables import BatchedDynamicEmbeddingTablesV2
from dynamicemb.initializer import MultiTableInitializer, NormalInitializer
from dynamicemb.types import CopyMode
from dynamicemb_extensions import (
    CurandStateContext,
    EvictStrategy,
    PaddedBufferView,
    normal_init,
)

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")

DIM = 16
NUM_ROWS = 32

# Unique within each table, and repeated across the two, so a table-blind sort
# cannot order them.
KEYS = [11, 3, 25, 7, 31, 11, 3, 19, 7, 5]
TABLE_IDS = [0, 0, 0, 0, 0, 1, 1, 1, 1, 1]


@pytest.fixture
def device():
    return torch.device("cuda", torch.cuda.current_device())


def _args(mode: DynamicEmbInitializerMode) -> DynamicEmbInitializerArgs:
    if mode is DynamicEmbInitializerMode.NORMAL:
        return DynamicEmbInitializerArgs(mode=mode, mean=0.5, std_dev=2.0)
    if mode is DynamicEmbInitializerMode.TRUNCATED_NORMAL:
        return DynamicEmbInitializerArgs(
            mode=mode, mean=0.0, std_dev=1.0, lower=-1.0, upper=1.0
        )
    return DynamicEmbInitializerArgs(mode=mode, lower=-0.5, upper=0.5)


def _rows(device):
    return (
        torch.tensor(KEYS, dtype=torch.int64, device=device),
        torch.tensor(TABLE_IDS, dtype=torch.int64, device=device),
    )


def _initialize(initializer, device, rows=None):
    keys, table_ids = _rows(device) if rows is None else rows
    buffer = torch.empty(keys.numel(), DIM, device=device)
    indices = torch.arange(keys.numel(), dtype=torch.int64, device=device)
    initializer(buffer, keys, table_ids, indices)
    return buffer


def _make_normal(device):
    return MultiTableInitializer.create(
        [_args(DynamicEmbInitializerMode.NORMAL)], device
    )


def _initialize_once(args_list, device, seed=7):
    """Initialize one buffer from a seeded initializer and return it and its table ids."""
    keys, table_ids = _rows(device)
    torch.manual_seed(seed)
    initializer = MultiTableInitializer.create(args_list, device)
    buffer = torch.empty(keys.numel(), DIM, device=device)
    indices = torch.arange(keys.numel(), dtype=torch.int64, device=device)
    initializer(buffer, keys, table_ids, indices)
    return buffer, table_ids


def test_seeded_curand_context(device):
    indices = torch.arange(NUM_ROWS, dtype=torch.int64, device=device)
    a, b, c = (torch.empty(NUM_ROWS, DIM, device=device) for _ in range(3))
    normal_init(a, indices, CurandStateContext(1234), 0.0, 1.0)
    normal_init(b, indices, CurandStateContext(1234), 0.0, 1.0)
    normal_init(c, indices, CurandStateContext(5678), 0.0, 1.0)
    torch.testing.assert_close(a, b, rtol=0, atol=0)
    assert not torch.equal(a, c)


@pytest.mark.parametrize(
    "mode",
    [
        DynamicEmbInitializerMode.NORMAL,
        DynamicEmbInitializerMode.TRUNCATED_NORMAL,
        DynamicEmbInitializerMode.UNIFORM,
    ],
    ids=["normal", "truncated_normal", "uniform"],
)
def test_deterministic_mode_replays_seeded_initialization(monkeypatch, device, mode):
    monkeypatch.setenv("DEMB_DETERMINISM_MODE", "1")
    first, _ = _initialize_once([_args(mode)], device)
    second, _ = _initialize_once([_args(mode)], device)
    torch.testing.assert_close(first, second, rtol=0, atol=0)


def test_deterministic_mode_keeps_per_table_parameters(monkeypatch, device):
    """Each row must use the bounds of its own table."""
    monkeypatch.setenv("DEMB_DETERMINISM_MODE", "1")
    args_list = [
        DynamicEmbInitializerArgs(
            mode=DynamicEmbInitializerMode.UNIFORM, lower=-1.0, upper=-0.5
        ),
        DynamicEmbInitializerArgs(
            mode=DynamicEmbInitializerMode.UNIFORM, lower=0.5, upper=1.0
        ),
    ]

    buffer, table_ids = _initialize_once(args_list, device, seed=9)
    for tid, (lower, upper) in enumerate(((-1.0, -0.5), (0.5, 1.0))):
        rows = buffer[table_ids == tid]
        assert float(rows.min()) >= lower and float(rows.max()) <= upper


def test_each_initializer_draws_its_own_seed(monkeypatch, device):
    monkeypatch.setenv("DEMB_DETERMINISM_MODE", "1")

    torch.manual_seed(11)
    first = _make_normal(device)
    second = _make_normal(device)
    a = _initialize(first, device)
    b = _initialize(second, device)
    assert not torch.equal(a, b)

    # Replaying the seed and the creation order replays both draws.
    torch.manual_seed(11)
    first_again = _make_normal(device)
    second_again = _make_normal(device)
    torch.testing.assert_close(a, _initialize(first_again, device), rtol=0, atol=0)
    torch.testing.assert_close(b, _initialize(second_again, device), rtol=0, atol=0)


def test_a_later_call_continues_the_stream(monkeypatch, device):
    monkeypatch.setenv("DEMB_DETERMINISM_MODE", "1")
    torch.manual_seed(3)
    initializer = _make_normal(device)
    a = _initialize(initializer, device)
    b = _initialize(initializer, device)
    assert not torch.equal(a, b)


def test_the_rank_is_part_of_the_seed(monkeypatch, device):
    monkeypatch.setenv("DEMB_DETERMINISM_MODE", "1")
    monkeypatch.setattr(torch.distributed, "is_available", lambda: True)
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)

    buffers = []
    for rank in (0, 1):
        monkeypatch.setattr(torch.distributed, "get_rank", lambda rank=rank: rank)
        torch.manual_seed(5)
        buffers.append(_initialize(_make_normal(device), device))

    assert not torch.equal(buffers[0], buffers[1])


def test_default_mode_leaves_the_torch_rng_alone(monkeypatch):
    monkeypatch.delenv("DEMB_DETERMINISM_MODE", raising=False)
    torch.manual_seed(123)
    before = torch.get_rng_state()
    NormalInitializer(_args(DynamicEmbInitializerMode.NORMAL))
    assert torch.equal(torch.get_rng_state(), before)


def _assert_unique_outputs_equal(first, second):
    for a, b in zip(first, second):
        if a is None:
            assert b is None
        else:
            torch.testing.assert_close(a, b, rtol=0, atol=0)


def test_segmented_unique_canonicalizes_scrambled_rows(monkeypatch, device):
    """Even an adversarial unique op cannot change row ids or reverse indices."""
    monkeypatch.setenv("DEMB_DETERMINISM_MODE", "1")
    original = batched.segmented_unique_cuda
    keys = torch.tensor(
        [31, 3, 11, 3, 11, 7, 5, 25, 7, 25], dtype=torch.int64, device=device
    )
    segment_range = torch.tensor([0, 4, 7, 10], dtype=torch.int64, device=device)
    frequencies = torch.ones_like(keys)

    def install_scrambler(permutation):
        def scrambled_unique(*args):
            (
                num_uniques,
                unique_keys,
                reverse_indices,
                table_offsets,
                freq_counters,
            ) = original(*args)
            total = table_offsets[-1].item()
            perm = torch.tensor(permutation, dtype=torch.int64, device=device)
            assert perm.numel() == total
            inverse = torch.empty_like(perm)
            inverse[perm] = torch.arange(total, device=device)

            scrambled_keys = unique_keys.clone()
            scrambled_keys[:total] = unique_keys[perm]
            scrambled_frequencies = freq_counters.clone()
            if freq_counters.numel() > 0:
                scrambled_frequencies[:total] = freq_counters[perm]
            return (
                num_uniques,
                scrambled_keys,
                inverse[reverse_indices],
                table_offsets,
                scrambled_frequencies,
            )

        monkeypatch.setattr(batched, "segmented_unique_cuda", scrambled_unique)

    outputs = []
    # Unique output is segmented by table, so perturb rows only within each
    # table's range; crossing table_offsets would make the mock itself invalid.
    for permutation in ([2, 1, 0, 5, 4, 3, 7, 6], [1, 2, 0, 4, 5, 3, 6, 7]):
        install_scrambler(permutation)
        outputs.append(batched.segmented_unique(keys, segment_range, None, frequencies))

    _assert_unique_outputs_equal(outputs[0], outputs[1])
    unique, reverse, offsets, scores, sizes = outputs[0]
    assert unique.cpu().tolist() == [3, 11, 31, 5, 7, 11, 7, 25]
    assert offsets.cpu().tolist() == [0, 3, 6, 8]
    assert scores.cpu().tolist() == [2, 1, 1, 1, 1, 1, 1, 2]
    assert sizes.tolist() == [3, 3, 2]
    torch.testing.assert_close(unique[reverse], keys, rtol=0, atol=0)


def test_segmented_unique_uint64_uses_the_initializer_key_order(monkeypatch, device):
    monkeypatch.setenv("DEMB_DETERMINISM_MODE", "1")
    high = 1 << 63
    keys = torch.tensor(
        [2 * high - 1, 7, high + 1, high, 7], dtype=torch.uint64, device=device
    )
    segment_range = torch.tensor([0, keys.numel()], dtype=torch.int64, device=device)
    unique, reverse, _, scores, _ = batched.segmented_unique(keys, segment_range)

    assert unique.cpu().tolist() == [high, high + 1, 2 * high - 1, 7]
    assert scores is None
    reconstructed = unique.view(torch.int64)[reverse].view(torch.uint64)
    torch.testing.assert_close(reconstructed, keys, rtol=0, atol=0)


class ReversedMissingStorage:
    """External storage that deliberately breaks the missing-row order."""

    def __init__(self, device, dtype=torch.int64):
        self.device = device
        self.dtype = dtype
        self.inserted = None

    def find(self, unique_keys, unique_table_ids, copy_mode, score_input):
        assert copy_mode == CopyMode.VALUE
        found_values = torch.zeros(
            unique_keys.numel(), 1, dtype=torch.float32, device=self.device
        )
        found_values[1, 0] = 20
        return (
            3,
            torch.tensor([40, 10, 30], dtype=self.dtype, device=self.device),
            torch.tensor([3, 0, 2], dtype=torch.int64, device=self.device),
            torch.zeros(3, dtype=torch.int64, device=self.device),
            torch.tensor([40000, 10000, 30000], dtype=self.dtype, device=self.device),
            torch.tensor([False, True, False, False], device=self.device),
            None,
            found_values,
        )

    def insert(self, keys, table_ids, values, scores):
        self.inserted = tuple(
            tensor.clone() for tensor in (keys, table_ids, values, scores)
        )


class KeyInitializer:
    """A custom initializer: only the original four positional arguments."""

    def __init__(self):
        self.indices = None

    def __call__(self, buffer, keys, table_ids, indices):
        self.indices = indices.clone()
        int64_keys = keys.view(torch.int64) if keys.dtype == torch.uint64 else keys
        buffer[indices] = int64_keys[indices, None].to(buffer.dtype)


@pytest.mark.parametrize("dtype", [torch.int64, torch.uint64])
def test_external_storage_missing_rows_are_sorted_before_initialization(
    monkeypatch, device, dtype
):
    monkeypatch.setenv("DEMB_DETERMINISM_MODE", "1")
    storage = ReversedMissingStorage(device, dtype)
    initializer = KeyInitializer()
    unique_keys = torch.tensor([10, 20, 30, 40], dtype=dtype, device=device)
    unique_table_ids = torch.zeros_like(unique_keys, dtype=torch.int64)
    padded_view = PaddedBufferView(
        torch.ones(1, dtype=torch.int64, device=device), 1, 1, False
    )

    values, persisted = batched._generic_forward_path(
        storage,
        None,
        unique_keys,
        unique_table_ids,
        padded_view,
        torch.float32,
        initializer,
        EvictStrategy.KLfu,
        torch.ones_like(unique_keys, dtype=torch.int64),
        None,
    )

    assert initializer.indices.cpu().tolist() == [0, 2, 3]
    assert values.values[:, 0].cpu().tolist() == [10, 20, 30, 40]
    assert persisted.cpu().tolist() == [0, 1, 2, 3]
    keys, table_ids, inserted_values, scores = storage.inserted
    assert keys.cpu().tolist() == [10, 30, 40]
    assert table_ids.cpu().tolist() == [0, 0, 0]
    assert inserted_values[:, 0].cpu().tolist() == [10, 30, 40]
    assert scores.cpu().tolist() == [10000, 30000, 40000]


def _worker(output: Path, seed: int, reverse: bool) -> None:
    """One independent process: initialize ``KEYS`` and save each key's vector."""
    os.environ["DEMB_DETERMINISM_MODE"] = "1"
    torch.manual_seed(seed)
    device = torch.device("cuda", torch.cuda.current_device())
    options = DynamicEmbTableOptions(
        index_type=torch.int64,
        embedding_dtype=torch.float32,
        device_id=torch.cuda.current_device(),
        dim=8,
        max_capacity=4096,
        bucket_capacity=128,
        safe_check_mode=DynamicEmbCheckMode.IGNORE,
        local_hbm_for_values=64 * 1024**2,
        score_strategy=DynamicEmbScoreStrategy.NO_EVICTION,
        caching=False,
        initializer_args=DynamicEmbInitializerArgs(
            mode=DynamicEmbInitializerMode.NORMAL, mean=0.0, std_dev=1.0
        ),
    )
    model = BatchedDynamicEmbeddingTablesV2(
        table_options=[options],
        output_dtype=torch.float32,
        table_names=["t_0"],
        feature_table_map=[0],
        pooling_mode=DynamicEmbPoolingMode.SUM,
        use_index_dedup=False,
    )

    keys = [17, 3, 29, 3, 11, 23, 17, 5, 29, 11]
    if reverse:
        keys = keys[::-1]
    indices = torch.tensor(keys, dtype=torch.int64, device=device)
    offsets = torch.arange(len(keys) + 1, dtype=torch.int64, device=device)
    with torch.no_grad():
        out = model(indices, offsets)
    torch.cuda.synchronize()

    # One key per bag, so out[i] is keys[i]'s embedding. Duplicates share a row;
    # keep one vector per distinct key.
    order = sorted(set(keys))
    embs = torch.stack([out[keys.index(key)] for key in order]).detach().cpu()
    torch.save({"keys": torch.tensor(order), "embs": embs}, output)


def test_two_processes_give_each_key_the_same_vector(tmp_path):
    """The end-to-end form of the guarantee: independent processes, same seed,
    different input orders, same vector for every key."""
    root = Path(__file__).resolve().parents[2]
    env = dict(os.environ)
    env["PYTHONPATH"] = str(root) + (
        os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else ""
    )

    outputs = []
    for ordinal, reverse in enumerate((False, True)):
        output = tmp_path / f"run{ordinal}.pt"
        subprocess.run(
            [
                sys.executable,
                str(Path(__file__).resolve()),
                "--worker",
                str(output),
                "123",
                "1" if reverse else "0",
            ],
            cwd=root,
            env=env,
            check=True,
        )
        outputs.append(output)

    first, second = (torch.load(path, weights_only=True) for path in outputs)
    torch.testing.assert_close(first["keys"], second["keys"])
    torch.testing.assert_close(first["embs"], second["embs"], rtol=0, atol=0)


if __name__ == "__main__":
    if len(sys.argv) == 5 and sys.argv[1] == "--worker":
        _worker(Path(sys.argv[2]), int(sys.argv[3]), sys.argv[4] == "1")
    else:
        raise SystemExit("This file is a pytest module; --worker is internal.")
