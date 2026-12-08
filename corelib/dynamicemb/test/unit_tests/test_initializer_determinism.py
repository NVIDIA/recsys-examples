# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0

"""Embedding initialization seeded from the PyTorch RNG.

By default a random initializer takes its cuRAND seed from the OS, so the same
script draws different embeddings on every run. In deterministic mode the seed
is drawn from the PyTorch CPU RNG instead, with the distributed rank mixed in,
so seeding the RNG before constructing the modules reproduces the initial
state. These tests cover the in-process guarantees and two independent
processes.

Run (from ``corelib/dynamicemb``)::

    python -m pytest test/unit_tests/test_initializer_determinism.py -q
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch
from dynamicemb import DynamicEmbInitializerArgs, DynamicEmbInitializerMode
from dynamicemb.initializer import MultiTableInitializer, NormalInitializer
from dynamicemb_extensions import CurandStateContext, normal_init

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")

DIM = 16
NUM_ROWS = 32

# Unique within each table, and repeated across the two, so the per-table
# parameter test can tell which rows belong to which table.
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
    first = _make_normal(device)
    a1 = _initialize(first, device)
    a2 = _initialize(first, device)

    # Replaying the seed and the creation order replays the stream, and the
    # second draw still differs from the first: the state keeps moving.
    torch.manual_seed(3)
    second = _make_normal(device)
    b1 = _initialize(second, device)
    b2 = _initialize(second, device)

    torch.testing.assert_close(a1, b1, rtol=0, atol=0)
    torch.testing.assert_close(a2, b2, rtol=0, atol=0)
    assert not torch.equal(a1, a2)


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


def _seed_worker(output: Path, seed: int) -> None:
    """One independent process: seed the RNG, initialize, save the buffer."""
    os.environ["DEMB_DETERMINISM_MODE"] = "1"
    device = torch.device("cuda", torch.cuda.current_device())
    buffer, _ = _initialize_once(
        [_args(DynamicEmbInitializerMode.NORMAL)], device, seed=seed
    )
    torch.cuda.synchronize()
    torch.save(buffer.detach().cpu(), output)


def test_two_processes_seed_the_same_embeddings(tmp_path):
    """Independent processes with the same seed and the same construction order
    must draw the same initial state."""
    root = Path(__file__).resolve().parents[2]
    env = dict(os.environ)
    env["PYTHONPATH"] = str(root) + (
        os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else ""
    )

    outputs = []
    for ordinal in range(2):
        output = tmp_path / f"run{ordinal}.pt"
        subprocess.run(
            [
                sys.executable,
                str(Path(__file__).resolve()),
                "--worker",
                str(output),
                "123",
            ],
            cwd=root,
            env=env,
            check=True,
        )
        outputs.append(output)

    first, second = (torch.load(path, weights_only=True) for path in outputs)
    assert first.shape == (len(KEYS), DIM)
    torch.testing.assert_close(first, second, rtol=0, atol=0)


if __name__ == "__main__":
    if len(sys.argv) == 4 and sys.argv[1] == "--worker":
        _seed_worker(Path(sys.argv[2]), int(sys.argv[3]))
    else:
        raise SystemExit("This file is a pytest module; --worker is internal.")
