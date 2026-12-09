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

import pytest
import torch
from dynamicemb import DynamicEmbInitializerArgs, DynamicEmbInitializerMode
from dynamicemb.initializer import MultiTableInitializer, NormalInitializer
from dynamicemb_extensions import CurandStateContext, normal_init

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")

DIM = 16
NUM_ROWS = 32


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


def _initialize(initializer, device, table_ids=None):
    """Initialize one buffer; the random modes take no keys."""
    buffer = torch.empty(NUM_ROWS, DIM, device=device)
    indices = torch.arange(NUM_ROWS, dtype=torch.int64, device=device)
    initializer(buffer, None, table_ids, indices)
    return buffer


def _make_normal(device):
    return MultiTableInitializer.create(
        [_args(DynamicEmbInitializerMode.NORMAL)], device
    )


def _initialize_once(args_list, device, seed=7, table_ids=None):
    """Initialize one buffer from a seeded initializer and return it and its table ids."""
    torch.manual_seed(seed)
    initializer = MultiTableInitializer.create(args_list, device)
    return _initialize(initializer, device, table_ids), table_ids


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
    table_ids = torch.tensor(
        [0] * (NUM_ROWS // 2) + [1] * (NUM_ROWS // 2),
        dtype=torch.int64,
        device=device,
    )

    buffer, _ = _initialize_once(args_list, device, seed=9, table_ids=table_ids)
    for tid, (lower, upper) in enumerate(((-1.0, -0.5), (0.5, 1.0))):
        rows = buffer[table_ids == tid]
        assert float(rows.min()) >= lower and float(rows.max()) <= upper


def test_seeded_initializers_replay_and_advance(monkeypatch, device):
    monkeypatch.setenv("DEMB_DETERMINISM_MODE", "1")

    def one_round():
        torch.manual_seed(11)
        first = _make_normal(device)
        second = _make_normal(device)
        return (
            _initialize(first, device),
            _initialize(first, device),
            _initialize(second, device),
        )

    a1, a2, b1 = one_round()
    # Each initializer draws its own seed, and a later call continues its
    # stream instead of restarting it.
    assert not torch.equal(a1, b1)
    assert not torch.equal(a1, a2)

    # Replaying the seed and the creation/call order replays all three draws.
    for actual, expected in zip(one_round(), (a1, a2, b1)):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)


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


def _seed_worker(rank, output_dir, seed):
    """One independent process: seed the RNG, initialize, save the buffer."""
    os.environ["DEMB_DETERMINISM_MODE"] = "1"
    device = torch.device("cuda", torch.cuda.current_device())
    buffer, _ = _initialize_once(
        [_args(DynamicEmbInitializerMode.NORMAL)], device, seed=seed
    )
    torch.cuda.synchronize()
    torch.save(buffer.detach().cpu(), output_dir / f"run{rank}.pt")


def test_two_processes_seed_the_same_embeddings(tmp_path):
    """Independent processes with the same seed and the same construction order
    must draw the same initial state."""
    torch.multiprocessing.spawn(_seed_worker, args=(tmp_path, 123), nprocs=2)

    first, second = (
        torch.load(tmp_path / f"run{rank}.pt", weights_only=True) for rank in range(2)
    )
    assert first.shape == (NUM_ROWS, DIM)
    torch.testing.assert_close(first, second, rtol=0, atol=0)
