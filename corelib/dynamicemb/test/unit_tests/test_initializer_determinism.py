# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0

"""Random embedding initialization under deterministic mode.

A key's embedding is drawn by the thread that happens to process its position
in the unique op's output, and that output is filled with atomics. Under the
same seed, then, a key could still receive a different vector from run to run.
Deterministic mode draws the cuRAND seed from the PyTorch RNG and initializes
rows in ``(table_id, key)`` order; these tests pin both halves of that, and the
end-to-end test checks them across two independent processes.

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
from dynamicemb_extensions import CurandStateContext, normal_init

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")

DIM = 16
NUM_ROWS = 32

# Unique within each table, and repeated across the two, so a table-blind sort
# cannot order them.
KEYS = [11, 3, 25, 7, 31, 11, 3, 19, 7, 5]
TABLE_IDS = [0, 0, 0, 0, 0, 1, 1, 1, 1, 1]
# The same rows visited in another order; the initializer must undo it.
SHUFFLE = [5, 2, 9, 0, 7, 3, 8, 1, 6, 4]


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


def _assert_order_independent(args_list, device, seed=7, key_dtype=torch.int64):
    """Same rows and seed, two index orders: the rows must come out equal.

    Returns the initialized buffer and its table ids, so a caller can check
    more about the values.
    """
    keys, table_ids = _rows(device)
    keys = keys.to(key_dtype)
    order = torch.arange(keys.numel(), dtype=torch.int64, device=device)
    shuffled = torch.tensor(SHUFFLE, dtype=torch.int64, device=device)
    buffers = []
    for indices in (order, shuffled):
        torch.manual_seed(seed)
        initializer = MultiTableInitializer.create(args_list, device)
        buffer = torch.empty(keys.numel(), DIM, device=device)
        initializer(buffer, keys, table_ids, indices)
        buffers.append(buffer)
    torch.testing.assert_close(buffers[0], buffers[1], rtol=0, atol=0)
    return buffers[0], table_ids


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
def test_deterministic_mode_pins_every_key_to_its_vector(monkeypatch, device, mode):
    monkeypatch.setenv("DEMB_DETERMINISM_MODE", "1")
    _assert_order_independent([_args(mode)], device)


def test_deterministic_mode_keeps_per_table_parameters(monkeypatch, device):
    """The canonical order must not disturb which table's bounds a row gets."""
    monkeypatch.setenv("DEMB_DETERMINISM_MODE", "1")
    args_list = [
        DynamicEmbInitializerArgs(
            mode=DynamicEmbInitializerMode.UNIFORM, lower=-1.0, upper=-0.5
        ),
        DynamicEmbInitializerArgs(
            mode=DynamicEmbInitializerMode.UNIFORM, lower=0.5, upper=1.0
        ),
    ]

    buffer, table_ids = _assert_order_independent(args_list, device, seed=9)
    for tid, (lower, upper) in enumerate(((-1.0, -0.5), (0.5, 1.0))):
        rows = buffer[table_ids == tid]
        assert float(rows.min()) >= lower and float(rows.max()) <= upper


def test_uint64_keys_are_ordered_too(monkeypatch, device):
    """The canonical order must not need an argsort kernel uint64 lacks."""
    monkeypatch.setenv("DEMB_DETERMINISM_MODE", "1")
    _assert_order_independent(
        [_args(DynamicEmbInitializerMode.NORMAL)], device, key_dtype=torch.uint64
    )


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
