# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0

"""HBM-direct output when inserts compete for slots."""

import pytest
import torch

from prefetch_helpers import DIM, Pooling, Score, batch, make_model

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


@pytest.mark.parametrize("retain", [True, False])
def test_hbm_direct_protects_new_keys_across_waves(monkeypatch, retain):
    monkeypatch.setenv("DEMB_DETERMINISM_MODE", "1")
    model = make_model(capacity=128, score=Score.LFU, retain=retain)
    table = model.tables.key_index_map
    assert table.capacity() == 128
    old = torch.arange(1, 129, device="cuda")
    with torch.no_grad():
        model(*batch(old.repeat_interleave(10)))
    assert not table._ref_counter.any()
    assert (table.gather_score_blocks(0, old - 1) == 10).all()

    # The first newcomer is the unique LFU minimum when the second wave starts.
    keys = old.new_tensor([129, 130])
    destination = torch.full((2, DIM), torch.nan, device="cuda")
    model.output_alloc = lambda *args: (destination, None)
    output = model(*batch(keys))
    assert output.data_ptr() == destination.data_ptr()
    torch.testing.assert_close(output, keys.float()[:, None].expand(-1, DIM))
    slots = table.slots_of(keys, torch.zeros_like(keys))
    assert (slots >= 0).all() and slots[0] != slots[1]
    assert (table._ref_counter[slots] == 1).all()
    output.sum().backward()
    assert not table._ref_counter.any()

    evicted = old[table.slots_of(old, torch.zeros_like(old)) < 0]
    assert evicted.numel() == 2
    if retain:
        assert sorted(model.pop_evicted_keys()["t"].tolist()) == evicted.tolist()


@pytest.mark.usefixtures("nan_for_unwritten_memory")
@pytest.mark.parametrize("deterministic", [True, False])
@pytest.mark.parametrize(
    "pooling,dtype",
    [
        (Pooling.NONE, torch.float32),
        (Pooling.NONE, torch.float16),
        (Pooling.SUM, torch.float32),
    ],
)
def test_hbm_direct_zeroes_unplaced_rows(monkeypatch, deterministic, pooling, dtype):
    if deterministic:
        monkeypatch.setenv("DEMB_DETERMINISM_MODE", "1")
    else:
        monkeypatch.delenv("DEMB_DETERMINISM_MODE", raising=False)
    model = make_model(
        capacity=128, score=Score.LFU, retain=True, pooling=pooling, output_dtype=dtype
    )
    old = torch.arange(1, 129, device="cuda")
    previous = model(*batch(old))  # Backward has not released these pins yet.
    keys = old.new_tensor([129, 1, 129])
    output = model(*batch(keys))
    expected = torch.zeros_like(output)
    expected[1].fill_(1)
    torch.testing.assert_close(output, expected)
    output.sum().backward()
    previous.sum().backward()
    assert not model.tables.key_index_map._ref_counter.any()
    assert not model.pop_evicted_keys()["t"].numel()
