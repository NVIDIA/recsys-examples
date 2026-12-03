# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A key storage evicts for a new key of the same batch still reads its own row.

A prefetch that brings a key from storage into the cache reads the key's row from
storage. Storage is not pinned: when its bucket is full, a new key with a higher
score takes the place of the key with the lowest score, and inherits its row. If
the new keys of a batch are put into storage before the rows of the keys the cache
lacks are read, a key of the batch that storage evicts for one of them is read
back as the new key's value (its embedding and its optimizer state).

Storage here has 512 buckets of 128 slots, and a cache of 4096 slots. Twice as
many keys as storage holds go through it first, in order of their scores, so that
every bucket is full and most keys storage holds are not in the cache. A batch of
keys storage has and the cache lacks, scored lowest, and of new keys scored
highest follows: each new key evicts the lowest of its bucket, which is one of
the first more often than not. Every key has to read its own initial value (the
DEBUG initializer writes ``key % 100000`` in each element, and the learning rate
is 0).
"""

import os
import sys

import pytest
import torch
from dynamicemb import DynamicEmbScoreStrategy

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "erase_async"))
from helpers import BUCKET, DIM, build_de_table, train_step  # noqa: E402

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")

S = DynamicEmbScoreStrategy
CACHE_ROWS = 1024  # one bucket of the cache; with its overflow area, 4096 slots
STORAGE_ROWS = 1 << 16
CHUNK = 2048
RESIDENT = 1500  # keys of the batch that storage has and the cache lacks
NEW = 1500  # new keys of the batch


def build():
    return build_de_table(
        torch.cuda.current_device(),
        S.PRECISE_CUSTOMIZED,
        caching=True,
        local_hbm_for_values=CACHE_ROWS * DIM * 4,
        max_capacity=STORAGE_ROWS,
        init_capacity=STORAGE_ROWS,
    )


@pytest.mark.parametrize("impl", ["", "ranked", "sorted", "sorted_thread"])
def test_a_key_storage_evicts_for_a_new_key_of_the_batch_reads_its_own_row(
    impl, monkeypatch
):
    if impl:
        monkeypatch.setenv("DYNAMICEMB_CACHE_EVICT_IMPL", impl)
    device = torch.device("cuda", torch.cuda.current_device())
    module = build()
    assert module._cache is not None, "the table has to be bigger than the cache"

    # Fill: twice as many keys as storage holds, the later with higher scores, so
    # storage ends up with the later half, every bucket full.
    total = 2 * STORAGE_ROWS
    for first in range(1, total + 1, CHUNK):
        keys = list(range(first, min(first + CHUNK, total + 1)))
        train_step(module, keys, device, scores=[1000 + k for k in keys])

    # Keys from the later half that the cache does not hold (it holds the last
    # few thousand of them): storage has them.
    resident = list(
        range(total - STORAGE_ROWS // 2, total - STORAGE_ROWS // 2 + RESIDENT)
    )
    new = list(range(5 * STORAGE_ROWS, 5 * STORAGE_ROWS + NEW))
    batch = resident + new
    scores = [1] * RESIDENT + [10**7] * NEW
    train_step(module, batch, device, scores=scores)

    # Whatever of them storage kept reads right the next time too.
    train_step(module, batch, device, scores=scores)
