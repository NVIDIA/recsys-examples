# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exercise per-bucket and sorted eviction, including the ranked scan fallback."""

import pytest
import torch
from cache_helpers import BUCKET, make_cache

# Keys per insert of the fill: one launch, one age. A bucket's victims are ranked
# in one of three ways, by how its scores (the ages) lie: from a window of the
# lowest scores when it holds 32 to 128 slots, from the run of bits in which the
# scores differ when it is short, or by sorting them all. Big chunks give a
# bucket few, crowded ages; small chunks spread them out; the two sizes together
# reach more than one way.
FILL_CHUNKS = [256, 16]
BATCH = 4096  # keys of the insert under test: where the ranked path starts


EVICTION_IMPLS = ["ranked", "sorted", "sorted_thread"]


def residents(cache, keys):
    """Which of ``keys`` the cache holds, and the main-bucket of each."""
    tids = torch.zeros_like(keys)
    _, founds, slots = cache.lookup(keys, tids)
    return founds, torch.div(slots, BUCKET, rounding_mode="floor")


@pytest.mark.parametrize("impl", EVICTION_IMPLS)
@pytest.mark.parametrize("fill_chunk", FILL_CHUNKS)
@pytest.mark.parametrize("buckets", [8, 128])
def test_big_insert_evicts_the_oldest_keys_of_every_bucket(
    buckets, fill_chunk, impl, monkeypatch
):
    monkeypatch.setenv("DYNAMICEMB_CACHE_EVICT_IMPL", impl)
    cache = make_cache(buckets)
    device = torch.device("cuda")

    # Fill the cache until every bucket has evicted, one chunk (one age) at a time:
    # what stays is each bucket's newest keys, and a bucket's keys have known ages.
    old = torch.arange(1, 1 + 2 * buckets * BUCKET, dtype=torch.int64, device=device)
    age = torch.div(
        torch.arange(old.numel(), device=device), fill_chunk, rounding_mode="floor"
    )
    for chunk in old.split(fill_chunk):
        cache.insert_and_evict(chunk, torch.zeros_like(chunk))
    held_before, bucket_before = residents(cache, old)
    assert int(held_before.sum()) == buckets * BUCKET  # every slot of the main buckets

    new = torch.arange(10**7, 10**7 + BATCH, dtype=torch.int64, device=device)
    _, num_evicted, evicted_keys, evicted_slots, _, _ = cache.insert_and_evict(
        new, torch.zeros_like(new)
    )
    num_evicted = int(num_evicted)
    torch.cuda.synchronize()

    # Nothing refused: every new key has a slot, and none was evicted unplaced.
    assert bool((evicted_slots[:num_evicted] >= 0).all())
    held_new, _ = residents(cache, new)
    assert bool(held_new.all())

    held_after, bucket_after = residents(cache, old)
    gone = held_before & ~held_after
    assert int(gone.sum()) == num_evicted  # what left is what was evicted
    kept = held_after
    # A bucket keeps no key older than one it gave up.
    for bucket in range(buckets):
        in_bucket = bucket_before == bucket
        evicted_ages = age[in_bucket & gone]
        kept_ages = age[in_bucket & kept]
        if evicted_ages.numel() and kept_ages.numel():
            assert int(evicted_ages.max()) <= int(kept_ages.min()), bucket


@pytest.mark.parametrize("fill", ["full", "half"])
@pytest.mark.parametrize("buckets", [8, 128])
@pytest.mark.parametrize(
    "impl,batch_size",
    [(impl, BATCH) for impl in EVICTION_IMPLS]
    + [pytest.param("ranked", BATCH - 1, id="ranked-scan-fallback")],
)
def test_mixed_batch_of_resident_and_new_keys(
    fill, buckets, impl, batch_size, monkeypatch
):
    monkeypatch.setenv("DYNAMICEMB_CACHE_EVICT_IMPL", impl)
    cache = make_cache(buckets)
    device = torch.device("cuda")
    capacity = buckets * BUCKET
    num_old = 2 * capacity if fill == "full" else capacity // 2
    old = torch.arange(1, 1 + num_old, device=device)
    for chunk in old.split(FILL_CHUNKS[0]):
        cache.insert_and_evict(chunk, torch.zeros_like(chunk))
    held_before, _ = residents(cache, old)
    assert int(held_before.sum()) == min(num_old, capacity)

    # Even the smallest half-full cache has enough hits for a 4096-key batch.
    generator = torch.Generator(device=device).manual_seed(0)
    resident = old[held_before]
    order = torch.randperm(resident.numel(), device=device, generator=generator)
    resident = resident[order[: batch_size // 2]]
    num_new = batch_size - batch_size // 2
    new = torch.arange(10**7, 10**7 + num_new, device=device)
    batch = torch.cat([resident, new])
    assert batch.numel() == batch_size
    batch = batch[torch.randperm(batch_size, device=device, generator=generator)]

    _, num_evicted, evicted_keys, evicted_slots, _, _ = cache.insert_and_evict(
        batch, torch.zeros_like(batch)
    )
    num_evicted = int(num_evicted)
    assert (evicted_slots[:num_evicted] >= 0).all()

    # A resident can be evicted and reinserted during this batch.
    _, found, slots = cache.lookup(batch, torch.zeros_like(batch))
    assert found.all()
    assert slots.unique().numel() == batch_size

    known = torch.cat([old, new])
    _, held_after, slots = cache.lookup(known, torch.zeros_like(known))
    if fill == "half":
        assert num_evicted == 0
        assert held_after.all()
        assert slots.unique().numel() == known.numel()
    else:
        assert int(held_after.sum()) == capacity
        left = old[held_before & ~held_after[:num_old]]
        assert left.numel() == num_new
        assert torch.isin(left, evicted_keys[:num_evicted]).all()
