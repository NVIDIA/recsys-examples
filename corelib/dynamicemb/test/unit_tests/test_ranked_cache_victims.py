# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A big insert into a full cache evicts, in every bucket, the oldest keys first.

An insert whose batch is large against the cache ranks the victims of each bucket
once (src/table_operation/ranked_victims.cuh) instead of letting every key scan
the bucket for its own. There are three implementations of it, and every test
here runs on each of them (DYNAMICEMB_CACHE_EVICT_IMPL): ``ranked`` ranks the
buckets of the cache itself, ``sorted`` sorts the batch by bucket, ranks the
victims for as many keys as a bucket has, and gives a warp to each chunk of keys,
and ``sorted_thread`` the same with a thread for each key. Left to the table, the
choice follows how full the cache is, so a test that does not name one runs
whichever that picks. It has to evict what the scan would: the k keys that find
a bucket full take the k oldest keys the bucket held when the insert started
(ties go either way, and the scores of keys inserted by one launch tie), and no
key may be refused. Which victims a bucket has to give are checked against the
age of every key it held; the batches here are the sizes where the ranked path
runs (4096 keys, at most one bucket per 4 of them), with a bucket that takes
more inserts than its short list holds (the rest fall back to the scan) and
buckets that take fewer.
"""

import pytest
import torch
from dynamicemb import (
    DynamicEmbInitializerArgs,
    DynamicEmbInitializerMode,
    DynamicEmbPoolingMode,
    DynamicEmbTableOptions,
    EmbOptimType,
)
from dynamicemb.batched_dynamicemb_tables import BatchedDynamicEmbeddingTablesV2

DIM = 8
BUCKET = 1024  # slots of a cache bucket
# Keys per insert of the fill: one launch, one age. A bucket's victims are ranked
# in one of three ways, by how its scores (the ages) lie: from a window of the
# lowest scores when it holds 32 to 128 slots, from the run of bits in which the
# scores differ when it is short, or by sorting them all. Big chunks give a
# bucket few, crowded ages; small chunks spread them out; the two sizes together
# reach more than one way.
FILL_CHUNKS = [256, 16]
BATCH = 4096  # keys of the insert under test: where the ranked path starts


@pytest.fixture(params=["ranked", "sorted", "sorted_thread"], autouse=True)
def evict_impl(request, monkeypatch):
    """Every test runs on each implementation of the ranked eviction."""
    monkeypatch.setenv("DYNAMICEMB_CACHE_EVICT_IMPL", request.param)
    return request.param


def make_cache(buckets):
    options = [
        DynamicEmbTableOptions(
            dim=DIM,
            max_capacity=1 << 19,
            init_capacity=1 << 19,
            bucket_capacity=128,
            device_id=torch.cuda.current_device(),
            index_type=torch.int64,
            embedding_dtype=torch.float32,
            # SGD keeps no optimizer state: a row is DIM floats.
            local_hbm_for_values=buckets * BUCKET * DIM * 4,
            caching=True,
            initializer_args=DynamicEmbInitializerArgs(
                mode=DynamicEmbInitializerMode.DEBUG
            ),
        )
    ]
    model = BatchedDynamicEmbeddingTablesV2(
        table_options=options,
        table_names=["t0"],
        feature_table_map=[0],
        output_dtype=torch.float32,
        pooling_mode=DynamicEmbPoolingMode.NONE,
        optimizer=EmbOptimType.SGD,
        learning_rate=0.25,
    )
    cache = model._cache
    assert cache._state.key_index_map.capacity_ == buckets * BUCKET
    return cache


def residents(cache, keys):
    """Which of ``keys`` the cache holds, and the main-bucket of each."""
    tids = torch.zeros_like(keys)
    _, founds, slots = cache.lookup(keys, tids)
    return founds, torch.div(slots, BUCKET, rounding_mode="floor")


@pytest.mark.parametrize("fill_chunk", FILL_CHUNKS)
@pytest.mark.parametrize("buckets", [8, 128])
def test_big_insert_evicts_the_oldest_keys_of_every_bucket(buckets, fill_chunk):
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


@pytest.mark.parametrize("buckets", [8, 128])
def test_batch_of_resident_and_new_keys_into_full_cache(buckets):
    """Keys already in a full cache keep one slot and are not duplicated; new keys evict.

    The keys of the batch that are in the cache are assigned (their score is
    refreshed), the others take a victim's slot. A resident key can also be picked
    as a victim by a new key before its own insert reaches it, and then it is
    inserted again, in another slot: so the slots of the resident keys are not
    checked, but every key of the batch ends up in the cache once, every key that
    left the cache was reported evicted, and the cache stays full.
    """
    cache = make_cache(buckets)
    device = torch.device("cuda")
    old = torch.arange(1, 1 + 2 * buckets * BUCKET, dtype=torch.int64, device=device)
    for chunk in old.split(FILL_CHUNKS[0]):
        cache.insert_and_evict(chunk, torch.zeros_like(chunk))
    held_before, _ = residents(cache, old)
    assert int(held_before.sum()) == buckets * BUCKET

    generator = torch.Generator(device=device).manual_seed(0)
    resident = old[held_before]
    resident = resident[
        torch.randperm(resident.numel(), device=device, generator=generator)[
            : BATCH // 2
        ]
    ]
    new = torch.arange(10**7, 10**7 + BATCH // 2, dtype=torch.int64, device=device)
    batch = torch.cat([resident, new])
    batch = batch[torch.randperm(batch.numel(), device=device, generator=generator)]

    _, num_evicted, evicted_keys, _, _, _ = cache.insert_and_evict(
        batch, torch.zeros_like(batch)
    )
    num_evicted = int(num_evicted)
    evicted_keys = evicted_keys[:num_evicted]
    torch.cuda.synchronize()

    # Every key of the batch is in the cache, once.
    held_batch, _ = residents(cache, batch)
    assert bool(held_batch.all())
    _, _, slots = cache.lookup(batch, torch.zeros_like(batch))
    assert slots.unique().numel() == batch.numel()

    # The keys that left the cache were reported evicted; the cache is still full.
    known = torch.cat([old, new])
    held_after, _ = residents(cache, known)
    assert int(held_after.sum()) == buckets * BUCKET
    left = known[
        ~held_after & torch.cat([held_before, torch.zeros_like(new, dtype=torch.bool)])
    ]
    assert bool(torch.isin(left, evicted_keys).all())
    assert left.numel() <= num_evicted


@pytest.mark.parametrize("buckets", [8, 128])
def test_batch_of_resident_and_new_keys_into_half_full_cache(buckets):
    """A cache with room takes the whole batch without evicting anything.

    The buckets hold about 512 keys of 1024 and the batch brings about 256 more to
    each, so no bucket fills up: every key of the batch is in the cache once, no key
    that was in it is gone, and nothing is reported evicted.
    """
    cache = make_cache(buckets)
    device = torch.device("cuda")
    old = torch.arange(1, 1 + buckets * BUCKET // 2, dtype=torch.int64, device=device)
    for chunk in old.split(FILL_CHUNKS[0]):
        cache.insert_and_evict(chunk, torch.zeros_like(chunk))
    held_before, _ = residents(cache, old)
    assert bool(held_before.all())  # no bucket is full yet

    generator = torch.Generator(device=device).manual_seed(1)
    resident = old[
        torch.randperm(old.numel(), device=device, generator=generator)[
            : old.numel() // 4
        ]
    ]
    new = torch.arange(
        10**7, 10**7 + buckets * BUCKET // 4, dtype=torch.int64, device=device
    )
    batch = torch.cat([resident, new])
    batch = batch[torch.randperm(batch.numel(), device=device, generator=generator)]

    _, num_evicted, _, _, _, _ = cache.insert_and_evict(batch, torch.zeros_like(batch))
    torch.cuda.synchronize()
    assert int(num_evicted) == 0

    known = torch.cat([old, new])
    held_after, _ = residents(cache, known)
    assert bool(held_after.all())
    _, _, slots = cache.lookup(known, torch.zeros_like(known))
    assert slots.unique().numel() == known.numel()
