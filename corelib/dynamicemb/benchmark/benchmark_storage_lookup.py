# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Time backing-storage lookup for the TestCaching 0.8 workload.

Run from corelib/dynamicemb with a built DynamicEmb extension:
    PYTHONPATH=. python benchmark/benchmark_storage_lookup.py --output result.json
"""

import argparse
import json
import os
from pathlib import Path
from statistics import mean, median

import torch
from benchmark_batched_dynamicemb_tables import (
    _caching_configs,
    _per_table_unique_keys,
    _resize_cache_to_footprint,
    create_dynamic_embedding_tables,
    generate_sparse_features_gpu,
    run_reporting_loop,
)
from dynamicemb.scored_hashtable import LinearBucketTable, ScoreArg, ScoreSpec
from dynamicemb_extensions import ScorePolicy, get_table_range, segmented_unique_cuda
from torch.utils.cpp_extension import load


LANES = (1, 2, 4, 8, 16, 32)
LOAD_FACTORS = (0.25, 0.50, 0.75, 0.85, 0.90, 0.95, 0.98, 0.99)
HIT_RATES = (0.0, 0.5, 1.0)
FILLER_BEGIN = 1 << 42
MISS_OFFSET = 1 << 61


def prepare_queries(features, cfg, limit, device):
    feature_offsets = torch.arange(cfg.num_tables + 1, device=device, dtype=torch.long)
    generator = torch.Generator(device=device).manual_seed(cfg.seed + 1)
    queries = []
    selected = (step * len(features) // limit for step in range(limit))
    for step in selected:
        kjt = features[step]
        ranges = get_table_range(kjt.offsets(), feature_offsets)
        _, keys, _, offsets, _ = segmented_unique_cuda(
            kjt.values(), ranges, cfg.num_tables, None
        )
        count = int(offsets[-1].item())
        table_ids = torch.repeat_interleave(
            feature_offsets[:-1], offsets.diff(), output_size=count
        )
        draws = torch.rand(count, device=device, generator=generator)
        queries.append((keys[:count].clone(), table_ids, draws))
    return queries


def build_table(cfg, resident, device):
    score = ScoreSpec("timestamp", ScorePolicy.GLOBAL_TIMER)
    table = LinearBucketTable(
        capacity=cfg.num_embeddings_per_feature,
        score_specs=[score],
        bucket_capacity=128,
        device=device,
        use_rows=True,
    )
    score_arg = ScoreArg(score.name)
    for tid, all_keys in enumerate(resident):
        for keys in all_keys.split(1 << 20):
            tids = torch.full_like(keys, tid)
            _, slots = table.insert(keys, tids, score_arg, return_slots=True)
            if (slots < 0).any().item():
                raise RuntimeError(f"could not place workload keys for table {tid}")
            # Preserve the hit set during setup even when filler would evict a
            # populated bucket. The timed lookup never accesses these pins.
            table.increment_counter(slots, tids)
    return table, score_arg


def fill_to(table, score, target, next_key):
    occupied = int(table.bucket_sizes.sum().item())
    goal = int(target * table.capacity_)
    stalled = 0
    while occupied < goal:
        count = min(1 << 20, max(1 << 16, (goal - occupied) * 2))
        keys = torch.arange(next_key, next_key + count, device=table.device)
        next_key += count
        table.insert(keys, keys.remainder(table.num_tables_), score)
        new_occupied = int(table.bucket_sizes.sum().item())
        stalled = stalled + 1 if new_occupied <= occupied else 0
        if stalled == 8:
            raise RuntimeError(
                f"table stopped filling at {occupied / table.capacity_:.4f}"
            )
        occupied = new_occupied
    return next_key


def measure(module, table, queries, hit_rate, repeats):
    args = (table.table_storage_, table.table_bucket_offsets_, table.rows_)
    inputs = []
    hit_count = 0
    key_count = 0
    score = ScoreArg(table.score_specs_[0].name)
    for input_keys, tids, draws in queries:
        keys = input_keys
        if hit_rate is not None:
            expected_hits = draws < hit_rate
            keys = torch.where(expected_hits, keys, keys + MISS_OFFSET)
        _, found_ref, rows_ref = table.lookup(keys, tids, score)
        if hit_rate is not None and not torch.equal(found_ref, expected_hits):
            raise RuntimeError("storage lookup does not match the fixture's hit set")
        hit_count += int(found_ref.sum().item())
        key_count += keys.numel()
        found = torch.empty_like(found_ref)
        rows = torch.empty_like(keys)
        for lanes in LANES:
            module.lookup(lanes, *args, keys, tids, found, rows)
            if not torch.equal(found, found_ref) or not torch.equal(rows, rows_ref):
                raise RuntimeError(f"{lanes}-lane lookup differs from table.lookup")
        inputs.append((keys, tids, found, rows))

    begin = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    timings = {lanes: [] for lanes in LANES}
    for repeat in range(repeats):
        order = LANES if repeat % 2 == 0 else LANES[::-1]
        for lanes in order:
            for batch in inputs[:5]:
                module.lookup(lanes, *args, *batch)
            begin.record()
            for batch in inputs:
                module.lookup(lanes, *args, *batch)
            end.record()
            end.synchronize()
            timings[lanes].append(begin.elapsed_time(end) * 1000 / len(inputs))
    return {
        "target_hit_rate": hit_rate,
        "actual_hit_rate": hit_count / key_count,
        "load_factor": table.bucket_sizes.sum().item() / table.capacity_,
        "full_bucket_fraction": (
            (table.bucket_sizes == table.bucket_capacity_).float().mean().item()
        ),
        "samples_us": timings,
        "median_us": {lanes: median(times) for lanes, times in timings.items()},
    }


def measure_warmed_storage(module, cfg, device, features, queries, repeats):
    with torch.enable_grad():
        model = create_dynamic_embedding_tables(cfg, device)
        model.set_record_cache_metrics(True)
        run_reporting_loop(model, None, features, cfg)
    model.set_record_cache_metrics(False)
    # Replay the unmodified queries on the bucket layout produced by training.
    # Each width sees the same keys and rows; no inserts occur during timing.
    table = model._storage._state.key_index_map
    return measure(module, table, queries, None, repeats)


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--query-batches", type=int, default=100)
    parser.add_argument("--repeats", type=int, default=4)
    parser.add_argument("--load-factors", type=float, nargs="+", default=LOAD_FACTORS)
    args = parser.parse_args()
    cfg = next(
        c
        for c in _caching_configs()
        if c.optimizer_type == "sgd" and c.cache_footprint_ratio == 0.8
    )
    if not 1 <= args.query_batches <= cfg.num_iterations or args.repeats < 1:
        parser.error(
            "query-batches must be within the workload and repeats must be positive"
        )
    if not all(0 < factor <= 1 for factor in args.load_factors):
        parser.error("load factors must be in (0, 1]")
    if "DEMB_DETERMINISM_MODE" in os.environ:
        parser.error(
            "unset DEMB_DETERMINISM_MODE to use the benchmark's standard inserts"
        )

    device = torch.device("cuda", torch.cuda.current_device())
    source = Path(__file__).resolve()
    module = load(
        name="demb_benchmark_storage_probe",
        sources=[str(source.with_name("storage_lookup_probe.cu"))],
        extra_include_paths=[str(source.parents[1] / "src")],
        extra_cuda_cflags=[
            "-O3",
            "-lineinfo",
            "--expt-extended-lambda",
            "--use_fast_math",
        ],
        verbose=True,
    )
    torch.cuda.manual_seed(cfg.seed)
    features = generate_sparse_features_gpu(cfg, device)
    queries = prepare_queries(features, cfg, args.query_batches, device)
    resident = _per_table_unique_keys(features, cfg.num_tables, cfg.batch_size, device)
    counts = [keys.numel() for keys in resident]
    _resize_cache_to_footprint(cfg, counts)
    warmed = measure_warmed_storage(
        module, cfg, device, features, queries, args.repeats
    )
    print("Warmed benchmark storage", json.dumps(warmed), flush=True)
    del features
    table, score = build_table(cfg, resident, device)
    del resident
    result = {
        "gpu": torch.cuda.get_device_name(device),
        "workload": cfg.label(),
        "seed": cfg.seed,
        "bucket_size": table.bucket_capacity_,
        "table_capacities": table.per_table_capacity_,
        "resident_per_table": counts,
        "query_batches": len(queries),
        "mean_unique_per_batch": mean(keys.numel() for keys, _, _ in queries),
        "cases": [],
        "warmed_benchmark_storage": warmed,
    }
    print({k: v for k, v in result.items() if k != "cases"}, flush=True)

    next_key = FILLER_BEGIN
    for target in (None, *sorted(set(args.load_factors))):
        if target is not None:
            next_key = fill_to(table, score, target, next_key)
        for hit_rate in HIT_RATES:
            case = measure(module, table, queries, hit_rate, args.repeats)
            case["target_load_factor"] = target
            result["cases"].append(case)
            print(json.dumps(case), flush=True)
        args.output.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
