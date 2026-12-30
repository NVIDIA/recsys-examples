# Dynamic Embedding Benchmark

## Overview

This folder contains benchmarks about dynamicemb.

## 1.Benchmark EmbeddingCollection

In this benchmark, we provide a simple performance test for dynamic embedding using 8 GPUs. The test utilizes the embedding table from DLRM and performs embedding table fusion to create a large embedding table, followed by lookups for 26 features.

### How to run

```bash
bash ./benchmark/benchmark_embedding_collection.sh <use_index_dedup> <use_dynamic_embedding> <batch_size>
```

#### Parameters

- `<use_index_dedup>`: A boolean flag to enable or disable index deduplication before data distribution.
  - **True**: Enables index deduplication, reducing communication overhead.
  - **False**: Disables index deduplication.
  - **Default**: True.

- `<use_dynamic_embedding>`: A boolean flag to enable or disable the use of dynamic embedding tables.
  - **True**: Enables dynamic embedding tables.
  - **False**: Uses static embedding tables from TorchREC.
  - **Default**: True.

- `<batch_size>`: The global batch size for processing during the benchmark.
  - **Default**: 65536.

### Test Results

In this benchmark, we primarily focus on the performance of embedding collection and deduplication. The tests were conducted on a single node with 8 H100 GPUs connected via NVSwitch. Below are the performance results:

| Configuration               | TorchREC Raw Table (ms) | Dynamic Embedding Table (ms) |
|-----------------------------|-------------------------|-------------------------------|
| Open Dedup, Batch Size 65536 | 14.88                   | 21.56                         |
| Close Dedup, Batch Size 65536 | 23.99                   | 28.47                         |

These results indicate the time taken to perform the embedding collection and deduplication operations under the specified configuration.

During the embedding lookup process, dynamic embedding incurs some performance overhead compared to TorchREC's raw table. However, these overheads diminish when considered within the context of the entire end-to-end model.

## 2.Benchmark BatchedDynamicEmbeddingTables

This benchmark measures forward / backward / evaluation overhead of
`BatchedDynamicEmbeddingTablesV2` against the TorchRec/FBGEMM
`SplitTableBatchedEmbeddingBagsCodegen` baseline on a single GPU.

It is structured as a pytest suite (`benchmark_batched_dynamicemb_tables.py`)
wrapped by a thin shell launcher (`benchmark_batched_dynamicemb_tables.sh`).
All extra flags after the shell script are forwarded to pytest, so you can
use pytest's `-k`, `-x`, `--co`, etc. to select / inspect tests.

### Test suites

Four suites parametrize over `(batch_size, num_tables, optimizer, pooling_mode)`
plus `cache_footprint_ratio` for `TestCaching`.  Defaults: `num_tables=10`
with per-table cap = `_GPU_TOTAL_CAP // nt` (`TestGpu`) or
`_CACHE_TOTAL_CAP // nt` (everything else), so total HBM stays fixed
as `nt` changes.

| Suite           | gpu_ratio | caching | Notes                              |
| --------------- | --------- | ------- | ---------------------------------- |
| `TestGpu`       | 1.0       | False   | Full table in HBM                  |
| `TestCaching`   | Recomputed | True    | LRU cache sized from the [measured footprint](#cache-footprint-sizing-testcaching) |
| `TestNoCaching` | 0.1       | False   | 10% HBM in HybridStorage           |
| `TestNoHbm`     | 0.0       | False   | Pure UVM                           |

Default per-config knobs: `num_iterations=100`, `embedding_dim=128`,
`feature_distribution="pow-law"` with `alpha=1.05`, `emb_precision=fp32`,
Adam (or SGD) with `learning_rate=0.1`, `eps=1e-8`.

### Run everything

```bash
bash ./benchmark/benchmark_batched_dynamicemb_tables.sh
```

The launcher writes `benchmark_results.json` in the current directory.
Set `BENCHMARK_RESULTS_FILE=benchmark/benchmark_results.json` to update the
checked-in results when launching from `corelib/dynamicemb`.

### Run a subset

The shell script forwards `"$@"` to pytest, so any pytest selector works:

```bash
# Only the full-HBM suite
bash ./benchmark/benchmark_batched_dynamicemb_tables.sh -k TestGpu

# Only Adam configs (any suite)
bash ./benchmark/benchmark_batched_dynamicemb_tables.sh -k adam

# Combine
bash ./benchmark/benchmark_batched_dynamicemb_tables.sh -k "TestCaching and adam"

# List configs without running anything
bash ./benchmark/benchmark_batched_dynamicemb_tables.sh --co
```

Pytest case IDs look like
`T10_totalB1048570_D128_adam_caching_pool=none_cap=26843545_cfr=1.0`.
Use `-k "TestCaching and adam and 0.8"` to select a workload.
The row mapping override leaves these IDs unchanged.

See the [H100 TestCaching comparison](../docs/inclusive_cache_performance.md#testcaching-comparison)
for embedding-only timings. The [continuous training experiments](../docs/inclusive_cache_performance.md#continuous-training-with-dense-compute)
also include dense layers and pipeline drain.

### Value row mapping

The benchmark requests `INDIRECT` by default. Each DynamicEmbStorage slot
stores a separate value row ID. The library default remains `AUTO`.
Override the benchmark with `--value-row-mapping SLOT` for direct slot
addressing or `--value-row-mapping AUTO` to use the library policy.
Values are case-insensitive. These fixed-capacity caching cases resolve
`AUTO` to `SLOT`.

```bash
for mapping in INDIRECT SLOT AUTO; do
    BENCHMARK_RESULTS_FILE="caching-${mapping}.json" \
        bash ./benchmark/benchmark_batched_dynamicemb_tables.sh \
        -k "TestCaching and 0.8" --value-row-mapping "$mapping" --no-torchrec
done
```

The launcher starts a new results file on each invocation. Result labels
and NVTX configuration ranges include the requested mapping. Timing JSON
records both `value_row_mapping` and `resolved_value_row_mapping`.
For `TestNoCaching`, HybridStorage manages the two tiers independently
and the resolved field is `null`. See the
[table options](../DynamicEmb_APIs.md#dynamicembtableoptions) for growth and
checkpoint compatibility.

### Correctness mode

Correctness mode compares the per-iter forward output of DynamicEmb
against the TorchRec/FBGEMM TBE baseline.  It:

1. Restricts the sparse-feature sampler to `[0, cap/2)` for each table.
2. Mirrors TorchRec's `[0, cap/2)` weight slice into DynamicEmb so every
   lookup hits a key with identical initial values on both backends.
3. Runs the timing loop (`benchmark_train_eval`) with `check_forward=True`
   so every train / eval iter asserts `torch.allclose` with a
   precision-aware tolerance (`atol=1e-4, rtol=1e-3` for fp32).

Two ways to enable it:

```bash
# CLI override: force-enable on every parametrized config
bash ./benchmark/benchmark_batched_dynamicemb_tables.sh --correctness

# Per-config: set `correctness=True` on the BenchmarkConfig in
# _gpu_configs / _caching_configs / etc.
```

Correctness is automatically disabled (with a `UserWarning`) when any
`--profile` mode is set, because profiling captures workloads rather than
validating them.

### Nsight Systems (nsys) profiling

`--profile nsys` switches the run to a dedicated nsys-friendly path:
`run_reporting_loop` runs as untimed warmup, then `benchmark_with_nsys`
wraps the actual sampled iterations in a `cudaProfilerStart` /
`cudaProfilerStop` window.  The benchmark itself only annotates NVTX
ranges; the actual capture happens externally via `nsys profile`.

`benchmark_with_nsys` emits **one Start/Stop window per config**.  We
recommend one invocation per config with `--capture-range-end=stop`
for per-op analysis. To capture multiple configurations in one process,
use `--capture-range-end=repeat-shutdown:N` with an explicit count (10
for the full suite). Check the number of captured windows before averaging.

**Single config**

```bash
nsys profile --output=trace_dyn --sample=none --cpuctxsw=none \
    --trace=cuda,nvtx --capture-range=cudaProfilerApi --capture-range-end=stop \
    bash ./benchmark/benchmark_batched_dynamicemb_tables.sh \
        --profile nsys --no-torchrec -k "TestCaching and sgd and 0.8"
```

**Multi config** -- whole suite into one trace:

```bash
nsys profile \
    --output=trace_all \
    --force-overwrite=true \
    --sample=none \
    --cpuctxsw=none \
    --trace=cuda,nvtx,osrt,mpi,ucx \
    --cuda-graph-trace=node \
    --cuda-flush-interval=100 \
    --capture-range=cudaProfilerApi \
    --capture-range-end=repeat-shutdown:10 \
    --target-processes=all \
    bash ./benchmark/benchmark_batched_dynamicemb_tables.sh --profile nsys
```

Flag breakdown (shared by both invocations):

| Flag | Meaning |
| --- | --- |
| `--sample=none` | disable periodic CPU stack sampling -- cuts overhead and trace size when only GPU/NVTX is needed |
| `--cpuctxsw=none` | drop OS context-switch records -- noisy on multi-core, rarely needed for kernel-level perf |
| `--trace=cuda,nvtx,osrt,mpi,ucx` | trace CUDA API + GPU work, NVTX markers, OS-runtime syscalls, MPI calls, UCX calls (the latter two are no-ops on single-node single-GPU and can be dropped) |
| `--cuda-graph-trace=node` | expand CUDA Graph launches into per-node events so kernels inside a captured graph stay individually visible |
| `--cuda-flush-interval=100` | flush the CUDA event buffer every 100 ms so long runs don't overflow the ring buffer and drop events |
| `--capture-range=cudaProfilerApi` | start recording only when the process calls `cudaProfilerStart` (skips table/data setup and the reporting-loop warmup) |
| `--capture-range-end=repeat-shutdown:N` | record up to `N` Start/Stop windows into the same trace (skip gaps in between), end the session at process shutdown.  Set `N` ≥ number of `cudaProfilerStart` calls -- e.g. `:10` for the full suite.  Bare `repeat-shutdown` is rejected on older nsys; bare `repeat` is accepted but silently drops cycles when many fire back-to-back |
| `--target-processes=all` | follow children/forks too -- needed because `torchrun` spawns a worker process to host pytest |
| `--force-overwrite=true` | overwrite an existing output file instead of erroring out |
| `--output=<name>` | output file (`.nsys-rep` is the current extension; `.qdrep` from older releases still works) |

NVTX layout inside each window:
```
<cfg.label()>                          # e.g. T10_totalB1048570_D128_adam_gpu_...
└─ nsys_iter_0                         # per-iter
   ├─ dyn → forward / backward
   └─ trc → forward / backward
└─ nsys_iter_1
└─ ...
```

Browse the trace with `nsys-ui` (locally) or summarize on the cluster:

```bash
# pick a kernel-time top-N across all configs
nsys stats --report cuda_gpu_kern_sum trace_all.nsys-rep | head -30

# group kernel time by NVTX range (= cfg.label()) to compare configs
nsys stats --report cuda_gpu_kern_gb_sum trace_all.nsys-rep | head -30
```

#### Per-op breakdown and kernel overlap

Two tools read the same Nsight Systems trace. `nsys_breakdown.py` exports
per-operation kernel sums to CSV. `plot_nsys_breakdown.py` uses the original
GPU timestamps and stream IDs to show overlap in a sunburst and a timeline.
The aggregated CSV does not preserve those intervals.

**Op attribution.** The extractor matches the CPU launch timestamp to the
innermost `op:*` range on the launching thread. Autograd workers inherit
the current benchmark iteration and phase from the same process while
executing `DynamicEmbeddingFunction.backward`. Kernels can execute after
the CPU leaves that range. Unwrapped launches keep their kernel names.
For local inclusive training, look under `dynamicemb_prefetch` for two stages.

| NVTX range | Chart stage | Work submitted |
| --- | --- | --- |
| `inclusive_key_placement` | placement | Admission and scores, storage and cache placement, count readback and compaction |
| `inclusive_value_exchange` | exchange | Victim gathering and writeback, refill, initialization and early output gathering when requested |

The exchange range is absent when no refill is needed. Deduplication
precedes placement. The charts group it under **Input & unique**.

**Step 1.** Capture one trace per config from `corelib/dynamicemb`.
Use a fresh directory for each experiment.

```bash
mkdir -p local/nsys_run
for opt in sgd adam; do
    for ratio in 0.8 1.0; do
        nsys profile --output="local/nsys_run/$opt-$ratio" \
            --sample=none --cpuctxsw=none --trace=cuda,nvtx \
            --capture-range=cudaProfilerApi --capture-range-end=stop \
            torchrun --standalone --nproc-per-node=1 -m pytest -qs \
            benchmark/benchmark_batched_dynamicemb_tables.py \
            --profile nsys --no-torchrec -k "TestCaching and $opt and $ratio"
    done
done
```

**Step 2.** Extract one CSV per configuration. Inputs can also be exported
`.sqlite` files. Pass each trace once. Repeated runs of the same label
are averaged together.

```bash
python benchmark/nsys_breakdown.py local/nsys_run/*.nsys-rep \
    --inclusive-stages --out-dir local/nsys_run/
```

Each row counts kernel launches and sums GPU kernel durations for a
`(phase, parent_stages, op)` group. Both `calls_per_iter` and
`avg_ms_per_iter` use all observed DynamicEmb iterations for that config.
An iteration that skips an operation contributes zero.

`--inclusive-stages` also prints milliseconds per iteration for the two
inclusive ranges. `kernel_sum` adds individual kernel durations.
`kernel_active` and `copy_active` each merge overlapping GPU intervals
of that type. `gpu_active` merges both types together, counting overlap
once and excluding idle gaps. For example, the time with a kernel and
a copy running simultaneously is `kernel_active + copy_active - gpu_active`.
These metrics cover kernels and CUDA memcpy operations matched to runtime
launches. They exclude host scatter, CPU waits and memory sets.

**Step 3.** Render a chart directly from each report or exported
`.sqlite` file. This step requires Matplotlib and can run independently of
step 2. The script writes one PNG per trace and configuration next to the
input by default. Use `--out-dir` to choose another directory.

```bash
python benchmark/plot_nsys_breakdown.py local/nsys_run/*.nsys-rep
```

The inner ring groups forward, backward and gaps. The outer ring splits
each iteration at every kernel start and end. Concurrent kernels share
one segment. The center shows the mean span from the first DynamicEmb
kernel start to the last kernel finish. Percentages use the combined span
of all measured steps. The timeline shows the middle iteration by default.
Use `--iteration 50` to select a specific `nsys_iter_50` range.

Only GPU kernel intervals contribute to the colored operation segments.
Gaps can include copy-engine transfers or CPU work. Two concurrent kernel
intervals may include time spent waiting inside either kernel. Use the
timed benchmark for end-to-end latency.

Working artifacts (`.nsys-rep`, `.sqlite`, intermediate CSV/PNG) are
expected to land under `local/` (gitignored).  Only the curated
figures committed under `plots/` are tracked.

### Nsight Compute (ncu) profiling

`--profile ncu` profiles per-kernel hardware counters (unlike nsys, which is a
timeline).  It is a two-step workflow:

1. **`--profile ncu-gen`** prints the exact `ncu` command for a config (single-
   config and whole-suite variants) and exits without running anything.  This
   is the source of truth for the literal command.  Optionally pass
   `--ncu-kernel-regex` to name the kernel(s) to profile (emitted verbatim as
   `--kernel-name 'regex:<value>'`); omit it to profile **every** kernel within
   the `--nvtx-include` scope (e.g. all kernels of an op range).
2. **`--profile ncu`** is the inner workload the printed command wraps: it warms
   up via the reporting loop, runs every iteration inside a single
   `cudaProfilerStart/Stop` window (outer NVTX range `cfg.label()`, inner range
   `ncu_iter`, per-iter range `iter_{i}`), and **by default only iteration 0 is
   actually captured** -- the printed command's `--nvtx-include` scopes it.  Use
   `--ncu-iterations` to widen.

So you generate the command, then run it:

```bash
# Step 1 — print the command for one TestGpu config.  -k takes any pytest
# expression matched against the test id (class + cfg.label()); the concise
# "TestGpu and adam" uniquely selects the adam config today.  --ncu-kernel-regex
# is optional (omit to profile all kernels in the nvtx scope).  ncu-gen prints a
# command whose inner -k is the exact, lossless label.
bash ./benchmark/benchmark_batched_dynamicemb_tables.sh \
    --profile ncu-gen -k "TestGpu and adam" \
    --ncu-kernel-regex 'segmented_unique|table_insert'

# Step 2 — run the printed command (shape shown here; ncu-gen emits the exact
# -k label and your --ncu-kernel-regex verbatim):
ncu -f --target-processes all \
    --profile-from-start off \
    --nvtx --nvtx-include 'ncu_iter/iter_0/' \
    --kernel-name 'regex:segmented_unique|table_insert' \
    --set full \
    --import-source=yes \
    --csv --page raw \
    -o ncu_T10_totalB1048570_D128_adam_gpu_pool=none_cap=1677721_value_row_mapping=indirect \
    bash ./benchmark/benchmark_batched_dynamicemb_tables.sh \
        --profile ncu --value-row-mapping indirect -k "TestGpu and adam"
```

To profile **all** TestGpu configs (currently `adam` + `sgd`) into one report,
drop the exact label and select the class: `-k TestGpu` on both the `ncu-gen`
and the wrapped `--profile ncu` invocation; the outer `cfg.label()` NVTX range
attributes kernels per config.

| ncu flag | why |
| -------- | --- |
| `--target-processes all` | ncu launches `bash`, which `torchrun`-spawns the python worker that runs the CUDA kernels; without this ncu would only watch the kernel-less `bash`. |
| `--profile-from-start off` | gate profiling to the `cudaProfilerStart/Stop` window (skips table build + warmup).  Must stay paired with `cudaProfilerStart` -- dropping the call profiles nothing. |
| `--nvtx --nvtx-include 'ncu_iter/iter_0/'` | belt-and-suspenders NVTX-range gate, and the iteration selector: only kernels under the listed `iter_{i}` ranges are profiled (default `iter_0`; `--ncu-iterations` emits one include per selected iter). |
| `--kernel-name 'regex:...'` | restrict to the kernel(s) named via the optional `--ncu-kernel-regex`; omitted entirely when that flag is not given, so all kernels in the NVTX scope are profiled (e.g. every kernel of an op range like `op:segmented_unique`). |
| `--set full` | full metric set (heaviest; most replay passes). |
| `--import-source=yes` | embed CUDA source so the Source page works offline (relies on `-lineinfo`, which the build now sets). |

`--num-iterations N` overrides `BenchmarkConfig.num_iterations` (default 100) on
every config.  This is the number of sampled batches, so it also bounds the
warmup/reporting loop and how many iterations each profile mode covers.  Lower
it to keep `--profile ncu` tractable (ncu replays every matched kernel launch
with the full metric set), e.g. add `--num-iterations 3` to the wrapped
`--profile ncu` invocation.

`--ncu-iterations` (only with `--profile ncu`) selects *which* iterations ncu
captures, widening the default of iteration 0 only.  It accepts either a comma
list or a Python-style `begin:end:step` slice (end exclusive; parts optional):

```bash
--ncu-iterations 0,3,7      # capture iterations 0, 3, 7
--ncu-iterations ::2        # every other iteration
--ncu-iterations 2:20:3     # 2,5,8,11,... (clamped to num_iterations)
--ncu-iterations 90:        # the last iterations of a 100-iter run
```

The selection is applied in the **ncu command**, not the workload: a single
`cudaProfilerStart/Stop` pair still wraps the whole run (ncu reliably honors
only one window), and `ncu-gen` turns the selection into one
`--nvtx-include 'ncu_iter/iter_{i}/'` per selected iteration (OR-ed together).
Unselected iterations still run (to advance the table / keep the cache warm)
but their kernels are filtered out by NVTX.  This differs from
`--num-iterations`: that shrinks the *total* iteration count (and warmup);
`--ncu-iterations` keeps the full run but only profiles a subset -- the right
tool when you need a warmed, steady-state iteration rather than the first few.
Pass it to `ncu-gen` so the printed command carries the right `--nvtx-include`
filters.

#### Capturing all kernels of an op range

A single dynamicemb op launches several **differently-named** kernels
(`segmented_unique` runs `expand_table_ids`, `segmented_init`,
`segmented_unique_kernel`, two `cub::DeviceScan*`, `compact_keys_and_freq`,
`adjust_output_indices`, plus a couple of torch fill kernels).  A
`--kernel-name` regex can only match one name, so to profile the **whole op**
you scope by its NVTX range instead and drop the kernel-name filter.

The prefetch/forward path wraps each op in an `op:<name>` NVTX range (e.g.
`op:segmented_unique`, `op:cache_lookup`, `op:gather_embedding`,
`op:reduce_grads`, `op:store_to_flat`, ...).  Their nesting inside a profiled
iteration is:

```
ncu_iter / iter_0 / forward / dynamicemb_prefetch / op:segmented_unique / <kernels>
```

To capture every kernel of `op:segmented_unique` in iteration 0, point
`--nvtx-include` at that nested path and omit `--ncu-kernel-regex` (so no
`--kernel-name` filter is emitted):

```bash
ncu -f --target-processes all --profile-from-start off \
    --nvtx --nvtx-include 'ncu_iter/iter_0/forward/dynamicemb_prefetch/op:segmented_unique/' \
    --set full --import-source=yes --csv --page raw \
    -o ncu_sgd_segunique_all \
    bash ./benchmark/benchmark_batched_dynamicemb_tables.sh --profile ncu -k "TestGpu and sgd"
```

The trailing `/` includes the whole subtree, so all kernels launched inside the
range are profiled regardless of name.  (Anchoring on just `op:segmented_unique/`
would match the op in *every* iteration; the `ncu_iter/iter_0/.../` prefix pins
it to iteration 0.  If the intermediate nesting changes, replace the middle
levels with wildcards: `ncu_iter/iter_0/*/*/op:segmented_unique/`.)

Other profile modes:

| `--profile` value | What it does                                                          |
| ----------------- | --------------------------------------------------------------------- |
| (omitted)         | Normal timing path; reports avg fwd/bwd/train/eval (ms) per config.    |
| `torch`           | Runs each backend under `torch.profiler`; exports Chrome trace + bandwidth report. |
| `nsys`            | NVTX-annotated profile path described above.                          |
| `ncu-gen`         | Prints the matching `ncu` command for the config and exits.           |
| `ncu`             | Warms up via the reporting loop, runs all iterations inside one `cudaProfilerStart/Stop` window, and captures iteration 0 by default (widen with `--ncu-iterations`). |

### Cache footprint sizing (TestCaching)

`TestCaching` generates all batches before building the tables. It counts
each distinct key once per table across the entire workload. This count
is the table's **key footprint**.

The **cache budget** (`cache_footprint_ratio`) sets the target number of
cache rows as a fraction of that count. The default cases use 80% and
100%. For example, if a table has 10 million rows and the batches touch
one million distinct keys, the 80% case targets 800,000 cache rows.
The hit rate depends on access order and eviction.

DynamicEmb converts each table's target to bytes for embeddings and
optimizer state. FBGEMM pools the row targets across tables and divides
by total table capacity to set `cache_load_factor`.

This means TestCaching emits one config per ratio in the suite, with
labels like `..._caching_..._cfr=0.8` / `..._cfr=1.0`.  The other three
suites (`TestGpu`, `TestNoCaching`, `TestNoHbm`) leave
`cache_footprint_ratio=None` and keep their construction-time
`hbm_for_embeddings` / `gpu_ratio`.

Cache state from the warmup (`run_reporting_loop`) is **kept** for the
subsequent timed `benchmark_train_eval` — only the hit-rate recorder is
disabled.  The timed numbers therefore measure steady-state cache
behavior, not a cold start.

### Plotting results

`benchmark_results.json` produced above is visualized with
`plot_benchmark_results.py`.  The script writes a single figure
(`benchmark_bdet_plot.png`) into the output directory (default
`./plots/`).  The caching column auto-fans-out into one panel per
`cache_footprint_ratio` present in the JSON, so cfr=0.8 and cfr=1.0 sit
side-by-side in the same image (the figure width scales with column
count).

```bash
# From corelib/dynamicemb/benchmark, using the checked-in results
python plot_benchmark_results.py

# Different output directory / results file
python plot_benchmark_results.py \
    --results /path/to/results.json \
    --out-dir /tmp/bdet_plots

# Select one mapping from a combined file, also works with --no-torchrec data
python plot_benchmark_results.py --results /path/to/combined.json --value-row-mapping SLOT

# Log y-axis (one suite dominates the range)
python plot_benchmark_results.py --log

# Hide bar value labels
python plot_benchmark_results.py --no-values
```

Each figure carries a two-line subtitle auto-derived from the result
dict:

```
NVIDIA H100 80GB HBM3  ·  D=128  ·  batch=1,048,570
pow-law(α=1.05)  ·  hotness=10  ·  pool=none  ·  requested mapping=indirect
```

`cache_footprint_ratio` is intentionally not in the subtitle — it shows
up in the per-panel headers on the top secondary x-axis instead
(`Caching cfr=0.8`, `Caching cfr=1.0`).
Fields populated by `run_single_benchmark`: `gpu_name`, `embedding_dim`,
`batch_size`/`num_tables`, `feature_distribution`, `alpha`, `max_hotness`,
`pooling_mode`, `value_row_mapping`, `cache_footprint_ratio`.  Any field missing from a legacy
JSON is silently skipped.

Layout: one row per optimizer; within each row, every panel (`GPU`,
one per caching ratio, `NoCaching`, `NoHBM`) is drawn side-by-side on a
**shared y-axis**.  Panel names sit on a secondary axis at the top,
train/eval labels under the bars, dotted separators between panel
regions.  Each panel shows a stacked `train (fwd + bwd)` bar plus a
separate `eval` bar for DynamicEmb vs TorchRec.  Because modes span
~0.5 ms (GPU) to ~40 ms (NoHBM), GPU bars look small under the shared
scale — pass `--log` to expand the low end.

### Test Results

Each case used a fresh single-GPU process with eight CPU threads bound to
the local NUMA node. The timed pass replays 100 batches after one warmup
pass. Seed 42 and a power-law exponent of 1.05 give an average of 433,723
unique keys per batch in the caching runs. Forward calls prefetch on demand.
Training times include the embedding forward and backward passes.

Run configuration:
- hardware: NVIDIA H100 80GB HBM3 (single GPU)
- embedding_dtype: float32
- embedding_dim: 128
- num_tables: 10 (per-table batch = total / 10 = 104,857; total batch = 1,048,570)
- cache_algorithm: lru
- gpu_ratio: 1.0 (`TestGpu`) / [computed from the cache budget](#cache-footprint-sizing-testcaching)
  (`TestCaching`) / 0.1 (`TestNoCaching`) / 0.0 (`TestNoHbm`)
- per-table capacity: 1,677,721 rows for `TestGpu` and 26,843,545 rows for the other suites
- optimizers: adam (`eps=1e-8`) and sgd
- num_iterations: 100
- value_row_mapping: `INDIRECT` for DynamicEmbStorage. HybridStorage has its own tier layout.

The [timing results](benchmark_results.json) include both DynamicEmb and
TorchRec TBE. Each bar shows milliseconds per step. Lower is better.

The following rows show `TestCaching` at revision `d6276da5`. Forward,
backward and evaluation times are in ms per step. Training speedup divides
TorchRec training time by DynamicEmb training time. Each row reports one
100-step run. Small differences can vary across runs.

| Optimizer | Cache ratio | Forward | Backward | Train | TorchRec train | Eval | TorchRec eval | Train speedup |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| SGD | 0.8 | 4.077 | 0.686 | 4.763 | 4.781 | 2.041 | 4.027 | 1.00× |
| SGD | 1.0 | 2.582 | 0.695 | 3.277 | 4.146 | 1.562 | 3.381 | 1.27× |
| Adam | 0.8 | 9.746 | 0.991 | 10.737 | 14.981 | 2.126 | 4.027 | 1.40× |
| Adam | 1.0 | 4.604 | 0.993 | 5.597 | 14.359 | 1.596 | 3.394 | 2.57× |

Adam at 0.8 showed substantial run-to-run variation. With no other
benchmark on the node, consecutive runs of the same TorchRec comparison
measured 9.381 ms for `90ba4453` and 9.357 ms for `d6276da5`. Both used
a 66-block gather limit. The table, JSON and plot retain the initial
10.737 ms measurement. The isolated runs did not reproduce the slowdown.

![benchmark of BatchedDynamicEmbeddingTables vs TorchRec TBE](./plots/benchmark_bdet_plot.png)

#### Cached training across GPU platforms

With `caching=True`, training was **1.40× to 4.17× faster than NVIDIA main**
across 16 configurations. Each comparison uses the same GPU and host
for both revisions. Main (`1c4bbadb`) used `SLOT` and this PR (`64f4767f`)
used `INDIRECT`, so the speedups include the effect of row mapping.
The [row mapping comparison](#row-mapping-comparison) below measures
that effect separately on H100.

**Cache budget** is the target number of cache rows divided by the
number of distinct keys observed over all 100 batches. For a table with
one million distinct keys, 80% targets 800,000 rows and 100% targets one
million. The measured hit rate can be lower even at 100%.

![Training time for TorchRec static tables, DynamicEmb main and this PR on H100, B200, B300 and GB300 with SGD and Adam at 80% and 100% cache budgets](./plots/caching-platforms.png)

Each bar shows forward plus backward time in ms per step. Lower is faster.
The ratios below the GPU names divide main time by PR time using unrounded
measurements. The orange bars show separate TorchRec static table runs
using FBGEMM TBE. The PR recorded lower times than TBE in all eight
Adam cases and four of the eight SGD cases. The Blackwell TBE runs used
different hosts, so only the two DynamicEmb revisions enter the speedup
calculation.

**Evaluation took longer on this PR than on main on all four platforms
at the 100% cache budget.**

<details>
<summary>Training and evaluation times in ms per step, with benchmark conditions</summary>

| GPU | Optimizer | Cache budget | Runs per revision | TorchRec train | main train | PR train | PR vs main | TorchRec eval | main eval | PR eval |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| H100 | SGD | 80% | 1 | 4.781 | 19.709 | 4.722 | **4.17×** | 4.027 | 3.117 | 1.976 |
| H100 | SGD | 100% | 1 | 4.146 | 10.073 | 3.184 | **3.16×** | 3.381 | 1.081 | 1.504 |
| H100 | Adam | 80% | 1 | 14.981 | 23.040 | 9.173 | **2.51×** | 4.027 | 3.249 | 2.072 |
| H100 | Adam | 100% | 1 | 14.359 | 11.596 | 5.388 | **2.15×** | 3.394 | 1.089 | 1.512 |
| B200 | SGD | 80% | 3 | 5.051 | 11.745 | 7.456 | **1.58×** | 3.668 | 1.531 | 1.910 |
| B200 | SGD | 100% | 2 | 3.621 | 6.321 | 4.527 | **1.40×** | 2.916 | 0.612 | 1.561 |
| B200 | Adam | 80% | 1 | 14.715 | 15.079 | 8.201 | **1.84×** | 3.718 | 1.607 | 1.906 |
| B200 | Adam | 100% | 1 | 14.404 | 7.956 | 4.403 | **1.81×** | 2.918 | 0.617 | 1.513 |
| B300 | SGD | 80% | 1 | 4.401 | 11.399 | 4.734 | **2.41×** | 3.761 | 1.488 | 2.331 |
| B300 | SGD | 100% | 1 | 3.619 | 6.332 | 3.277 | **1.93×** | 2.916 | 0.635 | 1.839 |
| B300 | Adam | 80% | 1 | 15.719 | 15.338 | 8.442 | **1.82×** | 3.694 | 1.604 | 2.013 |
| B300 | Adam | 100% | 1 | 14.934 | 8.057 | 4.472 | **1.80×** | 2.897 | 0.640 | 1.626 |
| GB300 | SGD | 80% | 3 | 2.968 | 12.986 | 3.857 | **3.37×** | 2.364 | 1.719 | 1.433 |
| GB300 | SGD | 100% | 3 | 2.789 | 6.933 | 2.612 | **2.65×** | 2.191 | 0.653 | 1.350 |
| GB300 | Adam | 80% | 3 | 6.349 | 15.820 | 5.413 | **2.92×** | 2.363 | 1.972 | 1.765 |
| GB300 | Adam | 100% | 3 | 6.178 | 8.170 | 3.447 | **2.37×** | 2.201 | 0.668 | 1.474 |

The run counts apply to each DynamicEmb revision. Each process ran
`TestCaching` with `--no-torchrec`, eight PyTorch CPU threads and on-demand
prefetch. It replayed 100 batches after one warmup pass. The workload used
ten unpooled FP32 tables of dimension 128, 1,048,570 input positions per
batch and LRU eviction. Each column reports the median of the per-run
means when a case ran more than once. On B200, SGD at 80% varied from
7.419 to 8.877 ms on this PR.

Each TorchRec bar shows one 100-step run. The H100 values come from
[the original comparison](benchmark_results.json) above. On Blackwell,
we ran FBGEMM TBE alone on separate hosts. We verified that the input
keys matched the corresponding DynamicEmb runs by SHA-256 and checked
precomputed offsets against CPU FBGEMM before warmup.

The static runs used PyTorch 2.14 with FBGEMM 1.9 on B200 and B300, and
PyTorch 2.12 dev with FBGEMM 2026.5.21 on GB300. The B300 host used a
Xeon Platinum 8570 for TBE and a Xeon 6776P for DynamicEmb. Software
versions and host hardware can affect the timings.

On B200 and B300 the DynamicEmb container lacked a working FBGEMM CUDA
offsets operation. Both revisions used offsets computed before warmup
and checked against CPU FBGEMM for each batch. The H100 and GB300
DynamicEmb runs used native offsets.

</details>

#### H100 prefetch and MLP overlap

We compared main (`1c4bbadb`) and this PR on the same H100 node with
PyTorch 2.13, an 80% cache budget and a BF16 MLP (1280 → 1024 → 128).
Main used GPU row transfers. This PR used the default CPU gather and
background writeback for explicit prefetch. Both ran the MLP on the GPU.

| Optimizer | Depth | main (ms/step) | This PR (ms/step) | vs main | main overlap | PR overlap |
|---|---:|---:|---:|---:|---:|---:|
| SGD | 0 | 23.77 | 9.15 | **2.60×** | 0.0% | 0.0% |
| SGD | 2 | 22.26 | 6.25 | **3.56×** | 63.6% | 70.9% |
| Adam | 0 | 26.87 | 14.55 | **1.85×** | 0.0% | 0.0% |
| Adam | 2 | 25.34 | 8.95 | **2.83×** | 64.0% | 99.7% |

Each 100-step Nsight Systems window contains 99 intervals between embedding
forward starts. We dropped six intervals at each end and averaged the
remaining 87. Speedups use unrounded means and include profiling overhead.
Overlap is the fraction of active MLP forward and backward kernel time
that coincides with later batches’ prefetch kernels, copies or CPU gather
callbacks. Concurrent work counts once.

**Depth 0 uses explicit prefetch.** After training batch B, the application
calls `prefetch()` for B+1 immediately before its forward. Once placement
has identified the victims and their values are saved, refill and writeback
can overlap. Forward waits for the cache fill. The next dependent backing
access waits for CPU scatter.

![Depth 0 with SGD. Placement precedes cache refill and victim writeback. Forward waits for cache fill.](./plots/mlp-prefetch-stages.png)

**Depth 2 queues two batches ahead of the first forward.** While the GPU
trains B, it can refill B+1 and place keys for B+2. Each row follows one
stream. Brackets label batches. The colored bars show activity in one
representative step.

![SGD on H100 by batch and CUDA stream. Speedup over main is 2.60× at depth 0 and 3.56× at depth 2.](./plots/mlp-prefetch-sgd.png)

In both PR traces, S7 runs training and S13 runs prefetch preparation.
S144 orders CPU gather callbacks, S145 transfers rows to the GPU and fills
the cache, and S143 copies victims to the host. These IDs are specific to
the captures. Green bands show MLP overlap. Gray marks the gap from the
dense update to the next embedding forward.

![Adam on H100 by batch and CUDA stream. Speedup over main is 1.85× at depth 0 and 2.83× at depth 2.](./plots/mlp-prefetch-adam.png)

The [three-step view](../docs/inclusive_cache_performance.md#prefetch-and-mlp-overlap-on-h100)
links each highlighted cache fill to its forward. CPU scatter time was
not measured separately.

![Three steps at depth 2. Refill finishes 3.66 ms before SGD batch 57 and 2.50 ms before Adam batch 56.](./plots/mlp-prefetch-cpu.png)

#### Row mapping comparison

These [TestCaching runs](#value-row-mapping) use a cache footprint ratio
of 0.8 and `--no-torchrec`. Each row is a separate 100-step measurement
on the same GPU, in milliseconds per step. Compare mappings within this
table, since the suite above also builds and runs TorchRec.

| Optimizer | Requested | Resolved | Forward | Backward | Train | Eval |
|---|---|---|---:|---:|---:|---:|
| SGD | INDIRECT | INDIRECT | 4.030 | 0.712 | 4.741 | 1.968 |
| SGD | SLOT | SLOT | 6.395 | 0.680 | 7.074 | 2.946 |
| SGD | AUTO | SLOT | 6.403 | 0.683 | 7.087 | 2.960 |
| Adam | INDIRECT | INDIRECT | 8.211 | 0.994 | 9.204 | 2.051 |
| Adam | SLOT | SLOT | 12.242 | 0.990 | 13.232 | 3.081 |
| Adam | AUTO | SLOT | 12.234 | 0.991 | 13.225 | 3.084 |

Compared with `SLOT`, `INDIRECT` reduced training time by 33.0% for SGD
and 30.4% for Adam in these runs. Most of the savings came from forward.
`AUTO` selected `SLOT` in both cases. The two rows for slot addressing
show run-to-run variation.

#### Per-op breakdown (DynamicEmb side)

Each [Nsight Systems capture](#nsight-systems-nsys-profiling) covers
100 iterations with `INDIRECT` and `--no-torchrec`. Both inclusive ranges
appeared in every caching iteration. The table reports milliseconds per
iteration from `--inclusive-stages`. Kernel sums count concurrent work
separately. GPU active time counts each interval with a kernel or copy
in flight once. The exchange copy column is part of exchange GPU active
time.

| Optimizer | Cache ratio | Placement kernel sum | Placement GPU active | Exchange kernel sum | Exchange copy active | Exchange GPU active |
|---|---:|---:|---:|---:|---:|---:|
| SGD | 0.8 | 0.917 | 0.919 | 3.343 | 2.000 | 2.535 |
| SGD | 1.0 | 0.774 | 0.777 | 2.211 | 0.855 | 1.254 |
| Adam | 0.8 | 0.917 | 0.920 | 12.565 | 0.000 | 6.976 |
| Adam | 1.0 | 0.777 | 0.779 | 4.396 | 0.000 | 3.102 |

Exchange took more GPU active time than placement at both cache ratios.
Early gathering ran on another stream during exchange. SGD also used
copy-engine writeback. Adam moved victim rows in the GPU kernel, so its
exchange copy column is zero even though it transferred data.

For Adam at cache footprint ratio 1.0, the kernels sum to 6.450 ms per
iteration. Exchange and ready gather overlap for 1.294 ms. Counting
that overlap once gives 5.156 ms of kernel activity. The mean span
from the first kernel start to the last kernel end is 5.563 ms, including
0.408 ms of gaps. Values are rounded independently.

The profiled backward includes gradient creation with `torch.ones_like`.
The timed benchmark reuses a preallocated gradient.

![Adam, cache footprint ratio 1.0](./plots/nsys-adam-1.0.sunburst.png)

The all-HBM SGD trace uses one CUDA stream. Its kernels sum to 1.256 ms
and the gaps add 0.300 ms for a mean span of 1.556 ms per iteration.

![SGD, all tables in HBM](./plots/nsys-sgd-gpu.sunburst.png)

## 3.Benchmark distributed EmbeddingCollection (multi-GPU, multi-node)

`benchmark_distributed_embedding_collection.py` times a row-wise sharded
`EmbeddingCollection` of DynamicEmb tables (all in HBM: no caching, no host
memory) across GPUs and nodes, one process per GPU. It times the embedding
alone. Before the run, each GPU draws two batches with random sequence
lengths and keys, and the iterations take them in turn. So the amount each
GPU sends and receives changes from one iteration to the next, and no
iteration repeats the one before it, whose keys and rows the GPU's caches
may still hold. From the third call on (every timed one), the keys a lookup
asks for are already in its table, where the first two calls put them: the
timed lookups find their keys instead of inserting them, in tables that
hold only the two batches' keys (about 24% of the key range on one node at
the configuration below, 66% on four). This
is the same for every dist. No loss is computed. The forward returns a zero
in its place, and the backward gives each looked-up row a gradient drawn
once before the run: +1 or -1 per element, from `--seed` and the rank, so
every dist gets the same. The EC returns its rows as one `JaggedTensor`
over all features, in the input's order: the benchmark replaces TorchRec's
`construct_jagged_tensors`, which splits them into a `JaggedTensor` per
feature, with one that keeps them whole (TorchRec's expansion of index
dedup, an `index_select` by the reverse indices, stays). That split is host
work that grows with the features, the same for every dist (about 4 ms at
1,024 features on GB300), and its backward is a cat of the features'
gradients. So the step holds no work per feature outside the dists, and the
gradient goes to the rows in one autograd edge.

The first call makes what the dists keep (the hierarchical dist's op and
its windows). After a barrier, the warmup (`--warmup`, 20 iterations) and
the timed iterations (`--num_iterations`, 20) run back to back: nothing of
the benchmark's between them syncs the host with the GPU, so the timed
iterations follow the warmup without a pause and the ranks reach them in
step. The dists and the lookup keep their own host syncs in every call (one
in the hierarchical dist's input dist, several in TorchRec's, two in
DynamicEmb's lookup), so the host runs at most part of an iteration ahead
of the GPU, and where the GPU waits for the host, the wait is in the step.
A CUDA event before the first timed iteration and one after the last time
them: the step is the time between them on the GPU, its idle gaps
included, over the timed iterations. Python's garbage collector is off in
the warmup and the timed iterations (`--timed_gc`). The loop is a plain
training loop (the forward, then `backward()` on that zero) or one of
TorchRec's train pipelines, with one of these ways to move keys and rows
between GPUs (`--output_dist`):

* `torchrec`: TorchRec's input and output dists (bucketize and NCCL
  all-to-alls; reorder, all-to-all, `index_select`).
* `hierarchical`: DynamicEmb's hierarchical dist
  ([docs/hier_output_dist.md](../docs/hier_output_dist.md)). Its own input
  dist does all the planning, with one host sync per call. Its output dist
  only moves rows: one kernel per direction, and before the backward's, when
  a call has heavy rows, two short kernels that add up their gradients. Its
  capacities come from the benchmark's own batches (`--capacity`). It takes
  index-deduplicated keys: its calls deduplicate them, with or without
  `--use_index_dedup`.
* `auto`: `hierarchical` where the build has it, else `torchrec`.

### How to run

`hierarchical` needs DynamicEmb built against NCCL 2.30.7 or newer
([docs/hier_output_dist.md](../docs/hier_output_dist.md), section 4.2);
`auto` takes TorchRec's dists on a build without it, and `torchrec` runs on
any build. Run from `corelib/dynamicemb`, with DynamicEmb installed, one
process per GPU, and ranks numbered node by node (torchrun and Slurm's
default task layout do this). The words used here (GIN, rail, proxy,
`lookup_rows`, `proxy_rows` and the like) are explained in
[docs/hier_output_dist.md](../docs/hier_output_dist.md), sections 2 and
7.5.

```bash
BENCH=benchmark/benchmark_distributed_embedding_collection.py
ARGS="--num_tables 8 --num_embeddings 4000000 --local_batch_size 4096 \
      --max_seq_len 32 --use_index_dedup"
export NCCL_CROSS_NIC=0                            # GIN on the rails only (recommended)
export NCCL_NET_PLUGIN=none NCCL_GIN_PLUGIN=none   # only where NCCL's plugin cannot run GIN (Eos, GB300)

# 1 node, 8 GPUs
torchrun --nproc_per_node 8 $BENCH $ARGS --output_dist hierarchical

# 2 or 4 nodes under Slurm, one task per GPU
srun -N 2 --ntasks-per-node 8 python $BENCH $ARGS --output_dist hierarchical
srun -N 4 --ntasks-per-node 8 python $BENCH $ARGS --output_dist hierarchical
```

* The script reads torchrun's variables, or makes them from Slurm's: `RANK`,
  `WORLD_SIZE` and `LOCAL_RANK` from `SLURM_PROCID`, `SLURM_NTASKS` and
  `SLURM_LOCALID`, and `LOCAL_WORLD_SIZE` from the tasks per node. Under a
  bare `srun`, `MASTER_ADDR` defaults to the step's first node and
  `MASTER_PORT` to 29500.
* A node is the hierarchical dist's: NCCL's LSA team, which the script reads
  once before it builds a model (`hier_node_size` in `benchmark_utils.py`,
  through `dynamicemb.shard.node_size`). On Eos that is a machine's 8 GPUs;
  with multi-node NVLink (GB200 and GB300 NVL72) it is the job's GPUs of
  the rack when the job runs inside one rack, and across racks what NCCL
  gives ([docs/hier_output_dist.md](../docs/hier_output_dist.md), section
  4.2). Both dists' rows over NVLink and IB, the capacities and the trace's
  node peers count by it. `LOCAL_WORLD_SIZE` stays the GPUs of a host:
  TorchRec's planner and the NIC counters (`--nic_counters`) take it. The
  JSON result gives both counts (`nodes`, `hosts`), and the printed header
  gives `hosts` when they differ. A build without the hierarchical dist
  takes a host for a node, and says so.
* Export NCCL variables before `srun`: `--export=ALL,VAR=x` does not override
  a variable that is already exported. Give every side of a comparison the
  same NCCL settings.
* Run one multi-node job step at a time, and compare setups on the same
  nodes, in turn (the network is shared and nodes differ).

Before it builds the model, `hierarchical` counts what the benchmark's own
batches need of each capacity (`--capacity measure`, the default), and takes
`--capacity_factor` (1.25) times that. So every call fits: a call that
does not raises at its second wait, naming the capacity to raise.

The configuration above has 8 tables of 4,000,000 rows, dim 128, fp32, SGD,
4096 samples per GPU, sequence lengths from 1 to 32 (about 540,000 keys per
GPU and iteration) and index dedup. Two workloads, each with both dists:

```bash
for DIST in torchrec hierarchical; do
  EXTRA="--nic_counters"; [ $DIST = hierarchical ] && EXTRA="$EXTRA --kernel_times"
  $LAUNCH $BENCH $ARGS --output_dist $DIST $EXTRA                     # uniform keys
  $LAUNCH $BENCH $ARGS --output_dist $DIST $EXTRA --key_dist pow-law  # power-law keys
done      # $LAUNCH: the torchrun or srun prefix above
```

For sequence embeddings, both dists also run without `--use_index_dedup`.
TorchRec's dists then send every key, and the hierarchical dist deduplicates
its own keys. For pooled embeddings, the flag selects the representation
communicated between GPUs. See [Pooled communication sweep](#pooled-communication-sweep).

More runs on the same configuration:

* `--check` compares four training steps with a TorchRec reference. For
  pooled embeddings it also verifies which collective ran on every rank.
  A mismatch exits with status 1. See *Options* for the sequence check.
* `--pipeline sparse_dist` or `--pipeline prefetch`: TorchRec's
  `TrainPipelineSparseDist` or `PrefetchTrainPipelineSparseDist`.
* `--trace --trace_out run.npz` (`hierarchical`, on a build with
  `DYNAMICEMB_HIER_TRACE=1`): the output dist's kernel timelines, IB and
  NVLink use and their overlap. A traced build is slower, so take times from
  a build without the trace.
* `--host_stages` (plain loop): where the CPU waits for the GPU.
* `--call_events` (plain loop): CUDA events in every timed call, for the
  per-call metrics (*Metrics*).
* `--capacity <entries>`: the capacities by hand, for example to see calls
  that do not fit.

#### Results

The final runs compare TorchRec's dists (`--output_dist torchrec`) with the
hierarchical dist (`--output_dist hierarchical`) in the plain loop, with
power-law keys (`--key_dist pow-law --alpha 1.05`), 8 tables of 4,000,000
rows, dim 128, fp32, SGD and index dedup. The step is `iter_ms_mean`. After
the first call and a barrier, 20 warmup iterations and 20 timed ones run
back to back, with no sync of the benchmark's between them (the dists and
the lookup keep their own). A CUDA event before the first timed iteration
and one after the last give the time of the 20 on the GPU, its idle gaps
included; the step is that over 20, the mean over ranks. Each point ran in
rounds, the two dists in turn at each point, TorchRec's first in some
rounds and the hierarchical dist first in others: three rounds on Eos, in
one allocation, and five on GB300, rounds 1 to 3 in one allocation and
rounds 4 and 5 in a second on the same four trays, added after rounds 1 to
3 showed stalls at 16 GPUs (see the GB300 note below). The tables give the
median of the rounds. The points are F features (8 tables of F/8 features
each, `--features_per_table`) by a number of samples per GPU
(`--local_batch_size`), with 1 to N keys per sample and feature, drawn
uniformly (`--max_seq_len N --seq_len_dist uniform`):

| case | F | samples per GPU | keys per sample and feature | keys per GPU and iteration |
|---|---|---|---|---|
| 1 | 8 | 8,192 / 16,384 / 32,768 | 1-4 | 164K / 328K / 655K |
| 2 | 1,024 / 2,048 / 4,096 | 128 | 1-4 | 328K / 655K / 1.31M |
| 3 | 8 | 128 | 1-1,024 / 1-2,048 / 1-4,096 / 1-8,192 | 525K / 1.05M / 2.10M / 4.19M |

```bash
COMMON="--num_tables 8 --num_embeddings 4000000 --use_index_dedup --num_iterations 20 --warmup 20 \
        --pipeline none --profile_iterations 0 --key_dist pow-law --alpha 1.05 --json_out results.jsonl"
for DIST in torchrec hierarchical; do   # here one dist after the other; the runs took both in turn at each point
  for B in 8192 16384 32768; do      # case 1
    $LAUNCH $BENCH $COMMON --output_dist $DIST --features_per_table 1 --local_batch_size $B \
      --max_seq_len 4 --seq_len_dist uniform
  done
  for P in 128 256 512; do           # case 2
    $LAUNCH $BENCH $COMMON --output_dist $DIST --features_per_table $P --local_batch_size 128 \
      --max_seq_len 4 --seq_len_dist uniform
  done
  for N in 1024 2048 4096 8192; do   # case 3
    $LAUNCH $BENCH $COMMON --output_dist $DIST --features_per_table 1 --local_batch_size 128 \
      --max_seq_len $N --seq_len_dist uniform
  done
done
```

On Eos (H100 nodes of 8 GPUs: NVLink inside a node, a 400 Gb/s IB NIC per
GPU between nodes; the hierarchical dist's node is a machine), on 1, 2 and 4
nodes. TorchRec's step / the hierarchical dist's step, in ms, and the
hierarchical dist against TorchRec's:

| F × samples per GPU (keys per sample and feature) | keys per GPU | 8 GPUs | 16 GPUs | 32 GPUs |
|---|---|---|---|---|
| 8 × 8k (1-4) | 164K | 3.04 / 1.36 (-55%) | 4.07 / 1.99 (-51%) | 5.38 / 2.31 (-57%) |
| 8 × 16k (1-4) | 328K | 3.68 / 1.53 (-58%) | 5.71 / 2.54 (-56%) | 8.05 / 3.04 (-62%) |
| 8 × 32k (1-4) | 655K | 5.26 / 1.95 (-63%) | 8.94 / 3.40 (-62%) | 13.38 / 4.31 (-68%) |
| 1k × 128 (1-4) | 328K | 4.75 / 1.62 (-66%) | 7.59 / 2.68 (-65%) | 11.75 / 3.30 (-72%) |
| 2k × 128 (1-4) | 655K | 7.40 / 2.17 (-71%) | 12.71 / 3.64 (-71%) | 20.64 / 4.58 (-78%) |
| 4k × 128 (1-4) | 1.31M | 12.55 / 3.33 (-73%) | 22.55 / 5.62 (-75%) | 37.81 / 7.20 (-81%) |
| 8 × 128 (1-1k) | 525K | 3.96 / 1.77 (-55%) | 5.87 / 3.07 (-48%) | 7.37 / 3.79 (-49%) |
| 8 × 128 (1-2k) | 1.05M | 5.74 / 2.53 (-56%) | 8.83 / 4.47 (-49%) | 11.36 / 5.75 (-49%) |
| 8 × 128 (1-4k) | 2.10M | 9.09 / 4.00 (-56%) | 14.54 / 6.99 (-52%) | 18.40 / 9.23 (-50%) |
| 8 × 128 (1-8k) | 4.19M | 15.40 / 6.76 (-56%) | 24.60 / 11.29 (-54%) | 31.25 / 14.94 (-52%) |

On GB300 (NVL72 trays of 4 GPUs), on 1, 2 and 4 trays of one rack: one
NVLink domain, so one node of 4, 8 and 16 GPUs for the hierarchical dist.
Each rank runs pinned to cores of its GPU's CPU (below):

| F × samples per GPU (keys per sample and feature) | keys per GPU | 4 GPUs | 8 GPUs | 16 GPUs |
|---|---|---|---|---|
| 8 × 8k (1-4) | 164K | 3.80 / 1.78 (-53%) | 3.89 / 1.78 (-54%) | 4.08 / 1.77 (-56%) |
| 8 × 16k (1-4) | 328K | 3.80 / 1.70 (-55%) | 3.84 / 1.75 (-55%) | 4.31 / 1.73 (-60%) |
| 8 × 32k (1-4) | 655K | 4.23 / 1.84 (-56%) | 4.69 / 1.88 (-60%) | 5.82 / 1.92 (-67%) |
| 1k × 128 (1-4) | 328K | 4.41 / 1.82 (-59%) | 4.95 / 1.81 (-63%) | 6.20 / 1.82 (-71%) |
| 2k × 128 (1-4) | 655K | 5.38 / 1.99 (-63%) | 6.79 / 2.03 (-70%) | 9.65 / 2.09 (-78%) |
| 4k × 128 (1-4) | 1.31M | 8.21 / 2.63 (-68%) | 11.04 / 2.72 (-75%) | 16.88 / 3.06† (-82%†) |
| 8 × 128 (1-1k) | 525K | 3.82 / 1.72 (-55%) | 3.84 / 1.77 (-54%) | 4.89† / 1.82 (-63%†) |
| 8 × 128 (1-2k) | 1.05M | 4.76 / 2.18 (-54%) | 4.85 / 2.24 (-54%) | 4.94 / 2.30 (-54%) |
| 8 × 128 (1-4k) | 2.10M | 6.70 / 3.04 (-55%) | 6.70 / 3.16 (-53%) | 6.85 / 3.24 (-53%) |
| 8 × 128 (1-8k) | 4.19M | 10.24 / 4.88 (-52%) | 10.30 / 5.02 (-51%) | 11.23 / 5.13 (-54%) |

* `--check` passed at every scale (8 × 128, 1 to 1,024 keys per sample and
  feature): over 4 steps of SGD, the hierarchical dist's outputs equal
  TorchRec's bit for bit (fp32, power-of-two GPU counts).
* Eos: over the 60 combinations of point, scale and dist, the slowest of
  the three rounds was 0.6% above the fastest at the median, and more than
  5% above it at 4 of them (at most 16%: the first round of the
  hierarchical dist at 8 × 128 (1-1k) on 8 GPUs).
* GB300 runs pinned. `nvidia-smi topo -m` puts GPUs 0 and 1 on cores 0-71
  and GPUs 2 and 3 on cores 72-143; local ranks 0 to 3 ran on cores 8-39,
  40-71, 80-111 and 112-143 (`taskset -c <cores>` in front of `python` in
  each task), the first 8 cores of each CPU left to the system. Unpinned, a
  rank's main Python thread sometimes waited 1 to 4 ms for a CPU after it
  was woken (in the longest cases behind another rank's thread on its
  core), and every rank waited for it in the call's collective kernels:
  with the benchmark's earlier timing, on four trays of another rack, the
  hierarchical dist's 16-GPU steps unpinned were 1.3 to 3.1 times its
  pinned ones, and at 8 × 16k and 1k × 128 about as long as TorchRec's.
  There, pinning also shortened TorchRec's 16-GPU steps (unpinned 1.03 to
  1.34 times pinned) but lengthened its 4-GPU steps by 2% to 13% (cause
  unknown). Pinned, a rank still stalls at times, for tens of ms, at random
  (cause unknown), and every rank waits for it. At 4 and 8 GPUs the five
  rounds of a point spread by at most 3% and 5%; at 16 GPUs 10 of the 20
  points and dists had a round more than 10% above their fastest, and at
  two of them the median of the five is itself a slow round, marked † in
  the table: the hierarchical dist at 4k × 128 (3.06 ms; its two fastest
  rounds 2.78 and 2.80 ms, about 83% shorter than TorchRec's 16.88 ms) and
  TorchRec's dists at 8 × 128 (1-1k) (4.89 ms; their two fastest rounds
  4.05 and 4.10 ms, against which the hierarchical dist's 1.82 ms is about
  55% shorter).
* Rank 0 of one more run per point and dist was captured with nsys (the
  run's options plus `--nvtx`), at 8 × 32k, 4k × 128 and 8 × 128 (1-8k), on
  32 Eos GPUs and 16 GB300 GPUs. Each capture holds the 20 warmup and the
  20 timed iterations, with no sync of the benchmark's between them, and
  the timed iterations' span on the GPU (from their first kernel's start to
  their last one's end, idle time included) over 20 is that run's step.
  Against the tables' medians, the captured runs' steps were 0% to 4%
  longer on Eos. On GB300 the hierarchical dist's were 1% to 5% longer (at
  4k × 128, whose median is a slow round, 4% shorter than it and 5% longer
  than its two fastest rounds), and TorchRec's dists' 4% to 14% longer: at
  8 × 32k every iteration about 10% longer (about 0.6 ms, as at that point
  on Eos; likely nsys tracing the input dist's many CUDA calls), at 8 × 128
  (1-8k) some iterations up to 16.5 ms against a median step of 11.2 ms.

#### Output dist kernels at large batch

A large-batch workload: one table of 268 million rows, bf16, and 16,384
samples per GPU, each with 1 to 1,536 keys drawn uniformly (jagged
lengths: about 12.6 million keys per GPU and iteration):

```bash
LARGE="--num_tables 1 --num_embeddings 268435456 --local_batch_size 16384 \
       --max_seq_len 1536 --seq_len_dist uniform --emb_dtype bf16 --output_dtype bf16 \
       --num_iterations 10 --warmup 3 --use_index_dedup"
$LAUNCH $BENCH $LARGE --output_dist hierarchical --kernel_times   # on 1, 2 and 4 nodes
```

The runs below use the defaults: a payload of 512 KiB per chunk
(`DYNAMICEMB_HIER_PAYLOAD_KB`) and a ring of 512 MiB at most
(`DYNAMICEMB_HIER_PROXY_MB`;
[docs/hier_output_dist.md](../docs/hier_output_dist.md), sections 4.4, 12.1
and 15.3). Across nodes, a proxy's stream for one call (1.57 GB on 2 nodes,
2.36 GB on 4) is more than its ring holds, so it passes through the ring in
laps: 3 on 2 nodes, 5 on 4.

On Eos (H100 nodes of 8 GPUs, with a 400 Gb/s NIC per GPU), the output
dist's kernels take these times (the median of 3 runs). A kernel's bandwidth
is the busiest GPU's bytes per call on the link that bounds it, over the
kernel's time (`output_dist_kernel_ms_median`). The bytes are those of
`traffic_max` (*Metrics*; one call per iteration here), in rows of 256
bytes: across nodes `rows_ib`, what its NIC moves in the busier direction;
on one node the larger of `rows_nvlink` and `rows_served`, what it pulls
from its node peers and what they pull from it. The ceiling of IB is
50 GB/s per NIC and direction. That of NVLink is the best all-to-all rate
per GPU that `nvlink_ceiling.cu` measured on the same node
(*NVLink ceiling*): 330 GB/s with SM loads, as the forward pulls, and
352 GB/s with SM stores, as the backward pushes.

| nodes (GPUs) | link | GB per GPU and call | forward ms | forward GB/s (% of ceiling) | backward ms | backward GB/s (% of ceiling) |
|---|---|---|---|---|---|---|
| 1 (8) | NVLink | 2.76 | 8.33 | 331.6 (100%) | 7.94 | 348.1 (99%) |
| 2 (16) | IB | 1.34 | 28.29 | 47.5 (95%) | 32.20 | 41.8 (84%) |
| 4 (32) | IB | 2.02 | 41.93 | 48.1 (96%) | 41.82 | 48.2 (96%) |

On 2 nodes the backward reaches 84% because of the ring's laps: a ring that
holds the stream in one lap (`DYNAMICEMB_HIER_PROXY_MB=12288`) gives
28.55 ms there (47.1 GB/s, 94%, in 2 runs); on 4 nodes the laps cost little.

These runs are of commit `45101458`; this batch was not timed again on the
commits after it.

#### Pooled communication sweep

For row-wise pooled training, enable requester-side pooling with `--use_index_dedup`
and the transport for deduplicated rows with `--output_dist`. Each timing
below includes the forward pass, backward pass, and SGD update.

| Mode | Benchmark flags | Data communicated |
| --- | --- | --- |
| Owner pooling | `--output_dist torchrec` | Each owner pools its rows. TorchRec reduce-scatters the partial bags. |
| Dedup + TorchRec | `--use_index_dedup --output_dist torchrec` | Requesters deduplicate keys per table. TorchRec all-to-all returns the unique rows for local pooling. |
| Dedup + hierarchical | `--use_index_dedup --output_dist hierarchical` | The hierarchical dist fetches unique rows and reduces the original bags on the requester. |

To reproduce a cell, select a flag set above and the table's `--pooling sum`
or `--pooling mean`. Set `--features_per_table` to Features divided by 8,
`--local_batch_size` to Samples/GPU, and `--max_seq_len` to Max bag length.
The following shared options reproduce the ten workloads in the [benchmark
sweep](#results).

```bash
--num_tables 8 --num_embeddings 4000000 --embedding_dim 128 \
--emb_dtype fp32 --output_dtype fp32 --optimizer sgd --pipeline none \
--key_dist pow-law --alpha 1.05 --seq_len_dist uniform --seed 1234 \
--warmup 20 --num_iterations 20 --profile_iterations 0
```

Each cell gives **owner pooling / dedup + TorchRec / dedup + hierarchical**
in milliseconds per training step (lower is faster). Each value is the median
of three runs, using the rank-averaged CUDA event time over 20 steps following
20 warmup steps. Every timed rank verified which output distribution it used.
EOS ran on one, two, or four 8-GPU H100 hosts. GB300 ran on one, two, or four
4-GPU trays in one NVLink rack per run. The first two GB300 rounds used the same
rack. The third used two other racks across its jobs.

Across the 30 shape and GPU-count combinations for each pooling operation,
the median TorchRec all-to-all time divided by hierarchical time was
**2.74× for SUM and 2.78× for MEAN on H100**, and **2.76× and 2.79× on
GB300**. Hierarchical pooling was fastest in all 60 GB300 comparisons and
51 of 60 on H100. On H100, owner pooling was fastest with 16 or 32 GPUs
and maximum bag lengths of 4,096 or 8,192, and for MEAN with 32 GPUs and
a maximum of 2,048.

Some configurations varied across runs. For example, hierarchical SUM at
2,048 features on 16 GB300s took 5.21, 2.06, and 7.20 ms. The table
reports the 5.21 ms median.

**H100 · SUM**

| Features | Samples/GPU | Max bag length | 8 GPUs | 16 GPUs | 32 GPUs |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 8 | 8,192 | 4 | 3.62 / 3.33 / 1.41 | 6.26 / 16.10 / 2.07 | 10.54 / 26.60 / 2.39 |
| 8 | 16,384 | 4 | 5.42 / 4.08 / 1.54 | 10.19 / 6.95 / 2.64 | 18.78 / 9.13 / 3.09 |
| 8 | 32,768 | 4 | 9.12 / 5.93 / 2.06 | 18.34 / 10.10 / 3.55 | 35.52 / 14.42 / 4.46 |
| 1,024 | 128 | 4 | 6.46 / 5.17 / 1.66 | 12.01 / 8.93 / 2.78 | 22.18 / 12.38 / 3.29 |
| 2,048 | 128 | 4 | 11.15 / 8.04 / 2.27 | 21.90 / 13.55 / 3.82 | 42.35 / 21.41 / 4.74 |
| 4,096 | 128 | 4 | 20.54 / 13.65 / 3.46 | 42.03 / 23.83 / 5.82 | 83.46 / 39.28 / 7.38 |
| 8 | 128 | 1,024 | 2.91 / 4.26 / 1.81 | 5.16 / 6.41 / 3.19 | 8.46 / 8.41 / 3.91 |
| 8 | 128 | 2,048 | 3.61 / 6.09 / 2.58 | 7.58 / 10.39 / 4.56 | 5.94 / 12.45 / 5.82 |
| 8 | 128 | 4,096 | 5.15 / 9.46 / 4.04 | 6.41 / 15.28 / 7.05 | 7.47 / 19.70 / 9.18 |
| 8 | 128 | 8,192 | 8.89 / 15.72 / 6.73 | 10.33 / 25.00 / 11.23 | 12.45 / 32.22 / 14.75 |

**H100 · MEAN**

| Features | Samples/GPU | Max bag length | 8 GPUs | 16 GPUs | 32 GPUs |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 8 | 8,192 | 4 | 3.71 / 3.47 / 1.52 | 6.25 / 19.48 / 2.15 | 11.00 / 24.24 / 2.49 |
| 8 | 16,384 | 4 | 5.68 / 4.36 / 1.74 | 10.47 / 8.52 / 2.83 | 19.15 / 9.70 / 3.28 |
| 8 | 32,768 | 4 | 9.66 / 6.46 / 2.43 | 18.89 / 10.91 / 3.92 | 36.42 / 14.90 / 4.83 |
| 1,024 | 128 | 4 | 6.71 / 5.41 / 1.85 | 12.33 / 9.51 / 2.96 | 22.53 / 12.55 / 3.41 |
| 2,048 | 128 | 4 | 11.65 / 8.55 / 2.63 | 22.44 / 14.15 / 4.17 | 43.19 / 21.91 / 5.10 |
| 4,096 | 128 | 4 | 21.54 / 14.68 / 4.16 | 43.07 / 24.81 / 6.52 | 84.25 / 40.46 / 8.07 |
| 8 | 128 | 1,024 | 2.97 / 4.26 / 1.84 | 6.92 / 6.61 / 3.21 | 8.31 / 10.90 / 3.92 |
| 8 | 128 | 2,048 | 3.65 / 6.08 / 2.60 | 8.26 / 10.04 / 4.58 | 5.65 / 11.94 / 5.84 |
| 8 | 128 | 4,096 | 5.21 / 9.47 / 4.06 | 6.35 / 14.92 / 7.07 | 7.39 / 19.27 / 9.23 |
| 8 | 128 | 8,192 | 8.90 / 15.72 / 6.74 | 10.36 / 24.96 / 11.25 | 12.53 / 31.89 / 14.77 |

**GB300 · SUM**

| Features | Samples/GPU | Max bag length | 4 GPUs | 8 GPUs | 16 GPUs |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 8 | 8,192 | 4 | 3.12 / 3.86 / 1.73 | 3.41 / 3.98 / 1.75 | 4.45 / 4.17 / 1.79 |
| 8 | 16,384 | 4 | 3.33 / 4.09 / 1.69 | 4.28 / 4.18 / 1.71 | 6.42 / 4.73 / 1.74 |
| 8 | 32,768 | 4 | 4.21 / 5.14 / 1.83 | 6.34 / 5.60 / 1.87 | 10.66 / 6.71 / 1.93 |
| 1,024 | 128 | 4 | 3.88 / 4.66 / 1.77 | 5.25 / 5.19 / 1.79 | 8.26 / 6.69 / 1.81 |
| 2,048 | 128 | 4 | 5.34 / 6.26 / 1.96 | 8.38 / 7.60 / 2.02 | 14.59 / 10.45 / 5.21 |
| 4,096 | 128 | 4 | 8.48 / 9.68 / 2.66 | 14.44 / 12.46 / 2.74 | 26.75 / 21.82 / 2.82 |
| 8 | 128 | 1,024 | 3.30 / 4.32 / 1.70 | 3.37 / 4.37 / 1.72 | 3.60 / 4.66 / 1.77 |
| 8 | 128 | 2,048 | 3.90 / 5.76 / 2.11 | 3.88 / 5.80 / 2.18 | 4.19 / 5.99 / 2.24 |
| 8 | 128 | 4,096 | 4.99 / 8.34 / 2.89 | 4.99 / 8.39 / 3.01 | 5.23 / 8.47 / 3.10 |
| 8 | 128 | 8,192 | 7.46 / 13.11 / 4.39 | 7.21 / 13.14 / 4.57 | 7.51 / 13.52 / 4.69 |

**GB300 · MEAN**

| Features | Samples/GPU | Max bag length | 4 GPUs | 8 GPUs | 16 GPUs |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 8 | 8,192 | 4 | 3.20 / 4.13 / 1.86 | 3.52 / 4.15 / 1.88 | 4.51 / 4.38 / 1.89 |
| 8 | 16,384 | 4 | 3.49 / 4.21 / 1.82 | 4.48 / 4.43 / 1.84 | 6.62 / 4.94 / 1.83 |
| 8 | 32,768 | 4 | 4.49 / 5.38 / 2.02 | 6.58 / 5.90 / 2.06 | 10.95 / 6.96 / 2.10 |
| 1,024 | 128 | 4 | 4.05 / 4.76 / 1.91 | 5.45 / 5.43 / 1.93 | 8.46 / 6.89 / 1.99 |
| 2,048 | 128 | 4 | 5.64 / 6.52 / 2.16 | 8.63 / 7.89 / 2.19 | 14.72 / 10.78 / 2.44 |
| 4,096 | 128 | 4 | 9.05 / 10.25 / 3.02 | 15.06 / 13.03 / 3.09 | 27.25 / 18.98 / 3.17 |
| 8 | 128 | 1,024 | 3.48 / 4.34 / 1.79 | 3.57 / 4.40 / 1.84 | 3.78 / 4.57 / 1.86 |
| 8 | 128 | 2,048 | 3.99 / 5.74 / 2.10 | 4.08 / 5.88 / 2.18 | 4.24 / 6.36 / 2.25 |
| 8 | 128 | 4,096 | 5.08 / 8.39 / 2.89 | 5.06 / 8.41 / 3.03 | 5.39 / 8.52 / 3.12 |
| 8 | 128 | 8,192 | 7.48 / 13.16 / 4.40 | 7.29 / 13.17 / 4.60 | 7.66 / 13.49 / 4.72 |

#### Hierarchical pooled versus unpooled embeddings

`--pooling none` runs a row-wise EmbeddingCollection. `--pooling sum` and
`--pooling mean` run a row-wise EmbeddingBagCollection with the same keys
and table configuration. The benchmark injects gradients of the public
output shape and includes the optimizer update in step time.

| Hardware and ranks | Local batch | Max bag length | Unpooled (ms) | SUM (ms) | MEAN (ms) |
| --- | ---: | ---: | ---: | ---: | ---: |
| EOS, 8 H100s on one host | 8,192 | 4 | 1.427 | 1.413 | 1.523 |
| EOS, 8 H100s on one host | 128 | 1,024 | 1.782 | 1.817 | 1.831 |
| EOS, 16 H100s across two hosts | 8,192 | 4 | 1.984 | 2.095 | 2.157 |
| EOS, 16 H100s across two hosts | 128 | 1,024 | 3.125 | 3.253 | 3.224 |
| GB300, 16 GPUs in one NVLink rack | 8,192 | 4 | 1.782 | 1.797 | 1.912 |
| GB300, 16 GPUs in one NVLink rack | 128 | 1,024 | 1.800 | 1.769 | 1.890 |

Each cell is the median of three runs on EOS or five runs on GB300. Each
run used CUDA events over 20 training steps after 20 warmup steps, averaged
over ranks. All runs used FP32 table and output rows, eight tables of four
million keys, D=128, one feature per table, and SGD. Bag lengths were drawn
uniformly from 1 to the maximum and keys from a power law with exponent
1.05, with seed 1234. Both pooled modes ran the hierarchical forward and
backward. EOS used GIN between hosts. The four GB300 trays formed a single
NCCL LSA team.

In separate W=16 `--kernel_times` runs, the median forward and backward
GPU times in milliseconds were as follows. The timings include hierarchical
communication, requester bag reduction and backward gradient mapping.
The EBC mean normalization is included in the step timings above.

| Hardware | Max bag length | Unpooled fwd / bwd | SUM fwd / bwd | MEAN fwd / bwd |
| --- | ---: | ---: | ---: | ---: |
| EOS | 4 | 0.411 / 0.452 | 0.414 / 0.451 | 0.427 / 0.449 |
| EOS | 1,024 | 0.848 / 0.952 | 0.947 / 0.941 | 0.947 / 0.942 |
| GB300 | 4 | 0.353 / 0.305 | 0.295 / 0.308 | 0.304 / 0.331 |
| GB300 | 1,024 | 0.537 / 0.283 | 0.525 / 0.260 | 0.504 / 0.330 |

Use the launcher above with one process per GPU. For the short SUM case,
pass these arguments to `benchmark_distributed_embedding_collection.py`.
Change `--pooling` for the other modes and set `--local_batch_size 128
--max_seq_len 1024` for long bags. Add `--check` for a separate four-step
comparison against TorchRec's distribution.

```bash
--output_dist hierarchical --pooling sum --num_tables 8 --features_per_table 1 \
--num_embeddings 4000000 --embedding_dim 128 --local_batch_size 8192 --max_seq_len 4 \
--key_dist pow-law --alpha 1.05 --seq_len_dist uniform --use_index_dedup \
--warmup 20 --num_iterations 20 --profile_iterations 0 --seed 1234
```

#### Options

| option | default | meaning |
|---|---|---|
| `--output_dist` | `torchrec` | `torchrec`, `hierarchical` or `auto` (see above) |
| `--capacity` | `measure` | The hierarchical dist's `output_dist_capacity`. An int sets `lookup_keys` and `remote_keys` to that many keys. `measure` counts what the benchmark's own batches need of each, as the dist counts it, before the model is built (`hier_needs` in `benchmark_utils.py`, on a process group made for it and destroyed after). It takes `--capacity_factor` times that, and at least 4096 entries more (`hier_capacities`). A call that does not fit raises at its second wait. |
| `--capacity_factor` | 1.25 | with `--capacity measure`: the capacities over the measured needs |
| `--pipeline` | `none` | `none`: plain loop (forward, then backward, one batch at a time); `sparse_dist`: `TrainPipelineSparseDist`; `prefetch`: `PrefetchTrainPipelineSparseDist`. Under a pipeline the report gives whole iterations, and `--check` runs the checked model under it |
| `--num_tables` | 8 | tables |
| `--features_per_table` | 1 | features sharing each table (keys drawn alike for each) |
| `--num_embeddings` | 4194304 | rows per table (all ranks together, all in HBM) |
| `--embedding_dim` | 128 | |
| `--local_batch_size` | 1024 | samples per GPU |
| `--max_seq_len`, `--seq_len_dist` | 32, `uniform` | keys per sample: `uniform` in [1, max] or `fixed` at max |
| `--key_dist`, `--alpha` | `uniform`, 1.05 | `uniform` or `pow-law` (a power law: a few keys are very common; `--alpha` is its exponent) |
| `--key_range` | `--num_embeddings` | uniform keys are drawn from [0, key_range), pow-law ones from [1, key_range) |
| `--dist_type` | `roundrobin` | which rank owns a key: `roundrobin` (key mod ranks), `hash_roundrobin` (hashed key mod ranks) or `hash_bucket` (the rank that holds the key's global hash bucket, so the owner follows from `--num_embeddings`; see `docs/global_bucket_layout_design.md`) |
| `--emb_dtype`, `--output_dtype` | `fp32` | `fp32`, `bf16` or `fp16` |
| `--pooling` | `none` | `none` for sequence embeddings, `sum` or `mean` for an EmbeddingBagCollection |
| `--use_index_dedup` | off | For pooled embeddings, off selects owner pooling and pooled reduce-scatter. On selects requester-side deduplication and pooling with the row transport selected by `--output_dist`. For sequences, the flag enables TorchRec's index dedup. Hierarchical sequence calls always deduplicate keys. |
| `--optimizer`, `--learning_rate` | `sgd`, 0.01 | `sgd`, `adam`, `exact_adagrad` or `rowwise_adagrad` |
| `--num_iterations`, `--warmup` | 20, 20 | the timed iterations, and the untimed ones right before them (after the first call): the two run back to back, with no sync of the benchmark's between them, and a CUDA event before the first timed iteration and one after the last time them. At least 1 each |
| `--seed` | 1234 | seed of the batches and of the output gradients (different for each rank) |
| `--profile_iterations` | 5 | that many more iterations under `torch.profiler`, for the per-stage kernel times and counts; 0 skips them |
| `--check` | off | Compare four SGD training steps against TorchRec using DEBUG initialization, the same batches and gradients, learning rate 1, and a key range of one eighth of the table. Pooled runs compare the selected mode with the regular owner-pooled sharder and verify the expected collective on every rank. Comparisons allow for reduction order and output precision. The low-precision pooled check uses 0/−1 gradients. Sequence runs compare the hierarchical dist (or the requested `auto` dist) with TorchRec under the same dedup flag and check both hierarchical kernel directions. FP32 sequence outputs must match bit for bit on power-of-two world sizes. Other sequence configurations require an exact first step and allow 1e-2 on later steps. A failure exits with status 1. |
| `--trace` | off | The hierarchical dist's kernel timelines. It needs DynamicEmb built with `DYNAMICEMB_HIER_TRACE=1` (`docs/hier_output_dist.md`, section 4.4), and else stops with `--trace: rebuild with DYNAMICEMB_HIER_TRACE=1`. It keeps the timelines of the last 64 calls of each direction (every timed call at 64 iterations or fewer), and puts every rank's time stamps on rank 0's clock. It reports the traced metrics below (IB, NVLink and their overlap). A traced build traces every output-dist kernel: two memsets per kernel and counters in shared memory; `--trace` adds two clock stamps per input dist. So its times and kernel counts do not compare with an untraced build's. |
| `--trace_out` | none | with `--trace`: save every rank's traced kernels of the timed iterations to this `.npz` file, for offline analysis |
| `--kernel_times` | off | After the timed iterations, as many again under a CUDA-only profiler. It reports every call's output-dist kernel times, with their wait at the start for the other ranks (the hierarchical dist only). |
| `--call_events` | off | Plain loop: CUDA events in every timed call, before and after its input dist's steps and its hierarchical output dist's launches, and between its forward and backward, for the per-call metrics (*Metrics*). Each adds host work to the call, so take the step from runs without it. `--trace` and `--host_stages` turn it on. |
| `--host_stages` | off | Plain loop, to find problems. Per call: the CPU time spent waiting for the GPU, by place in the code (with `--call_events`'s events). |
| `--nic_counters` | off | read every InfiniBand port's counters on each host right before the timed iterations (host work between the warmup and them, while the GPU may still run the warmup's last iteration, whose bytes may then count) and after them (after a device sync), and report what each sent and received |
| `--nvtx` | off | for Nsight Systems: NVTX ranges of each warmup iteration (`warmup i`) and each timed iteration (`iteration i`, with its `forward` and `backward`), and of the stages (`bench::input_dist` and the like); and the warmup and the timed iterations between `cudaProfilerStart` and `cudaProfilerStop`, so that `nsys profile -c cudaProfilerApi --capture-range-end=stop` captures them alone. `cudaProfilerStart` comes before the barrier ahead of the warmup, so a rank whose capture takes seconds to start holds up no iteration. To read a run's numbers in a capture, capture that run: the same options plus `--nvtx`, and compare the capture's step with the run's |
| `--nvtx_ops` | off | with `--nvtx`, also an NVTX range per PyTorch op of the warmup and the timed iterations (`torch.autograd.profiler.emit_nvtx`), the backward's autograd nodes included; their host time, on every rank, is then in the timings, so a capture with it is for reading ops, not for timing |
| `--timed_gc` | `off` | Python's cyclic garbage collector in the warmup and the timed iterations: `off` (one collection before the ranks meet in the barrier ahead of the warmup, then off until the timed iterations end; `timeit` only turns it off) or `on`. A full collection takes about 100 ms on the benchmark's heap and falls at the same call on every rank with the same history; with TorchRec's per-feature output at 1,024 features it fell inside the timed iterations on GB300, and the ranks' collective kernels waited for the rank that paused |
| `--json_out` | none | append the results as one JSON line to this file |

#### Metrics

Times are in ms. A utilization is a % of the link's rate in one direction.
For InfiniBand (IB) that rate is 50 GB/s per NIC (400 Gb/s). For NVLink it is
the ceilings measured with `nvlink_ceiling.cu` (*NVLink ceiling*). JSON field
names are in backticks. The JSON line holds more than these measures.

| metric | JSON field | definition |
|---|---|---|
| step | `iter_ms_mean` | The time on the GPU of the timed iterations over their number, its idle gaps included (where the GPU waits for the host's launches, the step holds that wait): on each rank, from a CUDA event before the first timed iteration to one after the last, on the caller's stream (under a pipeline, the default stream), with the warmup right before and no sync of the benchmark's between them; the mean over ranks (`iter_ms_max`: the most; `iter_ms_per_rank`: each rank's). `iter_ms_host` is rank 0's wall time per timed iteration: from the host's first launch of them (the GPU may then still run the end of the warmup) to a device sync after the last, over their number. With `--call_events`, `fwd_ms_mean` and `bwd_ms_mean` split the plain loop's step into its forward and backward. |
| input-dist segment | `in_seg_ms_mean`, `in_seg_ms_per_call`, `in_seg_steps_ms` | Plain loop, `--call_events`. Four CUDA events on the caller's stream: before `input_dist()`, after it, after the first wait, and after the second wait, when the lookup may start. The segment runs from the first event to the last, idle time from host syncs included. `in_seg_ms_mean` is its mean over calls and ranks, `in_seg_ms_per_call` holds every call, and `in_seg_steps_ms` the three steps. TorchRec's input dist is measured the same way. |
| stages | `stages` | Profiled iterations: per stage of the forward or the backward (`fwd/input_dist`, `fwd/lookup`, `bwd/output_dist`, ...), the GPU ms per iteration of its kernels (`ms`) and their count (`kernels`), the mean over ranks. `fwd/other` holds the kernels outside every stage and every autograd node: the zero the model returns for a loss, and the scalar gradient `backward()` starts from (under a pipeline, also its sum of the losses). `bwd/other` holds those of the backward's other nodes: none in the benchmark's model, whose EC returns one JaggedTensor over all features. `net_ms` is the time of the output dist's kernels that move rows between GPUs: NCCL's, or `fwd_kernel` and `bwd_kernel`. |
| output dist, events | `output_dist_event_ms_median` | Plain loop, `hierarchical`, `--call_events`: CUDA events right before and after the output dist's forward and backward launches, in the timed iterations, with no profiler running; the median over calls of the mean over ranks. They hold the kernel's wait at its start for the other ranks and, when the GPU is idle at the launch, the launch's own CPU time. |
| output-dist kernels | `output_dist_kernel_ms_median` | `--kernel_times`: the GPU ms of every call's forward kernel and backward kernels (the heavy rows' two included) under a CUDA-only profiler, the median over calls. |
| rows per iteration | `traffic_mean`, `traffic_max` | The output dist's rows of the timed iterations, per rank and iteration: the mean or the most over the ranks (`traffic_per_rank` holds each rank's). `hierarchical`: `rows_self`, the rows it asks of itself as owner; `rows_nvlink`, the rows it pulls from its node peers; `rows_served`, the rows other GPUs ask of it as owner; across nodes `rows_ib_out` and `rows_ib_in`, the rows its NIC puts and receives in the forward (the backward moves them the other way), `rows_ib`, the larger of the two, `rows_remote`, the rows of its proxy's stream, and `chunks`, that stream's chunks per call. `torchrec`: the forward's rows to itself, to its node peers and to other nodes (`rows_self`, `rows_nvlink`, `rows_ib`), and from other nodes (`rows_ib_in`). |

**InfiniBand.** A NIC's bytes in a direction are the more of what it sends
and what it receives (rows × row bytes, from the dist's plan).

| metric | JSON field | definition |
|---|---|---|
| IB event basis | `ib_event_basis_calls` | Plain loop, `hierarchical`, `--call_events`: each NIC's bytes over its GPU's output-dist time from the events above; the median over calls of the mean over NICs (`mean`), and of the busiest NIC's bytes over the slowest GPU's time (`bottleneck`). |
| IB in-kernel | `trace[dir]["ib_inkern"]` | `--trace`: the bytes over the kernel's time once every rank has started, `end_us − skew_all`: its time to its exit, less its wait for the latest rank to start. |
| IB windows | `trace[dir]["ib_win_out"]`, `trace[dir]["ib_win_in"]` | `--trace`: the bytes sent, from the first put until all puts are done; and the bytes received, from the earlier of the first landing and the senders' first put until all rows have landed. |
| first IB put | `trace[dir]["first_put"]` | `--trace`: µs from the kernel's start to its first IB put. |
| TorchRec's IB basis | `ib_kernel_basis` (`pxn`) | Profiled iterations, `torchrec`: each NIC's bytes over the node's longest NCCL kernel (`net_ms`). They are counted as NCCL's PXN routing sends them: the NIC of a node on a rail sends that node's rows for the GPUs of that rail on the other nodes. |
| NIC counters | `nic_bytes_per_iter` | `--nic_counters`: the bytes each InfiniBand port of each host sent and received per iteration, from the port counters. |
| node dedup ratio | `traffic_mean` | `hierarchical`: `rows_ib_out / rows_remote`, the rows owners put over IB over the rows asked of owners on other nodes, per iteration. |

**NVLink.** On one node, NVLink use is that of the busiest port, which the
benchmark does not print. Per call and direction, take the rank that
serves the most bytes, `(num_recv − own) × row_bytes`, from `--trace_out`
(the `.npz`'s `records`, whose columns `fields` names). Those are the rows
its node peers pull from it in the forward, or push into it in the
backward. Divide them by its `exited − enter_first`, from its entry barrier
to its exit barrier. Take the median over calls 1 and up, then over runs,
and compare it with the one-port ceiling of `nvlink_ceiling.cu` for that
pattern (SM loads with one GPU sending, SM stores with one GPU receiving).
The large batch's table takes a simpler basis, as every GPU moves about as
much there: the busiest GPU's rows in `traffic_max` over the kernel's time
from `--kernel_times`, which includes its wait at the start, against the
all-to-all ceiling.

**NVLink and IB at the same time** (`--trace`, from the 10 µs timelines of
each kernel; a bin that is partly inside a window counts in proportion):

| metric | JSON field | definition |
|---|---|---|
| `overlap_nv` | `trace[dir]["overlap_nv"]` | The share of a rank's NVLink bytes moved while its IB window is open: from its first put or landing to its last put done or landing. NVLink is the faster link, so this asks whether NVLink's work hides inside IB's time. |
| `overlap_nv_node` | `trace[dir]["overlap_nv_node"]` | the same with the node's IB window (from the first of its GPUs to the last, on rank 0's clock) |
| `overlap_ib` | `trace[dir]["overlap_ib"]` | The share of a rank's IB rows that land while its NVLink moves (from 5% to 95% of its NVLink bytes). NVLink is about 7 times as fast as one NIC, so it cannot cover most of the IB time unless it is slowed down on purpose. And in the backward a row crosses NVLink before it can cross IB. |
| `overlap_ib_node` | `trace[dir]["overlap_ib_node"]` | the same with the node's NVLink spans |

The trace metrics (`trace[dir]`, per direction `fwd` and `bwd`) are taken
per call over the ranks (min, mean, max), then as the median over the
calls.

**Memory**, per rank: the most over the ranks.

| metric | JSON field | definition |
|---|---|---|
| reserved_max | `mem_reserved_max_bytes` | The most that PyTorch's caching allocator reserved during the timed iterations, all told (the batches and their output gradients included: `mem_input_bytes`, `mem_grad_bytes`). |
| windows | `mem_window_bytes` | The window of each hierarchical sharding, summed (its op's `memory()["windows"]`: `docs/hier_output_dist.md`, section 7.1), from `ncclMemAlloc`, outside the allocator. |
| reserved + windows | `mem_total_reserved_bytes` | The two together. |
| device memory in use | `mem_device_used_bytes` | From `cudaMemGetInfo`, after the timed iterations (and at earlier checkpoints): the CUDA context, NCCL's communicators and buffers, the windows, the tables and PyTorch's memory. |

### NVLink ceiling

`nvlink_ceiling.cu` measures NVLink on its own. It is a single
`.cu` file with its build and run lines at the top (`nvcc -O3
-arch=sm_90`). It measures what NVLink gives inside a node with SM loads and
SM stores, at several CTA counts. It runs an all-to-all with all GPUs
sending and receiving at once. It also runs one GPU sending to all
(fan-out: a hot owner's rows read by every peer). And it runs one GPU
receiving from all (fan-in: every peer storing gradient rows into a hot
owner). Its one-GPU figures are the ceilings of a hot owner's port
(*Metrics*, **NVLink**), and its best all-to-all figures those of every GPU
at once (the large batch on one node). On H100 nodes it measured
375.4–375.6 GB/s for one GPU sending (SM loads), and 376.0–376.1 GB/s for
one GPU receiving (SM stores). With every GPU exchanging with every other,
on the node of the large batch's one-node runs, it measured at best
330.3 GB/s with SM loads (32 CTAs) and 352.4 GB/s with SM stores
(`all-to-all in rounds`, 264 CTAs; 345.7 GB/s with stores to every peer at
once). So NVLink moves about 7 times as much per GPU as one NIC (50 GB/s).

The hierarchical dist's output dist needs the plans its own input dist makes,
so this benchmark times it in place (`--kernel_times`, `--trace`).

## Replica sync bandwidth

This benchmark times a complete `DynamicEmbReplicaSync.sync()` on two replicas of
row-wise shards. All replica pairs run concurrently. Each table gets the same
keys and independently generated SGD rows. Both replicas hold every measured
key. Before each call the benchmark writes different values and fresh timestamps
on each replica. After each call it verifies the touched and held counts and
reads back every averaged row.

The timer includes key discovery, packing, NCCL collectives, merging and
writeback. Setup, rank alignment and output checks fall outside the timer.
Effective bandwidth in bytes/s is
`tables × rows × dim × element_size / mean(max_rank_seconds)`. This counts
one useful outgoing embedding payload per GPU per direction. The JSON reports
the slowest rank's duration for each iteration and a payload-only NCCL
all-gather baseline. The benchmark exits nonzero if effective bandwidth is
at or below 80% of the specified **physical one-direction GB/s per GPU**.

### NCCL results on H100 SXM

Both fabrics used the same native batched sync operator. On one node, four
replica pairs used NVLink (NV18, 450 GB/s per GPU per direction). On two
nodes, eight replica pairs used InfiniBand (one 400 Gb/s NDR port per GPU,
50 GB/s per direction). The runs used four warmups and ten measured syncs.
The default staging budget is 256 MiB per GPU. Increasing the budget
permits larger messages.

| Fabric | GPUs | Useful bytes/GPU | Staging MiB | Full sync GB/s | Utilization | Payload-only NCCL GB/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| NVLink | 8 | 6 GiB | 256 | 139.70 | 31.04% | 289.82 |
| NVLink | 8 | 6 GiB | 1536 | 153.61 | 34.13% | 289.87 |
| NVLink | 8 | 6 GiB | 6500 | 158.15 | 35.14% | 291.77 |
| InfiniBand | 16 | 4 GiB | 256 | 36.21 | 72.42% | 49.01 |
| InfiniBand | 16 | 4 GiB | 1536 | 40.45 | 80.90% | 48.97 |

The 1536 MiB InfiniBand run passed the 80% threshold. All three NVLink runs
missed it. For historical context, the direct peer-copy NVLink implementation
at `fdbbd09d` measured 362.46 GB/s with the same 6 GiB workload and 6500 MiB
budget on an eight-H100 node.

Run inside `corelib/dynamicemb` to reproduce the 1536 MiB results.

```bash
torchrun --standalone --nproc-per-node=8 benchmark/benchmark_replica_sync.py \
    --fabric nvlink --peak-gbps 450 --tables 2 --rows 393216 --dim 2048 \
    --staging-mib 1536 --warmup 4 --iterations 10
srun -N2 --ntasks-per-node=8 env LOCAL_WORLD_SIZE=8 \
    NCCL_CROSS_NIC=0 NCCL_NET_PLUGIN=none NCCL_MIN_NCHANNELS=8 \
    NCCL_MAX_NCHANNELS=8 NCCL_BUFFSIZE=8388608 \
    python benchmark/benchmark_replica_sync.py --fabric ib --peak-gbps 50 \
    --tables 2 --rows 2097152 --dim 256 --staging-mib 1536 --warmup 4 --iterations 10
```

For different GPUs or NICs, set `--peak-gbps` to the bandwidth available in
one direction per GPU and account for shared NICs. Check the physical links
with `nvidia-smi topo -m`, `nvidia-smi nvlink -s` and `ibstat`, and the peer
transport with `NCCL_DEBUG=INFO NCCL_DEBUG_SUBSYS=GRAPH,NET,P2P`. The JSON
lists the hostnames and GPU ranks of each replica pair.
