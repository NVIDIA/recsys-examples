# Profiling local inclusive cache training

Start with the [batch dependencies](inclusive_cache.md). Measure a complete
training step before optimizing any single transfer. A shorter Python call
can move the wait to forward or to the next backing read. A longer gather
kernel can include time spent waiting for another kernel.

## TestCaching comparison

The [latest measurements](../benchmark/README.md#test-results) at
`d6276da5` compare DynamicEmb with TorchRec at cache footprint ratios
0.8 and 1.0. They include a separate row mapping control and Nsight
Systems traces. The benchmark requests `INDIRECT` by default. Use
`--value-row-mapping auto` to reproduce the historical PR default below.

### Historical three-revision comparison

Three revisions ran the same [TestCaching workload](../benchmark/README.md#cache-footprint-sizing-testcaching)
on H100 SXM 80 GB with PyTorch 2.11.0a0 (CUDA 13.1). Each optimizer used
the same GPU and CPU affinity across revisions, with eight PyTorch threads.
SGD and Adam ran on separate GPUs local to different NUMA nodes. Each
revision used its defaults for data transfer. A separate control changes
only the PR's row mapping.

- Ten unpooled FP32 D128 tables, each with a capacity of 26,843,545 rows.
  LRU cache sized to 80% of each table's distinct keys over 100 batches.
- Seed 42, power-law exponent 1.05, 1,048,570 positions per batch and
  433,723 unique keys on average. Forward invokes prefetch on demand.
- Each run starts in a fresh process. The first pass populates the cache
  with hit-rate recording enabled. First-pass times omit the cold first
  step and average the remaining 99 steps. The timed pass replays all 100
  batches with recording off. CUDA events measure forward and backward
  with a device synchronization after each step.
- Results are means of three runs in milliseconds per step. The order
  rotates from main, baseline, PR to baseline, PR, main and then PR, main,
  baseline. The range spans the three timed training means. Training
  excludes table construction, evaluation, dense layers and communication.

| Optimizer | Revision | Mapping | First pass | Forward | Backward | Train | Train range | Eval |
|---|---|---|---:|---:|---:|---:|---:|---:|
| SGD | Main `b0345f96` | SLOT | 13.568 | 19.004 | 0.676 | 19.680 | 19.637–19.719 | 3.114 |
| SGD | Baseline `8ad5ef82` | INDIRECT | 6.886 | 5.201 | 0.644 | 5.845 | 5.834–5.853 | 0.872 |
| SGD | PR `c125075e` (default) | SLOT | 4.721 | 6.300 | 0.677 | 6.978 | 6.939–7.025 | 2.957 |
| SGD | PR `c125075e` (explicit) | INDIRECT | 4.711 | 4.006 | 0.696 | 4.703 | 4.677–4.749 | 1.989 |
| Adam | Main `b0345f96` | SLOT | 16.215 | 22.032 | 0.989 | 23.021 | 23.000–23.037 | 3.248 |
| Adam | Baseline `8ad5ef82` | INDIRECT | 10.914 | 8.349 | 0.959 | 9.307 | 9.294–9.331 | 0.961 |
| Adam | PR `c125075e` (default) | SLOT | 5.821 | 12.230 | 0.991 | 13.221 | 13.198–13.237 | 3.074 |
| Adam | PR `c125075e` (explicit) | INDIRECT | 5.439 | 8.190 | 0.993 | 9.183 | 9.174–9.193 | 2.044 |

The fixed-size tables use slot addressing on main and with the PR default
(`AUTO`). The `perf/lookup-bandwidth-h100` baseline always uses indirect
rows. Three additional PR runs per optimizer set
`--value-row-mapping indirect` on the same hardware after the rotating runs. Compare the two
PR rows to isolate the mapping change. Equal mapping across revisions
still leaves differences in placement, exchange and output handling.

With the default configuration, training throughput is 2.82× main for SGD
and 1.74× main for Adam. Compared with the baseline, the default PR takes
19.4% longer for SGD and 42.1% longer for Adam. With independent rows,
the PR reduces training time by 19.5% for SGD and 1.3% for Adam relative
to the baseline. The Adam difference is small across these three runs.

Within the PR, switching to `INDIRECT` saves 2.29 ms in SGD forward and
4.04 ms in Adam forward. Backward changes by at most 0.020 ms.
[Indirect rows](../DynamicEmb_APIs.md#dynamicembtableoptions) cost an
extra 8 bytes of HBM per slot plus 16 bytes per table. Evaluation remains
slower than the baseline with either mapping.

To repeat a case, build and install the corresponding revision, select
one GPU and bind the process to its local CPUs. From `corelib/dynamicemb`,
run the following once per trial. For the explicit PR control, add
`--value-row-mapping indirect`. Use a fresh results file for each case.

```bash
for optimizer in sgd adam; do
    OMP_NUM_THREADS=8 OMP_DYNAMIC=false OMP_PROC_BIND=false OMP_WAIT_POLICY=passive \
        BENCHMARK_RESULTS_FILE="caching-${optimizer}-$(date +%s%N).json" \
        torchrun --standalone --nproc-per-node=1 -m pytest -qs \
        benchmark/benchmark_batched_dynamicemb_tables.py --no-torchrec \
        --num-iterations 100 -k "TestCaching and ${optimizer} and 0.8"
done
```

## Choosing a transfer path

Set these options before constructing tables. Row sizes include optimizer
state. For FP32 D128, SGD transfers 512 bytes per row and Adam transfers
1,536 bytes including both moments.

For a local inclusive cache with host backing, each explicit `prefetch()`
tries CPU gather for misses and background CPU scatter for victims. This
also applies to same-stream prefetch and a queue depth of one. A forward
that queues its own batch uses GPU reads and the existing row-width
heuristic for writes. An explicit batch does not change the next forward's
transfer policy.

| Variable | Default | Effect |
|---|---|---|
| `DYNAMICEMB_PREFETCH_REFILL_STREAM` | On | Explicit host prefetch orders refills on a separate stream. Set `0` to order them on the producer. |
| `DYNAMICEMB_SEQUENCE_PDL` | Off | Set to `1` to request programmatic dependent launch for an eligible inline exchange and early gather. Explicit prefetch leaves gather to forward. |
| `DYNAMICEMB_PDL_COMBINED_WAIT` | `host` | For an inline PDL gather with fresh rows, `host` waits on the initialization event on the CPU. `event` orders the producer with a stream wait. `before` queues that dependency before exchange. Capture uses stream ordering. With PDL enabled, local inclusive tables reject other values at construction. |
| `DYNAMICEMB_HOST_WRITEBACK` | `auto` | Try CPU scatter for explicit prefetch and for inline rows up to 512 bytes. Set `1` to try it for both or `0` for GPU writes. |
| `DYNAMICEMB_BACKGROUND_WRITEBACK` | Explicit prefetch only | Set `1` to use a background worker for both paths or `0` for synchronous CPU scatter. Exporting a persistent backing view disables background writes. |
| `DYNAMICEMB_HOST_READ` | `auto` | Set `gpu` for direct GPU reads or `cpu` to try CPU gathering followed by dense H2D and GPU scatter. |
| `DYNAMICEMB_HOST_PAGE_POLICY` | `system` | `base` requests base pages and `thp` requests transparent huge pages before host memory is touched and registered. Actual coverage depends on Linux. |

**Early gather.** Both schedules initialize fresh cache rows before rejected
rows on the auxiliary stream to preserve RNG order. The default gather runs
on that stream. A PDL gather skips rejected positions, so it only needs the
event recorded after the fresh stores. The producer joins the auxiliary
stream before publishing the batch.

The [auxiliary gather grid](../dynamicemb/lookup/prefetch_executor.py)
depends on how much transfer time can hide the gather. Fresh rows keep
their 264-block limit. The [native PDL gather](../src/dynamic_emb_op.cu)
has a separate 264-block limit. Explicit prefetch leaves the gather to
forward.

For a uniform FP32 sequence with vectorized rows and no fresh rows, estimate
the bytes transferred per output position as
`max(num_reads, num_victims) * value_row_bytes / num_output_rows`.
The two directions can overlap. The estimate includes optimizer state
and counts every victim, even if its write will be skipped. The denominator
counts all input occurrences because each visits the index array. Tensor
shapes and the existing read count suffice without reading a device mask.

| Estimated bytes per output position | GPU writeback | Deferred CPU writeback |
|---|---|---|
| Below 20 | Native grid | Native grid |
| 20 to below 32 | Native grid | 4 blocks per SM |
| 32 to below 160 | 8 blocks per SM | 4 blocks per SM |
| 160 or more | 1 block per 2 SMs | 4 blocks per SM |

The block counts are upper bounds. The native grid follows the regular
gather launch policy. Other layouts keep the limits in the last row.
The deferred path already has a larger grid. In a 12-round FP32 D96
SGD check at 524,280 positions and cache footprint 0.95, keeping four
blocks per SM took 2.425 ms per step. Both eight blocks per SM and
native sizing took 2.455 ms.

The thresholds are empirical H100 settings. In a paired test on the warm
`INDIRECT` tables described above, the two policies alternated order over
four rounds of 100 steps each. Both used preallocated gradients and CUDA
events. The following times are means in ms per training step.

| Optimizer | Cache footprint | Previous cap | New cap | Previous time | New time |
|---|---:|---:|---:|---:|---:|
| Adam | 1.0 | 66 | 1,056 | 6.098 | 5.392 |
| Adam | 0.8 | 66 | 66 | 9.204 | 9.214 |
| SGD | 1.0 | 528 | 528 | 3.184 | 3.189 |
| SGD | 0.8 | 528 | 528 | 4.627 | 4.637 |

The [Adam 1.0 timeline](../benchmark/README.md#per-op-breakdown-dynamicemb-side)
shows why the larger grid helps. In the previous 100-step trace, ready
gather ran for 3.813 ms per step, including 0.881 ms outside exchange.
At `d6276da5` all 1.294 ms of ready gather fit within exchange. The row
exchange kernel itself took 2.947 ms before and 2.946 ms after. Although
the overlap interval shrank, the mean span from the first kernel to the
last fell from 6.450 to 5.563 ms. These profiled spans use separate runs
from the paired CUDA event timings above.

In a separate grid sweep, forcing 1,056 blocks for Adam at 0.8 took
9.406 ms versus 9.208 ms at 66 blocks. Repeating input keys increased
the gather work while keeping the number of transfers nearly constant.
At 1.5 times the original positions, the paired Adam 0.8 time fell from
10.025 to 9.733 ms. At four times the original positions, the paired
SGD 1.0 time fell from 6.230 to 4.480 ms with native grid sizing. These
expanded workloads used two rounds of 100 steps per policy.

**Writeback.** For uniform contiguous rows, CPU scatter needs at least
8 MiB of payload and four PyTorch intra-op threads. The copy stream can
queue up to sixteen 8 MiB chunks ahead of scatter, which uses up to eight
threads. Without background writeback the caller finishes scatter before
returning. With it, the next dependent backing access must join the writer.
Growth and exclusive access also wait for outstanding writes.

**Refill.** The CPU reader requires at least 8 MiB of valid reads, matching
uniform layouts and a row width divisible by 16 bytes. It alternates two
pinned buffers in chunks of 32,768 rows. Its workers use up to 28 physical
cores local to the GPU and allowed by process affinity, independently of
PyTorch's intra-op pool. When no local core is available, the GPU handles
the read. Read and write eligibility are independent. A small writeback
can use the GPU while a large refill uses the CPU, or vice versa.

CUDA graph capture bypasses both CPU transfers. The PDL gather path uses GPU
reads. The [exchange](../dynamicemb/state/exchange.py) selects the reader
and joins prior writes. [Host row I/O](../dynamicemb/state/host_row_io.py)
owns the workers. The [native exchange](../src/dynamic_emb_op.cu) groups
addresses into 4 KiB regions by default. That sort granularity is independent
of the host page policy.

## Measuring latency hidden by prefetch

Record the batch's forward arrival on the consumer stream and the completion
of its metadata and values. The exposed wait is `max(ready - arrival, 0)`.
Separately measure forward arrival to output, and the intersection of
exchange with the union of other batches' compute intervals. Summing kernel
times double-counts overlap. PDL gather can remain in flight during a
dependency wait.

### Prefetch and MLP overlap on H100

The [dense training benchmark](../benchmark/README.md#h100-prefetch-and-mlp-overlap)
compares main (`1c4bbadb`) and this PR with an 80% cache budget, an
unpooled lookup and a BF16 MLP. Both runs call `prefetch()` explicitly.
Depth 0 serializes batches. A direct `forward()` with an empty queue
instead uses the inline exchange policy described above.

![Depth 0 with SGD. Placement precedes cache refill and victim writeback. Forward waits for cache fill.](../benchmark/plots/mlp-prefetch-stages.png)

At depth 2, the application submits two batches before the first forward.
The examples show training for B, cache refill for B+1 and key placement
for B+2. Each row follows a single stream. Brackets identify the batch.

![SGD on H100 by batch and CUDA stream. Speedup over main is 2.60× at depth 0 and 3.56× at depth 2.](../benchmark/plots/mlp-prefetch-sgd.png)

The PR uses separate streams for CPU gather callbacks (S144), H2D and
cache fill (S145), and D2H victim copies (S143). Training (S7) and prefetch
preparation (S13) never share those queues in these traces. Green bands
indicate overlap with MLP kernels. Stream IDs can change between runs.

![Adam on H100 by batch and CUDA stream. Speedup over main is 1.85× at depth 0 and 2.83× at depth 2.](../benchmark/plots/mlp-prefetch-adam.png)

The dashed arrow connects a cache fill to the forward that consumes it.
SGD batch 57 finished refill 3.66 ms before forward. Adam batch 56 finished
2.50 ms early. The gap between the previous dense update and that Adam
forward was 3.54 ms. Part of that gap occurred after the cache was ready.
The trace does not isolate CPU scatter time.

![Three steps at depth 2. Refill finishes 3.66 ms before SGD batch 57 and 2.50 ms before Adam batch 56.](../benchmark/plots/mlp-prefetch-cpu.png)

## Earlier H100 experiments

These are historical experiments on H100 SXM 80 GB. Use the comparisons
within each experiment to choose what to measure on a new workload. They
are sensitive to CPU affinity, cache pressure, optimizer state and overlap
with the rest of the model.

### Continuous training with dense compute

An earlier Adam trace used GPU backing reads, 4 KiB pages and background
8 MiB victim copies. Across the middle 80 of 100 batches the average
exposed wait was 7.397 ms on demand, 2.340 ms at depth one and zero at
depth five. At depth five the average exchange still took 6.080 ms, of
which 3.301 ms overlapped other batches' compute. The wall-clock runs
below include pipeline fill and drain.

The workload had ten FP32 D128 tables, cache footprint ratio 0.8 and
1,048,570 sequence positions per batch. Training included two BF16 dense
layers, their backward and optimizer step, and embedding forward and backward.
Each result averages four timed runs of 500 batches after warmup, replaying
the same 100 batches five times. Depth five submits five prefetches, then
submits another after each embedding backward. The timer includes final GPU
synchronization and background writeback.

**Changing only victim writes.** With Adam and GPU reads on 4 KiB pages,
on-demand training took 12.443 ms/batch with GPU writes, 13.696 ms with
synchronous CPU scatter and 11.648 ms with background scatter. Depth five
took 9.561 ms with GPU writes and 8.465 ms with background scatter.
A synchronous CPU measurement alone would miss the gain from overlap.

**Changing only backing reads.** To compare readers, enable both
`DYNAMICEMB_HOST_WRITEBACK=1` and `DYNAMICEMB_BACKGROUND_WRITEBACK=1`,
then change only `DYNAMICEMB_HOST_READ` between `gpu` and `cpu`.
This separate paired experiment kept
background scatter enabled for both optimizers and alternated readers on
the same GPU and NUMA node for each optimizer. Depth five used the separate
refill stream. Negative changes favor CPU reads. THP denotes a request.

| Optimizer | Pages | Schedule | GPU read ms/batch | CPU read ms/batch | Change |
|---|---|---|---:|---:|---:|
| SGD | 4 KiB | On demand | 7.394 | 7.725 | +4.5% |
| SGD | 4 KiB | Depth 5 | 5.540 | 4.994 | −9.9% |
| SGD | THP | On demand | 7.528 | 7.859 | +4.4% |
| SGD | THP | Depth 5 | 5.593 | 5.248 | −6.2% |
| Adam | 4 KiB | On demand | 11.663 | 13.319 | +14.2% |
| Adam | 4 KiB | Depth 5 | 8.681 | 9.741 | +12.2% |
| Adam | THP | On demand | 11.808 | 13.496 | +14.3% |
| Adam | THP | Depth 5 | 8.741 | 10.324 | +18.1% |

Only SGD at depth five benefited from CPU reads in these pairs. Increasing
the page size alone gave no consistent benefit. To isolate the refill
stream, Adam with GPU reads at depth five on 4 KiB pages took 9.071 ms on
the prefetch stream and 8.681 ms on the separate refill stream.

### Placement without dense compute

The [TestCaching benchmark](../benchmark/README.md#value-row-mapping)
measures embedding work separately. An earlier LRU experiment used the
same table dimensions, sequence length and footprint ratio as above, eight
PyTorch threads and about 433,723 unique keys per batch. Each configuration
ran once, replaying 100 warmed batches with no explicit prefetch. The
reference column records the former local deterministic implementation.
It is no longer a selectable backend.

| Optimizer | Row mapping | Former reference ms/step | Ordered placement ms/step | Ordinary placement ms/step |
|---|---|---:|---:|---:|
| SGD | SLOT | 24.775 | 7.273 | 7.115 |
| SGD | INDIRECT | 22.141 | 4.976 | 4.733 |
| Adam | SLOT | 30.477 | 13.355 | 13.248 |
| Adam | INDIRECT | 26.593 | 9.336 | 9.232 |

Most of the difference was in forward. Repeat small differences across
multiple runs before drawing conclusions about ordering or row locality.

A separate embedding-only test with the same table dimensions, footprint
ratio and eight CPU threads compared GPU writes with synchronous host
scatter. SGD fell from 6.28 to about 4.58 ms/step. Adam rose from 9.40 to
11.20 ms/step. These results motivated the 512-byte automatic write limit.

### What to check when changing the implementation

- **Growth and churn.** Include a cold or growing table and a run with 1%
  new inputs per batch. Steady replay can skip initialization entirely.
  An FP32 in-place prototype reduced kernel count but slowed SGD growth by
  about 5% and Adam with INDIRECT and THP under churn by 7.6–8.3% in two
  trials. The current path creates padded rows.
- **Synchronization.** In 20-batch traces, asynchronous occupancy sampling
  removed two extra stream synchronizations during growth and twenty with
  keyed erase every batch. The placement count event still required one
  wait per batch. Check the count wait separately from transfer volume.
- **Copy concurrency.** Three 64 MiB D2H copies on separate streams
  serialized on the tested H100. H2D, D2H and peer copies did overlap.
  Check direction and device activity in the trace before adding streams.
- **Scheduling regressions.** Pair versions on the same GPU with fixed CPU
  affinity and alternate run order. A Python refactor measured on four
  524,288-row D128 tables with 15% cache and 16 pairs of 80 batches added
  median step times of 1.02 µs (SGD) and 3.90 µs (Adam) on demand, and
  2.45 µs and 6.70 µs at depth five. Kernel, copy and synchronization
  counts were unchanged. Check those counts as well as end-to-end time.
