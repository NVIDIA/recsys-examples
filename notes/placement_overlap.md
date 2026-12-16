# Overlapping inclusive placement with backing reads

On EOS H100, moving backing reads to a second CUDA stream increased steady training time by 0.520 ms/step for SGD and 0.862 ms/step for Adam. The working implementation was restored to `edf478b8`. This note records the experiment and the dependencies to settle before changing the schedule again.

## What the experiment changed

1. After `compact_placement` checked for cache refusal, the producer gathered the cache-miss descriptors. A cached CUDA stream per device took the read direction when the backing buffers were host-resident, the storage and cache row layouts matched, and at least one cache miss had a backing value to read.
2. The producer snapshotted the evicted cache values, including optimizer state. On the read stream, `exchange_rows` prepared and sorted the backing addresses. Its native `snapshot_stream` argument placed an event wait immediately before the kernel that overwrote the cache slots. This allowed address preparation during the snapshot while preserving the victim values.
3. While reads were in flight, the producer processed retained victims, initialized fresh rows in a temporary buffer, and gathered cache-only hits that storage had readmitted (`backfill`) under `cache.value_gate`. For eligible sequence outputs it issued a standalone gather of the original cache hits, then looked up the victim writeback addresses and issued the write direction of the exchange.
4. The producer joined the read stream before overwriting recycled backing rows or releasing the table access gate. Newly initialized and readmitted values still went to backing storage. The change tested scheduling with the existing value semantics.

The staged experiment passed 111 GPU tests, including a test that delayed the victim snapshot and checked both the old victim value and the newly filled cache slot.

## End-to-end measurements

EOS H100 80 GB, `TestCaching`, 10 FP32 tables, D128, sequence output, cache footprint ratio 0.8, about 434K unique keys per step. The reference is the branch immediately before this experiment (`edf478b8`). Runs used the same GPU and workload in reference / split / split / reference order. Each cell is the average of two runs in ms/step. First-pass results cover steps 1–99 to exclude one-time startup at step 0. Steady results cover all 100 measured training steps.

| Optimizer | Schedule | First-pass train | Steady forward | Steady backward | Steady train |
|---|---|---:|---:|---:|---:|
| SGD | Reference | 8.162 | 3.903 | 0.696 | 4.600 |
| SGD | Split streams | 8.281 | 4.414 | 0.705 | 5.120 (+11.3%) |
| Adam | Reference | 11.528 | 8.379 | 0.988 | 9.366 |
| Adam | Split streams | 11.553 | 9.237 | 0.991 | 10.228 (+9.2%) |

## Where the time went

The following Nsight Systems medians cover 100 steady training steps on the benchmark GPU. Start and finish times are relative to the return of `compact_placement`. Each step read about 162.6K backing rows. All 100 steps had zero rows to initialize or backfill.

| SGD timing (ms) | Reference | Split streams |
|---|---:|---:|
| Start of backing-read kernel | 0.371 | 0.292 |
| Backing-read kernel duration | 2.234 | 2.221 |
| Start of victim D2H payload | 0.454 | 1.089 |
| Overlap of backing-read kernel with victim D2H payload | 1.910 | 1.380 |
| End of victim D2H payload | 2.449 | 2.968 |

In the reference, extra blocks of the exchange kernel gathered cache-hit outputs while the copy engine transferred victims. The split schedule put the hit gather ahead of victim address lookup on the producer. The D2H stream waited for both. Moving the read forward by 0.079 ms delayed the start of D2H by 0.635 ms. A second H100 trace also showed the read and D2H streams coinciding on 4 of 100 steps because both came from the CUDA stream pool. Those four steps had zero payload overlap.

Adam used GPU kernels for both directions. The reference combined reads, writes and hit output in one exchange that finished at 7.064 ms after compaction. The split read finished at 7.577 ms and the write finished at 8.114 ms, despite 6.058 ms of overlap between the read kernel and GPU work in the write exchange. The trace establishes the longer critical path. It does not isolate a hardware bottleneck.

In a separate control on one warmed model, we kept the split backing read and moved hit output back into the write exchange. Mean steady training times across two runs were 4.735 / 5.274 / 4.944 ms for SGD and 9.368 / 10.178 / 9.875 ms for Adam (reference / staged experiment / control). Changing the hit-output schedule and kernel recovered 61% of the SGD regression and 37% of the Adam regression. Both controls remained slower than the reference.

EOS artifacts are under `/lustre/fsw/coreai_devtech_all/jiashuy/placement-overlap-20261216a`. The `out/` directory contains the run logs, unprofiled timing summaries, work counts and traces. The `diag/` directory contains the independent SGD timeline and warmed-model controls.

## Dependencies to settle before the next implementation

| Work | Earliest safe point or required ordering |
|---|---|
| Save victim values, including optimizer state | Once placement identifies victim slots. Finish before overwriting those cache slots. |
| Read backing into cache | Addresses can be prepared once miss slots and backing rows are known. The destination write needs the victim snapshot. |
| Write victims to backing | Start once the victim values and surviving backing row addresses are ready. Cache-hit output has no data dependency on this transfer. |
| Produce forward output | Existing cache hits already have values. Storage hits that missed cache need the fill. Fresh rows need initialization. |
| Backfill a readmitted cache hit | Read the trained cache value after preceding optimizer updates. The current forward already has its cache slot. |
| Write new owners of recycled backing rows | Complete reads of the previous values before overwriting those rows. Join outstanding work before releasing the table gate. |

First draw separate steady-state schedules for SGD host writeback and Adam GPU writeback. Mark the work that actually occurs on first-pass batches, including retained victims, initialization and backfill. Use the end of forward and completion of victim writeback to judge the schedule.

Two value-traffic changes remain separate decisions. Deferring backing writes for cache-resident keys requires defined behavior for eviction, readmission, flush, bare cache reset and direct `module.tables` reads. Initializing directly in a cache slot requires its old victim snapshot to finish and must preserve per-table initialization, RNG and optimizer-state layout. Choose stream ownership and any SM budget after those dependencies and the measured work per batch are clear.
