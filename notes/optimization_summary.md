# Training-path optimization: summary

The tables below cover the earlier series through `96915bc1`. The [December 10 comparison](perf_comparison.md#inclusive-storage-and-cache-placement-versus-baseline-2026-12-10) follows the changes through the current working-tree placement ops and includes SGD and Adam training times and GPU profiles.

Branch `refactor-training-path`, against the baseline (`perf/lookup-bandwidth-h100`, reference only, nothing cherry-picked).
Benchmark: `TestCaching`, cache footprint 0.8, D128 fp32, 10 tables, about 434K unique keys and 162K cache misses per step, host-resident storage, EOS H100.
Details, raw numbers and the failed attempts are in `perf_comparison.md` (sections 2 to 4 and 3.12).

## 1. End to end, step by step

`dyn_train_ms` of the benchmark (ms per training step).

| Step | Commit | What it does | SGD | Adam |
|---|---|---|---|---|
| Start | | the branch before this work | 14.60 | 19.09 |
| Rank the victims once per bucket | `ad5cae8d` | each bucket's evictable slots are ranked once (window of the lowest scores, narrow sort, full sort as fallbacks); the k-th key that finds the bucket full takes the k-th victim, instead of every key scanning 1024 slots | 11.93 | 16.43 |
| Sort the batch by bucket | `aa6b5b60` | the keys of one bucket are together: one victim is ranked for each key, a thread for each key | about 12.0 | about 16.4 |
| A warp for each chunk of keys | `92fe2462` | the 32 keys of a chunk probe a bucket's digests together, once | 10.93 | 15.36 |
| Lookup sorted by bucket | `d7150cb3` | the same warp-per-chunk probe for the cache lookup, when the cache is nearly full | 10.00 | 14.43 |
| Insert chosen by the load factor | `02ef2c34` | sorted insert only when the cache is nearly full (host-tracked), the plain probe otherwise | 9.99 | 14.45 |
| **One kernel for the host traffic** | `751b5bba` | the rows of the misses are read from host storage into their cache slots and the evicted rows written back in one kernel; one list of both directions, ordered by the 512 KiB region of host memory (one CUB sort on the high bits), about 264 warps with 4 rows in flight each | 7.44 | 10.66 |
| No reads of counts the prefetch does not use | `84481bd5` | the storage find no longer compacts the missing keys and reads their count; the evicted keys are checked for presence only when a tier below needs it; the exchange is indexed by miss number | 7.23 | 10.39 |
| No identity compactions | `ea2d051a` | with no admitter and no tier below, "keys to cache" is every miss and "admitted" is "to insert": two of three compactions (and their host reads) are gone | 7.09 | 10.27 |
| Forward output filled during the exchange | `ca0354df` | extra blocks of the exchange kernel copy the output of the keys the cache already had while the link is the limit; the forward gathers only the rest | 6.95 | 10.21 |
| Addresses worked out before the sort | `96915bc1` | the copy kernel reads one address pair for each entry instead of three dependent loads | **6.87** | **10.02** |
| **Baseline** | | | **5.89** | **9.31** |

| | SGD | Adam |
|---|---|---|
| Start to now | 14.60 -> 6.87: **-7.73 ms (-53%)**, 2.1x | 19.09 -> 10.02: **-9.07 ms (-47%)**, 1.9x |
| Now against the baseline | +0.98 ms (+17%) | +0.71 ms (+8%) |

The host traffic step alone is the largest (about 2.5 ms for SGD, 3.9 ms for Adam).

## 2. Where the GPU time went (SGD, GPU ms per iteration, nsys)

| Stage | Start | After the bucket-sorted ranking, insert and lookup | Now (`ca0354df`) |
|---|---|---|---|
| Host traffic (storage <-> cache rows, forward gather of the output) | 7.36 | 7.15 | 4.42 |
| Cache lookup | 1.61 | 0.63 | 0.71 |
| Victim selection and placement | 3.99 | 0.56 | 0.56 |
| Backward and everything else | 1.15 | about 1.2 | 1.05 |
| **Total** | **14.11** | **9.52** | **6.74** |

* Ranking and placing victims: 3.99 -> 0.56 ms (7x). It is now cheaper than the baseline's.
* Lookup: 1.61 -> 0.63 ms; it went up to 0.71 later because the exchange needs one more find (of the evicted keys) and the forward output moved out of it.
* Host traffic: 7.36 -> 4.42 ms, which includes the forward gather (0.33 ms) that now runs inside the exchange kernel.

## 3. The present implementation against the baseline (SGD, GPU ms per iteration)

| Stage | Ours (`ca0354df`) | Baseline | Ours - baseline |
|---|---|---|---|
| Host traffic: exchange kernel (reads of the misses and write-back of the victims, and the cache-hit part of the forward output) | 4.24 | 3.51 + 0.07 (`install_rows_tiled`) | +0.66 |
| Host traffic: staging of the evicted rows, forward gather of the rest | 0.17 | | |
| Cache lookup (`warp_lookup` 0.36, storage find 0.19, find of the evicted keys 0.07, counters 0.05, rows 0.04) | 0.71 | 0.42 | +0.29 |
| Victim selection (`rank_group_victims` 0.36) and placement (`warp_insert_and_evict` 0.19) | 0.56 | 0.97 | -0.41 |
| Backward (reduce 0.29, optimizer update 0.23, gradient fill 0.16) | 0.69 | 0.70 | -0.01 |
| Other (radix sorts and selects, dedup, elementwise) | 0.37 | 0.30 | +0.07 |
| **Total** | **6.74** | **5.97** | **+0.77** |

What the comparison says:

* Everything except the exchange kernel is about equal (2.50 ms against 2.47 ms). The whole GPU gap is the exchange kernel (+0.66 ms) and the lookups (+0.29 ms), offset by a cheaper victim selection.
* The rows the exchange moves and where they lie in host memory are the same in both: 162K written back per step in both, in the same number of 512 KiB regions (checked with a print in the baseline). The baseline gives about 113K reads to its exchange kernel and reads 49K more on a side stream; trying that here (several variants) gained nothing end to end.
* The host is about 0.2 ms behind the GPU per iteration in ours (6.95 ms for 6.74 ms of kernels); the baseline has no such gap.

### 3.1 Side by side on one node (`96915bc1` against the baseline, nsys, SGD)

Both ran at the same time on two GPUs of one node, so each number is a little off, the sizes against each other are not. GPU ms per iteration.

| | Baseline | Ours | Ours - baseline |
|---|---|---|---|
| Exchange kernel | 3.61 | 4.08 | +0.47 |
| Cache lookup | 0.37 (`lookup_cache_and_backing_rows`, one kernel for the cache and the backing table) + 0.05 | 0.36 (`warp_lookup`) + 0.26 (two `table_lookup`) + 0.05 + 0.04 | +0.29 |
| Victim selection and placement | 0.39 + 0.59 | 0.36 + 0.20 | -0.42 |
| Rows staged for the install, rest of the forward output | 0.07 + 0.09 | 0.08 + 0.10 | 0 |
| Backward | 0.69 | 0.69 | 0 |
| Radix sorts | 0.09 (11 kernels) | 0.18 (19 kernels) | +0.09 |
| Other small kernels | about 0.10 | about 0.17 | +0.07 |
| **Total** | **6.09** | **6.62** | **+0.53** |
| **Kernels per iteration** | **48** | **106** | **+58** |

What is left, by size: the exchange kernel (+0.47, not explained by anything tried); the lookup (+0.29: the baseline probes the cache and the backing table in one kernel, so the keys are read once and the two probes overlap, ours are two passes one after the other); the number of kernels (106 against 48: the host is about 0.2 ms behind the GPU, and the sorted lookup and the sorted insert sort the batch each once, the insert could use the sort of the lookup).

## 4. Tried and not kept

Host reads on a side stream (alone, and with the grid of the copy limited), reading the first 24 MiB of the misses on a side stream while the cache reserves slots (sorted or not, 6 to 48 MiB), `ld.global.cg` for the loads, other region sizes (128 KiB to 32 MiB), 2 or 8 rows in flight, other numbers of warps (33 to 264 blocks), lazy reads and four other rankings in the victim kernel (3.11 of `perf_comparison.md`).

After the side-by-side of 3.1 (SGD `dyn_train_ms`, on one node, `96915bc1`), also not kept:

* The storage find on a second stream beside the cache lookup (they are each bound by latency, but they did not overlap): 6.79 serial, 6.81 in parallel; Adam 9.97 and 9.96.
* A lookup with a warp for each key and no sort (a warp reads the 1024 digests of the key's bucket at once; the batch is not sorted, so no sort, selects or pack): correct (the lookup, ranking, refusal and table tests pass with it) but slower, 7.14 against 6.85 ms, Adam 10.30 against 9.99. It reads 1 KB of digests for every key (434 MB for the batch), more than the sorted lookup does, which reads a bucket's digests once for up to 32 keys.

What the baseline's lookup does that ours does not (`lookup_cache_and_backing_rows`, read from its source, not measured one by one):

* One kernel with two roles: of every nine blocks, eight probe the cache and one probes the backing table, so the two probes overlap inside the kernel (a second stream did not give that here).
* The cache probe is cooperative, eight threads for a key, each reading a part of the bucket's digests.
* A bucket the cache knows to be full (`sizes[bucket] == 1024`) is probed without looking for a free slot; the digests are read two `uint4` (32 digests) at a time and the candidates taken from a bit mask.
* With the table gate held, the score of a hit is written without taking the slot's lock (we lock, update and unlock every hit).
* The pin of a hit is counted in the same kernel (ours: `update_counter_with_layout_kernel`, 3 launches, 0.05 ms).
* The probe of the overflow area is skipped when it is empty.

Why the gains on the GPU did not show end to end (arithmetic on the numbers above, not a new measurement):

* The exchange kernel is 0.47 ms longer than the baseline's because the baseline gives it 113K reads and reads 49K more on a side stream; ours has 162K. Taking the 49K out of ours (the prefix read) shortened the kernel by 0.23 ms, but the end to end did not change.
* The host is about 0.2 ms behind the GPU in ours (6.95 ms of wall time for 6.74 ms of kernels). Ours has 4 device-to-host copies (the number of unique keys, of misses, of new keys, of evicted keys) and 106 kernels per iteration; the baseline has 1 copy and 48 kernels, because it keeps the counts on the device. Each copy leaves the GPU idle until the host has launched what follows, and every kernel a change adds costs host time. So what is gained on the GPU is lost on the host, which is what the prefix read, the second stream and the warp lookup showed.
* The way to get both is the baseline's: counts that stay on the device (fixed-size buffers and a device-side count in place of the four reads), which is a change of the interfaces of the dedup, the compaction, the initializer and the insert into storage, not a small one.

Where the GPU idle time of ours comes from (nsys, same trace as 3.1, and a steady-state timing of the host side, SGD):

* Per iteration the GPU idles 0.61 ms in ours against 0.09 ms in the baseline: the span of an iteration is 7.28 ms against 6.24 ms, of which the kernels are 6.68 against 6.16 and the idle time 0.61 against 0.09. Half of the 1.04 ms gap is idle time.
* The idle time is at the places the host has done a read of a count and then has to run a stretch of Python and launches before the next kernel: 117 us between the dedup and the first kernel of the sorted lookup, 198 us right after the four device-to-host copies (63, 50, 45 and 40 us), about 140 us between back-to-back small torch ops (`where`, `~`, `&`), about 60 us inside the three CUB sorts. The baseline has one copy and 48 kernels.
* The host is not the limit as a whole: the prefetch takes about 1.9 ms of host time (median) out of a 6.8 ms iteration. The pure host stretches that sit right after a sync are, in median us: `DynamicEmbCache.lookup` 85 (the sort's allocations and CUB size queries), `_exchange_with_storage` 99, `_insert_into_storage` 55, `_initialize_rows` 37, `expand_if_need` 36 (Python, done every time), `_find_keys` 27. Trimming them is worth about 0.15 to 0.2 ms; more than that needs the syncs themselves gone (counts that stay on the device).
* A cProfile of the whole run showed `increment_counter` at 173 us a call: that was the first call (95 ms once, for the lazy load of the module); in the steady state it is 8 us.

## 5. Open

* The exchange kernel and the lookups are the remaining gap; a side-by-side kernel list of the baseline and ours on one node is the next step.
* Two correctness items found in review are not in the numbers above and still to be committed: the new keys must go into storage after the exchange has read the rows of the keys already there (storage can evict a key of the batch), and the sorted evictor has to scan a bucket when its ranked list has no victim left.
* The numbers of section 1 for `96915bc1` are from the benchmark; the profile of section 2 and 3 is of `ca0354df`.
