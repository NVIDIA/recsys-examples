# Training-path performance: ours vs baseline

[Current storage placement versus the project baseline (573bf5b6)](#storage-placement-versus-project-baseline-on-eos-573bf5b6)

[Three storage placement outputs and optional victim retention](#three-storage-placement-outputs-and-optional-victim-retention)

[Latest SGD and Adam measurements for fused storage and cache placement](#latest-fused-placement-versus-baseline-on-eos-38a6696e)

[Storage eviction inside storage lookup/admit/insert, compared with 38a6696e](#storage-eviction-inside-storage-lookupadmitinsert)

"Baseline" is the reference implementation we port ideas from (not cherry-picked). "Ours" is the `refactor-training-path` branch.

The original SGD tables use `T10_totalB1048570_D128_sgd_caching_cap=26843545_cfr=0.8` on an EOS H100 and average 100 profiled iterations (Nsight Systems). Later sections give the configuration for each experiment. All values are GPU kernel time per iteration in ms unless stated.

Raw data: `out2/kern_{ours,bw,step1}_sgd_cuda_gpu_kern_sum.csv` and `out2/nvtx_*` under the EOS run root.

## 1. Ours vs baseline (before any optimization step)

### 1.1 By stage

| Stage | Ours | Baseline | Gap (ours - baseline) |
|---|---|---|---|
| Value movement (storage <-> cache rows) | 7.36 | 3.59 | +3.77 |
| Cache lookup | 1.61 | 0.42 | +1.19 |
| Victim selection + placement | 3.99 | 0.97 | +3.02 |
| Storage index insert (`table_insert_kernel`) | 0.09 | 0.00 | +0.09 |
| Backward (reduce, optimizer update, fill, pack/unpack) | 0.69 | 0.70 | -0.01 |
| Other (dedup, radix sort, select, counters, unlock, ...) | 0.37 | 0.30 | +0.07 |
| **Total GPU time** | **14.11** | **5.97** | **+8.14** |

### 1.2 Kernel mapping

| Stage | Ours | Baseline |
|---|---|---|
| Value movement | `store_to_flat_table_kernel_vec4<2>` + `load_from_flat_table_kernel_vec4<2>` + `load_from_flat_table_kernel_vec4<1>` | `exchange_ordered_rows<32,true>` + `install_rows_tiled<32>` + `stage_cache_misses_kernel` |
| Cache lookup | 3 `table_lookup_kernel` instantiations | `lookup_cache_and_backing_rows` + `table_lookup_kernel` |
| Victim selection + placement | `table_insert_and_evict_kernel` | `rank_cache_victims` + `place_cache_with_reads` |

### 1.3 Per-kernel detail

| Kernel | Ours | Baseline |
|---|---|---|
| `store_to_flat_table_kernel_vec4<2>` | 4.25 | n/a |
| `load_from_flat_table_kernel_vec4<2>` | 2.78 | n/a |
| `load_from_flat_table_kernel_vec4<1>` | 0.33 | n/a |
| `exchange_ordered_rows<32,true>` | n/a | 3.51 |
| `install_rows_tiled<32>` | n/a | 0.07 |
| `table_lookup_kernel` (cache lookup, largest) | 1.35 | 0.05 (all instances) |
| `table_lookup_kernel` (other two) | 0.27 | n/a |
| `lookup_cache_and_backing_rows` | n/a | 0.37 |
| `table_insert_and_evict_kernel` | 3.99 | n/a |
| `rank_cache_victims` | n/a | 0.39 |
| `place_cache_with_reads` | n/a | 0.58 |
| `table_insert_kernel` | 0.09 | n/a |
| `multi_to_one_reduce_kernel1_vec4` | 0.27 | 0.27 |
| `update4_with_index_flat_table_kernel` (SGD) | 0.23 | 0.23 |
| `FillFunctor` (at::native) | 0.16 | 0.16 |
| `finish_cache_sequence` | n/a | 0.09 |
| `segmented_unique_core` | 0.03 | 0.03 |

### 1.4 Takeaways

- Total gap is 8.14 ms. Value movement (+3.77) and victim selection + placement (+3.02) are the two largest items, about 83% of it.
- Cache lookup is third (+1.19): we run 3 separate lookups, baseline fuses them.
- Backward and dedup cost the same on both sides.

## 2. Step 1: per-bucket ranked victim selection

Change: in cache insert-and-evict, rank each bucket's evictable slots once (`rank_bucket_victims`, one block per bucket, keeps the 32 oldest) and let the k-th inserting key that finds a bucket full take the k-th oldest victim (`RankedBucketEvictor`). Falls back to the plain scan when the list is used up or the victim changed. Enabled when the bucket has 1024 slots, one score word, a pin counter, at least 4096 inserts and at least 4 inserts per bucket on average.

Files: `src/table_operation/ranked_victims.cuh` (new), `kernels.cuh`, `insert_and_evict.cu`, `test/unit_tests/test_ranked_cache_victims.py` (new), `test/unit_test.sh`.

### 2.1 End-to-end benchmark (`dyn_train_ms`, Caching, cfr 0.8)

| Optimizer | Before | After | Change |
|---|---|---|---|
| SGD | 14.60 | 12.68 | -1.92 ms (~13%) |
| Adam | 19.09 | 17.18 | -1.91 ms (~10%) |

`TestGpu` was unchanged.

### 2.2 GPU kernel time per iteration (SGD)

| Item | Before | After | Baseline |
|---|---|---|---|
| `table_insert_and_evict_kernel` | 3.99 | 1.15 | n/a |
| `rank_bucket_victims` (ours) / `rank_cache_victims` (baseline) | n/a | 0.95 | 0.39 |
| `place_cache_with_reads` | n/a | n/a | 0.58 |
| **Victim selection + placement** | **3.99** | **2.09** | **0.97** |
| Total GPU time per iteration | 14.11 | 12.22 | 5.97 |

### 2.3 Stage table after step 1

| Stage | Ours (step 1) | Baseline | Gap |
|---|---|---|---|
| Value movement | 7.37 | 3.59 | +3.78 |
| Cache lookup | 1.61 | 0.42 | +1.20 |
| Victim selection + placement | 2.09 | 0.97 | +1.12 |
| Storage index insert | 0.09 | 0.00 | +0.09 |
| Backward | 0.69 | 0.70 | -0.01 |
| Other | 0.37 | 0.30 | +0.07 |
| **Total GPU time** | **12.22** | **5.97** | **+6.25** |

### 2.4 Verification

Passed on EOS: new `test_ranked_cache_victims` (2), `test_cache_refused_insert` (3), `test_pin_counter_concurrency` (2), `test_lru_lfu` (36), `test_table_operation` (591). The full `fwd_bwd` and `load_dump` groups were not run.

### 2.5 Notes

- The first version copied the baseline's enable threshold (at least 16 inserts per bucket), which never triggers in this benchmark; it is now 4, unmeasured, a conservative starting point.
- Earlier messages quoted `table_insert_and_evict_kernel` as 3.83 -> 1.13 ms; this document also counts the 2-4 instances of another template variant (3.99 -> 1.15 ms).

### 2.6 Cheaper ranking (the committed version)

The version above sorted all 1024 scores of every bucket as 64-bit keys. The committed version (`ad5cae8d`) ranks each bucket in three ways, cheapest first: a window of the lowest scores sorted by one warp; the run of bits in which the bucket's scores differ, sorted as a 32-bit key; the full 64-bit sort. It is the baseline's ranking, re-written for readability.

| Ranking | `rank_bucket_victims` (ms/iter) | Total GPU (ms/iter) | `dyn_train_ms` SGD | `dyn_train_ms` Adam |
|---|---|---|---|---|
| Full 64-bit sort (2.2 above) | 0.95 | 12.22 | 12.68 | 17.18 |
| + window of the lowest scores | 0.71 | 11.97 | 12.03 | 16.48 |
| + varying-bits sort (committed) | 0.36 | 11.61 | 11.93 | 16.43 |
| Baseline | 0.39 | 5.97 | n/a | n/a |

The ranking alone now matches the baseline. The insert kernel is the remaining gap in victim selection: 1.09 ms against the baseline's `place_cache_with_reads` at 0.58 ms. All tests listed in 2.4 pass with this version. The window alone gives a smaller gain than the baseline's second level, so the bit narrowing is where most of the ranking cost went.

## 3. Sorting the batch by bucket (3.1-3.5 in `aa6b5b60`, 3.6 in `92fe2462`, lookup 3.9 in `d7150cb3`)

Sections 3.1 to 3.5 are the first version of this change, one thread for each key taken in bucket order (the switch value `sorted_thread`), committed as `aa6b5b60`. 3.6 is the current one (`92fe2462`), one warp for each chunk of up to 32 keys of a bucket (`sorted`), which is the one to read.

Change: before ranking, pack each key as `(bucket << index_bits) | i` (the home bucket in the table of all tables already stands for the table id and the bucket), radix-sort the words by their bucket bits, and select the start of each run of equal bucket. The run length is the number of keys the batch has for a bucket, which is the most victims it can need. `rank_group_victims` then ranks only the buckets that have a run, one victim per key (at most 1024), and the insert kernel runs over the sorted words and takes the next victim from the bucket's list. There is no scan to fall back to: a victim that changed is skipped, and no victim left is `Busy`, as for a bucket whose slots are all pinned.

Files: `bucket_sorted_evict.cuh` (new), `ranked_victims.cuh` (ranking up to 1024 victims, `SortedRankedEvictor`), `kernels.cuh` (`place_key`, `store_placed`, `store_evicted` extracted from `insert_and_evict_body`; the kernel can take its keys in a given order), `insert_and_evict.cu`. A temporary switch `DYNAMICEMB_CACHE_EVICT_IMPL` (`scan`, `ranked`, `sorted`) selects the implementation for comparison and is to be removed.

### 3.1 Break down of one eviction (benchmark configuration)

About 160k inserts into about 15.3k buckets, one steady-state iteration from the nsys trace.

| Step | Kernel | Time (us) | Grid |
|---|---|---|---|
| 1 | `pack_keys_by_bucket` | 3.3 | 636 |
| 2 | radix sort: histogram | 2.7 | 1188 |
| 3 | radix sort: prefix sum | 1.4 | 2 |
| 4 | radix sort: onesweep, pass 1 | 8.9 | 29 |
| 5 | radix sort: onesweep, pass 2 | 8.0 | 29 |
| 6 | select run starts: init | 1.0 | 1 |
| 7 | select run starts: `DeviceSelect` | 4.9 | 39 |
| 8 | `describe_runs` | 1.8 | 60 |
| 9 | `rank_group_victims` | **426.5** | 15,296 |
| 10 | `table_insert_and_evict_kernel` | **1081.3** | 636 |
| | Sum of the kernels | 1539.8 | |
| | Pack start to insert end (with gaps) | 1582.9 | |

Steps 1 to 8 (packing, sorting, selecting the runs) take about 32 us, 2% of the total.

### 3.2 Against the committed version (SGD, ms/iter, average of 100 iterations)

| Part | Committed (ranked) | Sorted |
|---|---|---|
| Ranking kernel | 0.358 | 0.363 |
| Insert kernel | 1.090 | 1.042 |
| New kernels for the sort | n/a | under 0.04 |
| Total GPU time | 11.61 | 11.57 |
| `dyn_train_ms` SGD / Adam | 11.93 / 16.43 | 11.98 / 16.43 |

All tests of 2.4 pass with `sorted` and with `ranked` selected (new test 4, `test_cache_refused_insert` 3, `test_pin_counter_concurrency` 2, `test_lru_lfu` 36, `test_table_operation` 591), measured before the rebase onto `origin/main`.

### 3.3 Reading

- In this benchmark Sorted is level with the committed version. Nearly every bucket has keys (about 10 per bucket), so there is no bucket to skip, and ranking about 10 victims instead of 32 does not make the ranking cheaper: its cost is reading the 1024 slots and the sort, not the number kept. Taking the keys in bucket order saves 0.05 ms in the insert kernel.
- The cost of sorting is negligible, so Sorted does not lose here either. The gain is where the committed version cannot help: a larger cache or a smaller batch (few keys per bucket), where the committed version does not apply (it needs at least 4 inserts per bucket), and a batch with many keys per bucket, where its list of 32 victims runs out and the keys scan. See 3.4.
- Not known: what takes the time inside the ranking and the insert kernel (no ncu data). An earlier attempt at one block per bucket doing both ranking and insertion (about 6.3 ms) was much slower, because a block has about 10 keys for 256 threads and each key scans its bucket on its own; it was dropped.

### 3.4 Cache size and batch size (micro-benchmark)

GPU time of one `insert_and_evict` call (the sum of its kernels, from the profiler) for n new keys into a full cache of B buckets, so that every key evicts one. Median of 20 calls; DIM 8, one table. "Scan" is the original kernel, "Ranked" the committed version, "Sorted" the staged one. Ranked applies from 4 inserts per bucket and 4096 inserts; below that it is the scan. The committed tree and the staged tree's `ranked` mode agree within noise (for example 0.664 and 0.665 ms at B = 4096, n = 16384), so the refactor costs nothing.

| B (buckets) | n (keys) | Inserts per bucket | Scan (ms) | Ranked (ms) | Sorted (ms) | Sorted against Ranked |
|---|---|---|---|---|---|---|
| 4096 | 1024 | 0.25 | 0.742 | 0.750 (scan) | **0.538** | -28% |
| 4096 | 4096 | 1 | 0.927 | 0.920 (scan) | **0.647** | -30% |
| 4096 | 16384 | 4 | 1.330 | 0.665 | 0.683 | +3% |
| 4096 | 65536 | 16 | 2.400 | 0.674 | 0.636 | -6% |
| 4096 | 262144 | 64 | 6.979 | 4.293 | **1.359** | **-68%** |
| 16384 | 1024 | 0.06 | 0.768 | 0.766 (scan) | **0.545** | -29% |
| 16384 | 4096 | 0.25 | 0.849 | 0.847 (scan) | **0.643** | -24% |
| 16384 | 16384 | 1 | 1.045 | 1.054 (scan) | **0.753** | -29% |
| 16384 | 65536 | 4 | 1.584 | 0.889 | 0.922 | +4% |
| 16384 | 262144 | 16 | 4.531 | 1.588 | 1.529 | -4% |
| 65536 | 1024 | 0.02 | 0.756 | 0.750 (scan) | **0.558** | -26% |
| 65536 | 4096 | 0.06 | 0.830 | 0.819 (scan) | **0.667** | -19% |
| 65536 | 16384 | 0.25 | 0.937 | 0.938 (scan) | **0.815** | -13% |
| 65536 | 65536 | 1 | 1.542 | 1.553 (scan) | **1.185** | -24% |
| 65536 | 262144 | 4 | 4.966 | 2.153 | 2.194 | +2% |

Reading:

- Where Ranked does not apply (under 4 inserts per bucket) it is the scan, and Sorted is 13% to 30% faster. This is the case of a larger cache or a smaller batch.
- Where each bucket has many keys (64 per bucket at B = 4096), the 32 victims of Ranked run out and the other keys fall back to the scan; Sorted ranks one victim per key and is 3.2 times faster (1.36 against 4.29 ms).
- From 4 to 16 inserts per bucket, the range of the benchmark of 3.2, the two are level (within 6%), as in 3.2.
- Sorted is not slower than Ranked outside noise anywhere in the table, so it could replace it; Ranked and the switch would then go.
- Every call has a floor of about 0.5 ms of GPU time with these three implementations (n = 1024 takes 0.54 to 0.77 ms whatever the cache size). It is not a fixed cost of the call: the one-warp version of 3.6 takes 0.06 ms for the same call, so the floor is the serial chain of one thread probing its bucket and taking its victim. An earlier version of this document said the floor was not the eviction kernels; that was wrong.
- Limits: every key is a miss and evicts; B up to 65536 (262144 buckets, whose table is twice as large, was not run); DIM 8; one table; the sum of kernel times, not the wall time (the wall time, also recorded, is about 0.08 ms longer throughout).

### 3.5 Where the insert kernel spends its time (ncu)

`table_insert_and_evict_kernel` in the sorted path, benchmark shape (160k keys, 16384 buckets), 1.22 ms under ncu.

| Part | Share of warp stall samples | Share of warp instructions |
|---|---|---|
| Digest probe (`probe` and its compare helpers, `types.cuh`) | 84.9% | 91.9% |
| Lock, pin check, writes (`kernels.cuh`) | 4.1% | 3.0% |
| Taking a victim (`ranked_victims.cuh`) | 3.7% | 0.9% |

Memory is idle (DRAM 3%, L2 6%, L1 5% of peak); the kernel is bound by instructions: 88,000 warp instructions per warp, with 4.2 of 32 threads active on average (each thread probes its own key, with its own loop and branches), 35% achieved occupancy (60 registers per thread), 1.18 waves. The hottest lines are the digest compare (`__vcmpeq4`, 21.6% of the stalls and 19.9% of the instructions) and the match index (`__ffs`, 15.8% and 13.7%) of the probe. The report is `evict.ncu-rep` (source lines included).

### 3.6 One warp for each chunk of keys (current, `92fe2462`)

Change: the keys of a bucket are cut into chunks of at most 32 (a chunk starts at a run start or 32 keys after the previous chunk start in the run; one `DeviceSelect` marks them) and a warp takes a chunk. When the bucket is full (`bucket_sizes == 1024`, so a key that is not found has no free slot and goes to eviction) the warp reads the 1024 digests of the bucket into its registers, two `uint4` for each lane, and for each of its keys compares the digest with its own 32 and reads the keys of the slots that agree; a key found is locked in its slot (Assign), the others go to eviction. For a bucket with free slots each lane probes with `insert_probe` as before. The lock, the victim, the overflow and the outputs are still `place_key`, one lane for each key; the eviction records are compacted with one atomic for the warp. Chunks of one bucket run in different warps, so a bucket with many keys does not make one warp loop. Files: `bucket_sorted_evict.cuh` (`find_keys_in_full_bucket`, `warp_insert_and_evict`, `StartsChunk`), `kernels.cuh` (`place_key` takes a probe outcome), `insert_and_evict.cu`.

#### End to end (`TestCaching`, cfr 0.8, `dyn_train_ms`)

| | SGD | Adam |
|---|---|---|
| Committed (ranked) | 12.00 | 16.45 |
| One warp for each chunk (`92fe2462`) | **10.93** | **15.36** |
| Change | -1.07 ms (-8.9%) | -1.09 ms (-6.6%) |

#### GPU time per iteration (nsys, SGD, ms)

| Part | Committed | One warp per chunk |
|---|---|---|
| Ranking (`rank_bucket_victims` / `rank_group_victims`) | 0.358 | 0.363 |
| Insert kernel (`table_insert_and_evict_kernel` / `warp_insert_and_evict`) | 1.090 | **0.191** |
| Sort and selects of the sorted batch | n/a | about 0.03 |
| `store_to_flat_table_kernel_vec4` | 4.240 | 4.004 |
| Total GPU time | 11.61 | 10.49 |

The insert kernel is 0.19 ms, and victim selection plus placement is 0.55 ms in all, against the baseline's 0.39 + 0.58 = 0.97 ms (whose placement also reads rows, so the two are not the same work). The ranking is now the larger half. `store_to_flat_table_kernel_vec4` is 0.24 ms shorter as well; I do not know why (a guess is that the eviction records come out in bucket order, but the first version, which also takes the keys in bucket order, did not show it).

#### Cache size and batch size (micro-benchmark, GPU ms of one `insert_and_evict`)

Same set-up as 3.4. "Thread" is the first version (3.1 to 3.5), "Warp" the current one.

| B (buckets) | n (keys) | Inserts per bucket | Scan | Ranked | Thread | **Warp** | Warp against Ranked |
|---|---|---|---|---|---|---|---|
| 4096 | 1024 | 0.25 | 0.748 | 0.746 | 0.541 | **0.066** | 11x |
| 4096 | 4096 | 1 | 0.927 | 0.931 | 0.641 | **0.144** | 6.5x |
| 4096 | 16384 | 4 | 1.317 | 0.678 | 0.683 | **0.204** | 3.3x |
| 4096 | 65536 | 16 | 2.393 | 0.673 | 0.645 | **0.195** | 3.5x |
| 4096 | 262144 | 64 | 6.983 | 4.275 | 1.362 | **0.427** | 10x |
| 16384 | 1024 | 0.06 | 0.766 | 0.768 | 0.543 | **0.057** | 13x |
| 16384 | 4096 | 0.25 | 0.849 | 0.845 | 0.635 | **0.119** | 7.1x |
| 16384 | 16384 | 1 | 1.044 | 1.045 | 0.783 | **0.329** | 3.2x |
| 16384 | 65536 | 4 | 1.587 | 1.019 | 1.047 | **0.531** | 1.9x |
| 16384 | 262144 | 16 | 4.528 | 1.640 | 1.534 | **0.565** | 2.9x |
| 65536 | 1024 | 0.016 | 0.758 | 0.757 | 0.556 | **0.058** | 13x |
| 65536 | 4096 | 0.06 | 0.826 | 0.826 | 0.668 | **0.130** | 6.4x |
| 65536 | 16384 | 0.25 | 0.925 | 0.941 | 0.816 | **0.298** | 3.2x |
| 65536 | 65536 | 1 | 1.543 | 1.548 | 1.185 | **0.752** | 2.1x |
| 65536 | 262144 | 4 | 4.951 | 2.155 | 2.189 | **1.299** | 1.7x |

The microbenchmark gives 0.5 to 0.6 ms for about 10 inserts per bucket at 16384 buckets where the nsys profile of the benchmark gives 0.19 ms for the insert kernel; the two workloads differ (the benchmark's cache is not full of keys that all miss) and I have not looked into the difference.

#### Tests

New test: a full cache gets a batch of resident and new keys (every key of the batch ends up in the cache once, every key that left was reported evicted, the cache stays full): 6 cases pass under `sorted`, `sorted_thread`, `scan` and `ranked`. With `sorted` selected: `test_cache_refused_insert` 3, `test_pin_counter_concurrency` 2, `test_lru_lfu` 36, `test_table_operation` 591 pass. The full `fwd_bwd` and `load_dump` groups were not run.

#### Limits

- The digest shortcut is for full buckets only. A bucket with free slots takes the old per-lane probe. Comparing with the empty digest in the warp (so that the keys take free slots without contention) is not done.
- The micro-benchmark caches are all full and every key is new: neither a cache that is not full nor a batch with keys already in the cache was timed (the second is tested for correctness, not for time).
- B up to 65536; DIM 8; one table; sum of kernel times.
- The switch `DYNAMICEMB_CACHE_EVICT_IMPL` is temporary. Ranked is not faster than the warp version anywhere in the table, so it, `sorted_thread` and the switch can go.

### 3.7 A cache that is not full (micro-benchmark by fill)

GPU time of one `insert_and_evict` of n new keys into a cache of B buckets that holds `fill` of its slots (a fresh cache for each measurement; average of 5 calls; the last batch is checked to be in the cache). "Warp" is the `sorted` of 3.6 (the warp probes full buckets only).

| B | fill | n | Inserts per bucket | Scan | Ranked | Thread | Warp |
|---|---|---|---|---|---|---|---|
| 16384 | 0.5 | 4096 | 0.25 | **0.020** | 0.020 | 0.105 | 0.107 |
| 16384 | 0.5 | 16384 | 1 | **0.022** | 0.022 | 0.192 | 0.205 |
| 16384 | 0.5 | 65536 | 4 | **0.035** | 0.248 | 0.268 | 0.291 |
| 16384 | 0.9 | 4096 | 0.25 | 0.165 | 0.167 | 0.190 | **0.149** |
| 16384 | 0.9 | 16384 | 1 | 0.273 | 0.274 | 0.310 | 0.273 |
| 16384 | 0.9 | 65536 | 4 | 0.522 | **0.366** | 0.498 | 0.497 |
| 65536 | 0.5 | 4096 | 0.06 | **0.020** | 0.021 | 0.116 | 0.119 |
| 65536 | 0.5 | 16384 | 0.25 | **0.022** | 0.022 | 0.246 | 0.263 |
| 65536 | 0.5 | 65536 | 1 | **0.036** | 0.036 | 0.582 | 0.639 |
| 65536 | 0.9 | 4096 | 0.06 | 0.161 | 0.161 | 0.199 | **0.157** |
| 65536 | 0.9 | 16384 | 0.25 | **0.215** | 0.216 | 0.358 | 0.321 |
| 65536 | 0.9 | 65536 | 1 | 0.347 | **0.339** | 0.742 | 0.774 |

Reading:

- With the cache half full nothing evicts, and the scan (the original kernel) is the fastest by far: a probe stops at the first free slot. The sorted versions are 5 to 18 times slower there (0.1 to 0.6 ms against 0.02 to 0.04 ms): they sort the batch and rank the victims of every bucket that has a key, and no key needs a victim. The committed ranked version has the same cost once it applies (B = 16384, n = 65536: 0.248 against 0.035 ms for the scan).
- At 90% fill the four are close; Warp is 10% faster at 4096 keys and 1.5 to 2.2 times slower for 65536 keys in 65536 buckets.
- So the gain of 3.4 and 3.6 holds for a cache that is full (the steady state of a cache that is smaller than its key set), and is a loss while it fills or when the cache is larger than the working set. The cost is the ranking of buckets that have room for their keys.

Cooperative probing for buckets with free slots (`sorted_empty`: the warp compares the digests with the empty digest and gives the keys free slots) was tried and is wrong in this form: it gives a key the r-th free slot in slot order, not the first free slot of the key's own probe sequence (from `hash % capacity`, 16-slot aligned), and a lookup stops at the first free slot it meets, so keys became unreachable. Its new test (a half-full cache takes a batch without evicting) fails, one `test_table_operation` case fails, and the micro-benchmark finds none of its last batch. Its times in that run are not valid and are left out of the table. The code is removed from the tree (before `d7150cb3`); a copy is kept outside the repository.

Why the layout cannot be loosened: every reader of the cache (`probe`, `insert_probe`, the plain lookup, erase, `overflow_find`, the score update, dump) stops at the first `EmptyKey` of the probe sequence. A key put in any other free slot is unreachable for them, and `insert_probe` would insert it a second time. Letting the warp take any free slot of the bucket needs all of them to scan the whole bucket, which loses the early stop that makes the plain paths cheap in a cache that is not full. The fix that keeps the layout: each key takes the first free slot of its own probe sequence (from `hash % capacity`, 16-slot aligned), by a 64-bit mask of the candidates and `__ffsll`, with the slots taken by earlier lanes cleared, and a compare-and-swap on the empty key, falling back to `insert_probe`. The fix was implemented and measured (3.10): correct, and not faster.

### 3.8 `cache.lookup` before the change (micro-benchmark)

GPU time of `cache.lookup` of n keys, a fraction `hit` of them in the cache, against a cache of B buckets holding `fill` of its slots (fill 2.0: the cache is full and has evicted). The cache is not changed by the calls, so one cache serves all the rows of a fill. The hits found are checked.

| B | fill | n | hit | GPU ms | ns per key |
|---|---|---|---|---|---|
| 16384 | 0.5 | 262144 | 0 | 0.029 | 0.11 |
| 16384 | 0.5 | 262144 | 1.0 | 0.032 | 0.12 |
| 16384 | 0.9 | 262144 | 0 | 0.166 | 0.63 |
| 16384 | 0.9 | 262144 | 0.4 | 0.153 | 0.59 |
| 16384 | 0.9 | 262144 | 1.0 | 0.064 | 0.24 |
| 16384 | 2.0 (full) | 262144 | 0 | 1.176 | 4.49 |
| 16384 | 2.0 (full) | 262144 | 0.4 | 1.092 | 4.16 |
| 16384 | 2.0 (full) | 262144 | 1.0 | 0.831 | 3.17 |
| 16384 | 2.0 (full) | 65536 | 0 | 0.538 | 8.21 |
| 16384 | 2.0 (full) | 65536 | 1.0 | 0.397 | 6.06 |
| 65536 | 0.5 | 262144 | 0.4 | 0.038 | 0.15 |
| 65536 | 0.9 | 262144 | 0.4 | 0.161 | 0.61 |
| 65536 | 2.0 (full) | 262144 | 0 | 1.243 | 4.74 |
| 65536 | 2.0 (full) | 262144 | 0.4 | 1.132 | 4.32 |
| 65536 | 2.0 (full) | 262144 | 1.0 | 0.836 | 3.19 |

(the rows with n = 65536 and the other hit rates are in the same range; the file is `out/cmp5/lookup.csv` of the run.)

Reading:

- The lookup is slow only when the buckets are full: about 4 ns per key against 0.1 ns with the cache half full (35 times), and 0.6 ns at 90%. A probe stops at the first free slot, and in a full bucket there is none, so a key that is not there scans the 64 digest vectors of its bucket.
- A hit is not cheap in a full bucket: 3.2 ns per key against 4.5 for a miss. A key sits in the slot of the victim it replaced, which has nothing to do with its hash, so the probe from `hash % capacity` goes through about half the bucket before it meets it.
- The benchmark's `cache.lookup` is 1.34 ms for about 434k keys (3.1 ns per key), in line with the full-cache rows.
- A lookup in a cache that is not full costs 0.03 ms for 262k keys. A step that sorts the batch first would cost more than that, so it must not be used for a cache that is not full (as in 3.7).
- In the benchmark the `cache.lookup` is 13% of the GPU time; the same 434k keys looked up in the storage take 0.195 ms.

### 3.9 Lookup sorted by bucket, one warp for each chunk of keys

Change: `cache.lookup` takes the same route as the insert of 3.6. The batch is packed as (bucket << index_bits) | i, sorted by its bucket bits, cut into chunks of up to 32 keys of a bucket, and a warp reads the 1024 digests of the bucket once and finds each of its keys with a vector compare in registers (`find_keys_in_bucket`, the function of the insert). What is done to a key once its slot is known is `lookup_one`, the code of the plain kernel taken out into a function: the score update under the slot's lock, the overflow area, the three outputs. The sort steps are shared with the insert (`sort_batch_by_bucket`). Files: `bucket_sorted_lookup.cuh` (new), `kernels.cuh` (`lookup_one`), `bucket_sorted_evict.cuh` (`sort_batch_by_bucket`), `lookup.cu`, `table.cu`/`table.cuh` and `scored_hashtable.py` (`wants_sorted_lookup`, the host's occupancy).

Which route: the plain kernel stops a probe at the first free slot, so a lookup in a cache that is not full is cheap, and the sort costs more than it saves. The host decides: `LinearBucketTable.wants_sorted_lookup()` is true from a load factor of 0.95, and the flag goes to `table_lookup` as `sorted_lookup`. The host follows the occupancy: the cache's insert adds the keys it was given less the ones it evicted, every other method that changes keys forgets it, and a table that is not known, or that the host takes to be full for the first time, is read from the device once (the sum of `bucket_sizes`, one sync); the lookups after that cost nothing. The measurements below were taken with an earlier version that summed and read back `bucket_sizes` before every lookup (`auto`, about 0.03 ms of wall time; `DYNAMICEMB_CACHE_LOOKUP_FULL` set the fill). The environment variable `DYNAMICEMB_CACHE_LOOKUP_IMPL=scalar|sorted` still forces a kernel, for tests and measurements.

#### Micro-benchmark (GPU ms of `cache.lookup`, B = 16384)

| fill | n | hit | Plain | Sorted | Sorted against plain |
|---|---|---|---|---|---|
| 0.5 | 262144 | 0 | **0.029** | 0.229 | 8 times slower |
| 0.8 | 262144 | 0.4 | **0.059** | 0.268 | 4.5 times slower |
| 0.9 | 262144 | 0.4 | **0.149** | 0.273 | 1.8 times slower |
| 0.95 | 262144 | 0 | 0.524 | **0.260** | 2.0 times faster |
| 0.95 | 262144 | 0.4 | 0.409 | **0.273** | 1.5 times faster |
| 0.95 | 262144 | 1.0 | **0.103** | 0.295 | 2.9 times slower |
| full | 262144 | 0 | 1.165 | **0.257** | 4.5 times faster |
| full | 262144 | 0.4 | 1.087 | **0.280** | 3.9 times faster |
| full | 262144 | 1.0 | 0.812 | **0.302** | 2.7 times faster |
| full | 65536 | 0 | 0.568 | **0.117** | 4.9 times faster |
| full | 65536 | 0.4 | 0.511 | **0.128** | 4.0 times faster |
| full | 65536 | 1.0 | 0.418 | **0.138** | 3.0 times faster |

B = 65536 gives the same picture. The sorted lookup costs about the same whatever the fill and the hits (about 1 ns a key: 0.26 to 0.30 ms for 262144 keys, 0.12 to 0.14 ms for 65536), the plain one grows with the fill (0.1 ns a key half full, 4.5 ns full) and falls with the hits. They meet at a fill of about 0.93 to 0.95 for a hit rate of 0.4; with all keys hits the plain one stays cheaper up to a full cache. Every row checks the hits found and that the three routes give the same slots. The earlier `auto` cost about 0.03 ms of wall time more than the route it takes (the sum and its read back): 0.055 against 0.025 ms for the plain lookup of 65536 keys in a cache half full.

#### End to end (`TestCaching`, cfr 0.8, `dyn_train_ms`; insert of 3.6 in all)

| Lookup | SGD | Adam |
|---|---|---|
| Plain | 10.90 | 15.34 |
| Sorted | **10.00** | **14.43** |
| `auto`, from a fill of 0.95 | 10.00 | 14.40 |
| Change of the sorted one | -0.90 ms (-8.3%) | -0.91 ms (-5.9%) |

The benchmark's cache is full (the `auto` run took the sorted route), so `auto` costs nothing visible there.

#### GPU time per iteration (nsys, SGD, ms)

| Part | Plain lookup | Sorted lookup |
|---|---|---|
| `cache.lookup` (`table_lookup_kernel` with overflow / `warp_lookup`) | 1.34 | 0.363 |
| Radix sort, selects, pack, `describe_runs` for the lookup | n/a | about 0.05 |
| Other `table_lookup_kernel` (the storage) | 0.27 | 0.27 |
| Total GPU time | 10.44 | 9.52 |

#### Tests

New test `test_sorted_cache_lookup.py` (the sorted lookup answers key by key as the plain one over a cache half full and a full one, with keys in the cache, keys not in it and the empty key; left to the table too): 4 pass. With the sorted lookup forced: `test_ranked_cache_victims` 8, `test_cache_refused_insert` 3, `test_pin_counter_concurrency` 2, `test_lru_lfu` 36, `test_table_operation` 591 pass. The full `fwd_bwd` and `load_dump` groups were not run.

#### Limits

- The sorted lookup costs about 1 ns a key whatever it finds; how that splits between the sort, the selects and the warp kernel is not measured.
- The overflow lookup of a key that was not found is still one thread a key (`overflow_find`).
- The insert does not reuse the sort of the lookup: both sort the batch (the misses of the lookup keep the order of the sort, so it could).
- Done after these measurements (`d7150cb3`): the host follows the occupancy (see above) and `auto` is gone. The end-to-end numbers of the final version were not measured again; `test_sorted_cache_lookup.py` has 5 tests, and `test_ranked_cache_victims` 8, `test_cache_refused_insert` 3, `test_pin_counter_concurrency` 2, `test_lru_lfu` 36, `test_table_operation` 591 pass with it.
- The estimate is too high when a key was in the cache already or went to the overflow area; it only picks the slower kernel, never a wrong answer.

### 3.10 Free slots taken by the warp, and the choice of the insert by the load factor

**Free slots in the warp (`sorted_empty`, correct version).** Each key of a warp that is not in a bucket with room takes the first free slot of its own probe sequence (the 16-slot group its hash starts at, group after group, wrapping, slot after slot): the free slots are the ones with the digest of the empty key, the keys of the warp are served one after the other, each taking the first candidate the keys before it have not, and the slot is claimed with a compare-and-swap on the empty key (the loser goes to `insert_probe`). The test `test_keys_the_warps_place_in_free_slots_are_found_by_the_plain_probe` (cache 70% full, the batch brings it to 85%) checked that the plain lookup finds every key, each in a slot of its own, and that the plain insert of the same keys adds none. All tests passed with it forced (`test_ranked_cache_victims` 10, `test_sorted_cache_lookup` 5, `test_cache_refused_insert` 3, `test_pin_counter_concurrency` 2, `test_lru_lfu` 36, `test_table_operation` 591) and every micro-benchmark row found its last batch.

Result (GPU ms of `insert_and_evict`, n new keys; `scan` is the plain insert):

| buckets | fill | n | scan | sorted | sorted_empty |
|---|---|---|---|---|---|
| 16384 | 0.1 | 4096 | 0.017 | 0.105 | 0.123 |
| 16384 | 0.5 | 16384 | 0.022 | 0.204 | 0.247 |
| 16384 | 0.5 | 65536 | 0.035 | 0.293 | 0.373 |
| 16384 | 0.9 | 65536 | 0.546 | 0.496 | 0.529 |
| 65536 | 0.5 | 65536 | 0.036 | 0.643 | 0.723 |
| 65536 | 0.9 | 65536 | 0.338 | 0.777 | 0.808 |

It is slower than `sorted` (10 to 25% in a cache that is not full, equal at a fill of 0.9) and 5 to 18 times slower than `scan` in a cache that is not full. The probe is not what costs there: with room, `insert_probe` stops after a few slots. The cost is the sort of the batch and the ranking of the victims, which a bucket with room does not need (inferred from the numbers, not profiled). The code was removed.

**The choice by the load factor.** The insert takes the route the lookup takes (3.9): `table_insert_and_evict` has an optional `sorted_insert`, which `LinearBucketTable.insert_and_evict_with_counter_and_overflow` sets from `nearly_full()` (the load factor from 0.95, followed by the host as in 3.9). True: the batch sorted by bucket, the victims ranked, a warp for each chunk of keys. False: `scan`. Not said (other callers): the ranked path as before. `DYNAMICEMB_CACHE_EVICT_IMPL` and `DYNAMICEMB_CACHE_LOOKUP_IMPL` still force a route, to be removed.

Micro-benchmark with the choice (`default`), GPU ms:

| buckets | fill | n | default | scan | sorted |
|---|---|---|---|---|---|
| 16384 | 0.5 | 65536 | 0.035 | 0.035 | 0.293 |
| 16384 | 0.9 | 65536 | 0.555 | 0.572 | 0.500 |
| 16384 | 1.0 | 4096 | 0.200 | 0.689 | 0.200 |
| 16384 | 1.0 | 65536 | 0.740 | 1.338 | 0.756 |
| 65536 | 0.5 | 65536 | 0.036 | 0.036 | 0.646 |
| 65536 | 1.0 | 4096 | 0.191 | 0.670 | 0.192 |
| 65536 | 1.0 | 65536 | 0.966 | 1.020 | 0.966 |

In a cache that is not full it is as fast as `scan`; in a full one as fast as `sorted` (1.1 to 3.5 times faster than `scan`). All 24 rows found their last batch.

End to end (`TestCaching`, cfr 0.8, `dyn_train_ms`), no environment variable set: SGD 9.99, Adam 14.45 (before: 10.00 and 14.43 with both routes forced). On one node, SGD, two runs each: choice 10.01/10.00, only the insert forced 9.98/10.01, only the lookup forced 9.96/9.94, both forced 9.95/9.98. A measurement of the "default" that came out 1.1 ms slower (11.11, 15.5) was wrong: the benchmark script exported `DYNAMICEMB_CACHE_EVICT_IMPL=default`, which the code reads as an unknown value and routes to the old ranked path. The host's occupancy was checked in the benchmark: it reads 1.0 once the cache is full, and no method clears it.

Tests with the choice and no environment variable: `test_ranked_cache_victims` 8, `test_sorted_cache_lookup` 5, `test_cache_refused_insert` 3, `test_pin_counter_concurrency` 2, `test_lru_lfu` 36, `test_table_operation` 591 pass. The full `fwd_bwd` and `load_dump` groups were not run.

### 3.11 Inside the kernels: ncu, the size of K, and four tries at a cheaper ranking (nothing kept)

#### ncu of the three kernels (steady cache step, 262144 keys, 40% resident, cache full)

`warp_lookup` and `warp_insert_and_evict` are bound by latency and instruction issue, not by bandwidth: the warps wait on long-scoreboard loads, they diverge, occupancy is 36 to 45%, and a key costs about 320 to 370 warp instructions. `rank_group_victims` (238 us in the first launch) has DRAM at 42.7%, issue slots 34%, 14.6 cycles per issued instruction, 59 registers, achieved occupancy 32% (theoretical 50%).

Under ncu the second launch of `rank_group_victims` took 1.37 ms with the same instruction mix and a DRAM throughput of 7.4%. It showed up in every ncu run and in none of the runs without ncu (nsys, profiler, benchmark), so it is an effect of the replay, not of the kernel. A first guess, that the scores (`%globaltimer`, ns) of a long run span more than 2^32 and push the buckets to the full 64-bit sort, was tested and is wrong: the cache was filled in 8 phases with 0 and with 6 s between them (a span of about 40 s), and `rank_group_victims` took 0.403 and 0.450 ms per step (`warp_lookup` and `warp_insert_and_evict` did not move: 0.23 and 0.20).

#### How many victims a bucket needs (K)

The ranking asks for `min(keys of the bucket in the batch, 1024)` victims. In the benchmark (SGD, cfr 0.8; 1,973,002 bucket runs) K has a mean of 10.6, median 10, p99 19, maximum 31; in the synthetic step (114,681 runs) mean 9.7, maximum 25. 76% of the runs have K in 8 to 15, 99.9% are below 32, none reaches 32.

#### Where `rank_group_victims` spends its time (source-level ncu, first launch)

| Phase | Stall samples | Warp instructions |
|---|---|---|
| Prologue (`run_starts`, `sorted`) | 12.9% | 5.6% |
| Read the key, pin and score of the 1024 slots | 27.8% | 21.1% |
| Min and max of the scores (`BlockReduce`) | 26.7% | 31.2% |
| Count the window (`BlockScan`) | 8.3% | 9.0% |
| Gather the window, sort it, write the victims | 23.3% | 31.5% |

#### The window selection (`rank_by_window`)

The bucket's lowest score and highest score give a span; the window is the slots whose score is within the lowest 3/64 of it (`cutoff = width / 32 + width / 64`). If the window holds at least `wanted` slots, every slot older than the `wanted`-th of them is in it, so sorting only the window (one warp, 128 entries at most, `(score - lowest) << 10 | slot` so that ties come in slot order) gives the `wanted` oldest of the bucket. With scores spread evenly over the span, 3/64 of 1024 slots is about 48: more than K (about 10) and fewer than the 128 a warp sorts. The 3/64 is a rule of thumb, not derived; a bucket whose window holds fewer than `wanted` or more than 128 slots goes on to the narrow radix sort and then the full sort.

#### Four tries (none kept)

| Try | Result |
|---|---|
| Lazy reads in the window: read the digests (a byte a slot) and the scores, check the key and the pin of the ranked victims only (the exact read on a refusal); about 12 KB a bucket instead of 20 KB | 6 test files pass; `rank_group_victims` 0.433 and 0.483 ms against 0.403, `dyn_forward_ms` 9.329 against 9.315. Reverted. The reads became a dependent chain (digests, then scores, then keys and pins), and the kernel is latency bound, not bandwidth bound |
| BlockSelect style: each warp sorts its 128 slots and keeps 32, one warp merges the eight lists (stand-alone micro-benchmark, 16384 buckets, K 8 to 15, scores spread evenly over 4 s) | 1.298 ms against 0.099 for the window. It sorts all 1024 slots (and then 256 again), where the window sorts about 48. A queue in registers (WarpSelect) filters little here: a warp sees 128 elements, and the first 32 are a quarter of them |
| Radix select (histogram of 8 or 11 bits a pass from the highest bit that varies, then compaction of the K lowest and a sort of those K) | 0.184 ms (8 bits) and 0.235 ms (11 bits) against 0.099; 30 and 76 ranks of about 190,000 differed from a host sort on the evenly spread data (not looked into: it is not close to the window) |
| The window with warp-wide steps (min/max by shuffles, the window gathered by ballots and one shared counter), then also without the merge sort (each entry counts the entries below it) | 0.105 and 0.109 ms against 0.099. The reading alone takes 0.045 ms, so the window adds 0.054 ms; its block-wide steps and its sort are not what makes it |

The stand-alone benchmark (`select_bench.cu`, not in the repository) reads 8 bytes a slot, the kernel reads 20, and its data is synthetic; its numbers rank the methods, they are not the kernel's time. With the scores clustered with a long tail (90% within 1 s, 10% up to 4 s) the window gives up on 15556 of 16384 buckets and the radix select does not; that data is not what a cache in steady state holds (its oldest slots are spread, not clustered), and the window's time is then not comparable.

Reading: for a bucket of 1024 slots and a K of about 10, one filtering pass (the window) and a sort of about 48 is as cheap as the methods of the GPU top-K papers (AIR Top-K and GridSelect, RadiK, RTop-K) get here; those target one long vector (2^20 elements) or a different shape. The ranking is 0.2 to 0.4 ms of 9.5, and the room left inside the kernel is below 1% of the iteration. The next gain is outside the kernel (fusing it with the neighbouring ones) or in the value movement (section 4.1).

### 3.12 Moving the rows between the cache and host storage (`751b5bba`, `84481bd5`)

Value movement was the largest gap (+3.56 ms): a prefetch read the rows of its misses from host storage into a staging buffer, stored them into the cache, read the evicted rows, and wrote them back, one kernel after the other.

**What the link can do (micro-benchmark, 162,536 rows of 512 B, one warp for each row).** A pinned copy reaches 55.8 GB/s one way and 101.4 GB/s with both directions at once (H100, PCIe Gen5 x16). A kernel copying rows is far below that when the rows are random in a large table, because every row needs the translation of its own page:

| Rows | Write to host | Read from host |
|---|---|---|
| contiguous | 52.5 GB/s | 51.2 GB/s |
| random in 1 GB, sorted by address | 52.7 | 52.3 |
| random in 16 GB | 14.8 | 14.9 |
| random in 16 GB, sorted | 19.2 | 20.0 |
| random in 128 GB | 13.5 | 13.5 |

Huge pages (`MADV_HUGEPAGE` before `cudaHostRegister`) changed nothing (not checked that they took effect). The existing `store_to_flat` ran at 27 GB/s and `load_from_flat` at 23 to 44 GB/s with full occupancy, 85% of the warp's time waiting on memory (ncu).

**What was tried (SGD, `dyn_train_ms`, cache footprint 0.8)**

| Version | ms |
|---|---|
| before | 9.99 |
| host read on a side stream, alone | 10.01 |
| same, grid of the copies limited to 16 blocks per SM | 9.27 |
| one kernel for both directions, in no order | 9.54 |
| ...ordered by address (two `argsort`s) | 8.86 |
| ...ordered by 512 KiB region, one CUB sort, 16 blocks per SM | 8.35 |
| ...66 blocks of 4 warps (about 264 warps), one row at a time | 7.74 |
| ...four rows in flight per warp (`751b5bba`) | **7.44** (Adam 14.58 -> 10.66) |
| ...without two host reads of counts (`84481bd5`) | **7.23** (Adam 10.39) |

* A copy through host memory fills every SM and the kernels of other streams wait: the side-stream overlap only paid once the grid was capped.
* One kernel without an order gave -0.5 ms; the order gave a further -1.2 ms. The number of warps in flight has a best value (about 264): 33 blocks of 4 warps 8.24, 66 blocks 7.42, 132 blocks 7.74, 264 blocks 8.00. The region size (128 KiB to 32 MiB), 2 or 8 rows in flight, and `ld.global.cg` for the loads were all within 0.1 ms of each other.
* The key to the sort is the address of the row, not the row number: one list for both directions, reads before writes inside a region, high bits only (30 bits).
* Reading the first 24 MiB of the misses on a side stream while the cache reserves slots, as the baseline does, is slower here (7.2 ms without, 7.3 to 7.6 ms with 4 to 24 MiB). A timeline shows why it cannot help: the exchange kernel goes from 4.17 to 4.09 ms though it reads a third fewer rows, so its time is that of the write-back (162K rows at 20 GB/s); the reads already run in its shadow.
* Two host reads that stalled the prefetch behind the kernels were removed: the count of missing keys in the storage find, and whether every evicted key was in storage.

**Where it stands (SGD, `nsys`, GPU ms per iteration, 6.93 in all against the baseline's 5.97; `dyn_train_ms` 7.23 against 5.89).** The exchange kernel is 4.17 ms, against the baseline's 3.5: the baseline reads a third of the rows on a side stream, which here changes nothing, so the difference is not the kernel. What is left of the gap is not in the exchange: the forward gather of each key's row into the output (0.33 ms; the baseline copies the cache hits in extra blocks of the exchange kernel, while the link is the limit), the three lookups (0.63 against 0.42), and the host being behind the GPU for about 0.3 ms per iteration (the syncs that read counts).

## 4. Where the training path stands

`dyn_train_ms` of the benchmark (`TestCaching`, cfr 0.8), step by step:

| Step | SGD | Adam |
|---|---|---|
| Start (the branch before this work) | 14.60 | 19.09 |
| Victim ranking, once for each bucket (`ad5cae8d`) | 11.93 | 16.43 |
| Insert sorted by bucket, thread for each key (`aa6b5b60`) | about 12.0 | about 16.4 |
| Insert: one warp for each chunk of keys (`92fe2462`) | 10.93 | 15.36 |
| Lookup sorted by bucket, one warp for each chunk (`d7150cb3`) | **10.00** | **14.43** |
| Insert chosen by the load factor (3.10, not committed) | 9.99 | 14.45 |

From the start: -4.60 ms (-31.5%) for SGD and -4.66 ms (-24.4%) for Adam. GPU time per iteration (SGD) is 9.52 ms against the baseline's 5.97 ms.

### 4.1 Against the baseline, by stage (SGD, GPU ms per iteration)

| Stage | Start | Now | Baseline | Now - baseline |
|---|---|---|---|---|
| Value movement | 7.36 | 7.15 | 3.59 | +3.56 |
| Cache lookup (our three `table_lookup_kernel`s: `warp_lookup` 0.363 and two others 0.268) | 1.61 | 0.63 | 0.42 | +0.21 |
| Victim selection and placement (`rank_group_victims` 0.363, `warp_insert_and_evict` 0.195 to 0.199) | 3.99 | 0.56 | 0.97 | -0.41 |
| Everything else | 1.15 | about 1.2 | 0.99 | small |
| Total | 14.11 | 9.52 | 5.97 | +3.55 |

Victim selection is now cheaper than the baseline's. The lookup is not: 0.63 against 0.42. The two are not the same work, though. The baseline's `lookup_cache_and_backing_rows` is one kernel that probes the cache, derives the table ids, pins, and probes the backing table; our 0.363 ms is the cache probe alone, and the pin (`increment_counter`) and the storage find are other kernels. How the baseline's 0.37 ms splits between the cache probe and the backing probe has not been measured, so whether our `cache.lookup` is faster than its cache probe is not known.

What the baseline does besides (from `baseline_optimizations.md`, read from its diff, not measured) and what we have not done:

| Baseline item | What it saves | Where it would land here |
|---|---|---|
| Two-phase prefetch, backing row address in the key probe, tiled row copy, host-ordered exchange (5, 6, 10, 12) | the row is moved once (backing to staging to cache) instead of through `load_from_flat` and `store_to_flat` | value movement, the +3.56 ms |
| One kernel for cache probe, table id, pin and backing probe (4, 17) | launches and passes over the keys | our two small `table_lookup_kernel`s (0.268) and `increment_counter` |
| Counts stay on the GPU (`num_valid`, 1 to 3) | host syncs | wall time, not GPU time |
| Pooling straight from the cache slot (9, 21, 22) | the write and read of `unique_embs` | the forward, untouched |
| Window selection and short lists for the victims (8) | the ranking | `rank_group_victims` 0.363 |

## 5. Next steps (not done)

| Candidate | Where it stands |
|---|---|
| Value movement: one host-ordered exchange instead of separate storage load/store kernels | 7.15 ms (`store_to_flat` 4.02, `load_from_flat` 2.80 + 0.33) against the baseline's 3.59 ms, +3.56 |
| The ranking (`rank_group_victims`, 0.36 ms): inside the kernel | looked into (3.11): lazy reads, BlockSelect, radix select and a warp-wide window were all no faster; dropped |
| The sorted lookup (`warp_lookup`, 0.23 ms) and the insert (`warp_insert_and_evict`, 0.20 ms) | NCU found latency and instruction issue limits (3.11). Section 6 measures candidate-key lookahead. Sort reuse and register reduction remain open. |
| Let the insert reuse the sort of the lookup | not done |
| Compare with the empty digest in the warp for buckets with free slots | done, correct and not faster (3.10); dropped |
| Remove the forcing switches (`DYNAMICEMB_CACHE_EVICT_IMPL`, `DYNAMICEMB_CACHE_LOOKUP_IMPL`) and the superseded `ranked` and `sorted_thread` routes | not done |
| Take the choice between the plain and the sorted lookup from the host's load factor instead of reading the bucket sizes back | done (`d7150cb3`); end-to-end time not measured |

## 6. Candidate lookahead in the standalone cache lookup (EOS H100, December 2026)

The sorted training lookup for a 1024-slot cache bucket uses a 32-bit digest-match mask per lane. It issues a relaxed atomic load of the first candidate key for the next query before verifying the current query. If several slots match the same digest, verification continues through the remaining bits. The GlobalTimer score update still locks and revalidates the live slot.

The benchmark is `benchmark_batched_dynamicemb_tables.py -k "TestCaching and sgd and 0.8" --no-torchrec --num-iterations 100` on one H100 80 GB. It uses 10 tables, 128 floats per embedding, 433,723 unique keys per batch on average, 100 warmup batches, 100 measured batches, and separate storage and cache lookup. The original standalone kernel averaged 362.13 µs across two reference runs. The best live-table variant kept candidate keys in registers and overlapped one subsequent query. At lookahead distances 0, 1, 2 and 4, the means were 170.36, 152.83, 182.82 and 184.87 µs respectively. Across two unprofiled runs per version, the mean training step went from 6.701 to 6.483 ms (3.25% less time).

### Candidate keys in shared memory

A diagnostic copied the main table to an immutable buffer before lookup. Both kernels read candidate keys from the same snapshot and updated scores on the live table. Digests stayed in registers. Each pair ran on the same sorted batch, with the launch order reversed in a second run. The table gives mean kernel time in µs.

| Subsequent queries issued before verification | Candidate keys in registers | Candidate keys copied to shared memory |
|---:|---:|---:|
| 0 | 167.58 | 176.11 |
| 1 | 159.87 | 142.04 |
| 2 | 157.10 | 142.93 |
| 4 | 156.58 | 137.36 |

At distance one, Nsight Compute recorded 529,108 executed warp-level `LDGSTS` instructions for the shared version and zero for the register version on one launch. Long-scoreboard stalls fell from 51.37% to 36.72% of active warp cycles. Distance four gave the lowest snapshot kernel time. The 266,255,360-byte snapshot cost about 173 µs per batch in separate runs. Live keys are also written during slot locking. The one-query register pipeline preserves atomic reads and avoids the copy.

### Digest double buffering

The tested CTA processes two rounds of eight consecutive chunks. Chunks belonging to the same bucket share its 1 KiB digest tile. Across 100 layouts, the CTA fetched an average of 15,500 tiles for 18,587 chunks, a 16.61% reduction in logical digest loads. The first live-table comparison at candidate distance one measured 152.83 µs with direct digest loads and 167.45 µs with double buffering.

A fresh H100 allocation repeated the comparison. Each of 100 sorted batches ran the two kernels on the same stream with identical inputs. The first kernel alternated between batches, and a second run reversed the order for every batch. In the snapshot experiment both kernels shared one copy per batch. Times below exclude that copy.

| Candidate-key access | Direct digests (µs) | Double-buffered digests (µs) | Double-buffer time change |
|---|---:|---:|---:|
| Live atomic loads, one query ahead | 153.816 | 168.681 | +9.66% |
| Immutable keys copied to shared memory, four queries ahead | 137.305 | 159.816 | +16.39% |

For both paths, double buffering was slower on all 100 batches after averaging the two launch orders. It adds 16 KiB of shared memory per block and two block-wide barriers. With live keys, earlier NCU measurements showed higher achieved occupancy (45.59% to 49.38%) but fewer eligible warps per scheduler (1.09 to 0.95). The tile reuse did not reduce elapsed time in this configuration. The default sorted training cache lookup therefore reads digests directly and preloads one candidate into a register.

### Default path verification

The final extension and the original standalone lookup ran on the same H100 with automatic dispatch. Nsight Systems recorded one `warp_lookup` per measured batch with identical grid sizes across the two runs. The final kernel used 48 registers per thread, zero shared memory and no table snapshot.

| Metric | Original standalone lookup | Final default | Time reduction |
|---|---:|---:|---:|
| Cache lookup kernel, mean of 100 batches | 361.85 µs | 155.05 µs | 57.15% |
| SGD forward, unprofiled | 6.041 ms | 5.823 ms | 3.60% |
| SGD training step, unprofiled | 6.716 ms | 6.497 ms | 3.27% |

All 171 selected DynamicEmb regression cases passed. The scalar-oracle test covers partial warps, digest collisions in densely populated buckets, mixed hits and misses, the reserved key, and the stored GlobalTimer scores. The timing comparison covers this H100 SGD configuration.

### One-wave persistent digest double buffering

On EOS H100, the persistent variant divides the actual device-side chunk count into contiguous, nearly equal ranges, one per block. Each block has eight warps and keeps up to two rounds of digest tiles in 16 KiB of shared memory. It issues the next round's copies before probing the current round. Consecutive chunks for a bucket retain its tile across rounds. Candidate keys use the same one-query register lookahead as the fixed two-round experiment. Each build passed the scalar-oracle comparison, including a forced single-block run that recycles the tiles through long inputs.

The workload is the same 100 SGD batches used above. Three traces rotated the three implementations so each ran first, second and third on every batch. Each one-wave build used its own CUDA occupancy result to size the grid. Kernel times are the means over all launch orders.

| Build on the same GPU | Registers/thread, persistent | Persistent grid | Chunks/block | Rounds/block | Default lookup (µs) | Fixed two rounds (µs) | Persistent (µs) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Unconstrained | 62 | 528 | 35–36 | 5 | 155.87 | 168.98 | 232.36 |
| Minimum five resident blocks/SM | 48 | 660 | 28–29 | 4 | 155.84 | 168.81 | 229.83 |

Both persistent builds lost to the default on all 100 matched batches. In separate unprofiled runs (two per implementation, ABBA order), mean SGD training time went from 6.522 ms for the default to 6.581 ms for the 528-block version. The fixed two-round implementation already loads 15,500 logical digest tiles per batch for 15,295 distinct buckets. Even perfect cross-round and cross-block reuse could eliminate at most 205 additional tile loads on average, about 1.1% of the 18,587 chunks.

A separate H100 on the same node ran four variants on each batch in all four cyclic launch positions. The three persistent variants used identical 528-block grids and identical contiguous chunk ranges.

| Variant | Mean kernel time (µs) | Increment from preceding row (µs) |
|---|---:|---:|
| Default, one chunk per warp | 155.975 | — |
| Fixed grid, loop over chunks, read digests directly | 190.521 | +34.546 |
| Same direct loop with one block barrier per round | 194.810 | +4.289 |
| Same grid with asynchronous tile staging and bucket reuse | 231.860 | +37.050 |

The first increment includes the static work assignment, loop and chunk addressing. In the 528-block run the fifth round has work for only three or four of eight warps. The last increment includes tile ownership bookkeeping, async copies, waits, shared-memory reads and their register cost together. These measurements do not isolate the cost of any one of those operations.

NCU confirmed 1.00 launch wave for both full persistent builds. Increasing the grid from 528 to 660 raised achieved occupancy from 43.70% to 54.22%, while eligible warps per scheduler per active cycle rose only from 0.62 to 0.65. In the 528-block controls, the two direct-read kernels used only 46 registers and had a theoretical capacity of 660 blocks, so their deliberately fixed grid covered 0.80 waves. On one matched batch, the default, direct loop, loop with barrier, and full pipeline respectively executed 70.86, 72.19, 72.24 and 85.23 million warp instructions. Eligible warps per scheduler fell from 0.98 to 0.76, 0.67 and 0.61. Relative to the direct loop with a barrier, full staging reduced long-scoreboard stalls from 35.82% to 33.16% of active warp cycles but added 18.0% more warp instructions.

## Storage lookup with 16-slot probe segments (2026-12-09)

On two EOS H100s, the four-lane storage lookup was slightly slower when it decided hits and misses in aligned 16-slot segments. Both versions used a 128-slot bucket and read a 32-digest window. In the 16-slot version each lane pair checks one segment. A full target-key match takes priority over any empty slot in that segment. If the target is absent, the first confirmed empty slot terminates lookup and is the insertion position.

| Kernel, mean of 100 launches per GPU | Previous 4-slot decision | 16-slot decision, lane pair merge | Change |
|---|---:|---:|---:|
| Lookup with score update | 109.30 µs | 110.51 µs | +1.1% |
| Read-only lookup | 48.67 µs | 49.38 µs | +1.5% |

The benchmark used 10 tables, embedding dimension 128 and a cache footprint ratio of 0.8. Unprofiled SGD took 6.664 ms/step versus 6.452 and 6.609 for the previous version. Adam took 9.547 ms/step versus 9.664 and 9.598. The 16-slot version passed 990 regression cases and Compute Sanitizer reported zero synchronization errors.

Performance verification is deferred. When revisiting, alternate the two versions on the same GPU and replay the same batches to check whether the 1–1.5% kernel regression repeats.

## Inclusive storage and cache placement versus baseline (2026-12-10)

EOS `eos0149`, H100 80 GB HBM3, one GPU per benchmark process. `TestCaching` uses 10 tables, D128 FP32, sequence output, cache footprint ratio 0.8, host backing, and no admitter. Each run warms up on 100 batches and measures the same 100 batches, averaging 433,723 unique keys per step. The measured code is committed on `refactor-training-path` at `fc19e7e2` (parent `b1af8032`).

### End-to-end training latency

Milliseconds per step from CUDA events without a profiler, mean of two runs per optimizer on GPU 4. The delta is current minus the reference in that row.

| Implementation | SGD forward | SGD backward | SGD train | Current SGD Δ | Adam forward | Adam backward | Adam train | Current Adam Δ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Baseline `perf/lookup-bandwidth-h100` at `8ad5ef82` | 5.312 | 0.644 | 5.955 | +0.275 ms (+4.6%) | 8.321 | 0.961 | 9.282 | +0.239 ms (+2.6%) |
| Independent storage and cache operations (`separate`) | 5.692 | 0.674 | 6.366 | -0.136 ms (-2.1%) | 8.590 | 0.987 | 9.577 | -0.056 ms (-0.6%) |
| Previous placement with delayed storage commit | 5.565 | 0.675 | 6.240 | -0.010 ms (-0.2%) | 8.435 | 0.988 | 9.423 | +0.098 ms (+1.0%) |
| Direct storage insertion and combined cache placement (`reserve`) | 5.556 | 0.674 | 6.230 | — | 8.533 | 0.989 | 9.521 | — |

The two current Adam runs took 9.653 and 9.390 ms. The independent and delayed paths are different controls. Enabling `reserve` explicitly selects the new ops for this no-admitter configuration.

Relative to the independent route, current training changes by -0.136 ms (-2.1%) for SGD and -0.056 ms (-0.6%) for Adam. Relative to delayed storage commit, the SGD change is smaller than 0.01 ms and the Adam run ranges overlap. Against the project baseline, most of the unprofiled training gap is in forward, with SGD +0.245 ms forward and +0.030 ms backward, Adam +0.212 ms forward and +0.028 ms backward.

### Where the GPU time goes

Nsight Systems on GPU 1, ms per step. The current columns average two 100-step traces per optimizer, and the reference columns use one 100-step trace each. NVTX rows sum the GPU durations of kernels launched in that range. The cache-path span measures the interval from its first kernel start to its last kernel finish. Rows include nested work and cannot be added down the table. Profiling can change timing.

| Phase | SGD baseline | SGD current | Adam baseline | Adam current |
|---|---:|---:|---:|---:|
| Whole cache prefetch path, kernel sum¹ | 5.263 | 5.394 | 8.000 | 8.001 |
| Whole cache prefetch path, GPU span¹ | 5.337 | 5.639 | 8.066 | 8.244 |
| Current `storage_lookup_admit_insert` | — | 0.174 | — | 0.174 |
| Current `cache_lookup_and_insert_and_evict` | — | 0.791 | — | 0.616 |
| Current two ops combined | — | 0.965 | — | 0.790 |
| Core lookup kernels² | 0.369 | 0.313 | 0.370 | 0.313 |
| Cache victim ranking | 0.394 | 0.545 | 0.357 | 0.370 |
| Cache slot placement³ | 0.597 | 0.041 | 0.394 | 0.041 |
| Main exchange kernel³ | 3.624 | 4.140 | 6.572 | 6.809 |
| Gradient reduction range | 0.357 | 0.390 | 0.358 | 0.390 |
| Optimizer update range | 0.233 | 0.233 | 0.545 | 0.544 |
| All GPU kernels in the captured training step | 6.099 | 6.363 | 9.428 | 9.292 |

¹ The two equivalent outer ranges are `_prefetch_cache_path` and `_prefetch_inclusive_cache_path`. Both exclude segmented deduplication and backward. The wider `dynamicemb_prefetch` GPU sums, including deduplication, are SGD 5.320 → 5.453 ms, Adam 8.058 → 8.060 ms.

² Baseline probes the cache and backing table together in `lookup_cache_and_backing_rows`. Current uses `storage_lookup_admit_kernel` plus `warp_lookup`. The full current ops above also cover dispatch work, sorting, cache victim selection and placement.

³ Baseline SGD uses reader blocks in victim ranking and `place_cache_with_reads` to fetch a prefix of backing rows. Adam uses `table_insert_and_evict_kernel` for placement. The current placement entry is `reserve_cache_misses`. The baseline main exchange entry sums all `exchange_ordered_rows` launches, and current uses `exchange_flat_rows_kernel`. The outer cache-path timings include the work split across these kernels.

### Current prefetch, additive breakdown

For each optimizer the following five stages add to the GPU kernel time of the inclusive cache path. The exchange op includes its ordering kernels. Other work includes staging the evicted values, finding their backing rows and publishing cache slots.

| Stage | SGD ms | SGD share | Adam ms | Adam share |
|---|---:|---:|---:|---:|
| Storage lookup, admission and insert | 0.174 | 3.2% | 0.174 | 2.2% |
| Cache lookup, insert and evict | 0.791 | 14.7% | 0.616 | 7.7% |
| Placement compaction | 0.029 | 0.5% | 0.029 | 0.4% |
| Cache and storage row exchange | 4.186 | 77.6% | 6.855 | 85.7% |
| Other work inside the cache path | 0.213 | 4.0% | 0.327 | 4.1% |
| Total | 5.394 | 100.0% | 8.001 | 100.0% |

Within the cache op, a warp probes the bucket digests in 0.144/0.144 ms (SGD/Adam), ranking takes 0.545/0.370 ms, and slot reservation takes 0.041/0.041 ms. These kernel times are included in the cache row above. D128 FP32 backing rows carry 512 bytes for SGD and 1,536 bytes for Adam, including the two optimizer moments.

For SGD the current victim ranking averaged 0.719 and 0.372 ms across the two traces. For Adam the corresponding values were 0.371 and 0.370 ms. The profile gives the cost of the ranking kernel, while identifying which internal ranking branch ran would require additional instrumentation.

The first SGD and Adam traces each recorded two recurring device-to-host copies per current step (88 bytes in segmented unique and 72 bytes in placement compaction) and one extra 8-byte occupancy sample across the whole capture. Each baseline step recorded one 32-byte copy during cache exchange. The cache-path span also includes gaps between kernels. These measurements do not isolate the latency due to any one readback.

### Which changes earned the speedup?

These milestones come from the paired measurements recorded earlier in this document. Each comparison uses its own control. The row differences cannot be added to the current timings.

| Change | Measured effect |
|---|---|
| Rank cache victims once per bucket, `ad5cae8d` | SGD training went from 14.60 to 11.93 ms and Adam from 19.09 to 16.43 ms. Concurrent inserts can use successive entries in the victim list. |
| Group requests by cache bucket and let a warp share its digest reads, `aa6b5b60`, `92fe2462`, `d7150cb3` | The warp-based insert brought SGD/Adam to 10.93/15.36 ms. Applying the cooperative probe to lookup brought them to 10.00/14.43 ms. |
| Exchange rows in both directions in one address-ordered kernel, `751b5bba` | SGD went from 9.99 to 7.44 ms and Adam from 14.45 to 10.66 ms. This was the largest measured Adam improvement. |
| Remove redundant compactions and host count reads, fill sequence hits during exchange, precompute exchange addresses, `84481bd5` through `96915bc1` | Together these changes moved SGD/Adam from 7.44/10.66 to 6.87/10.02 ms. |
| Pipeline candidate key loads, fuse the hit pin, and omit the slot lock for gated timestamp updates on unique keys, `8940bda7`, `350b9951`, `b1af8032` | The candidate pipeline cut standalone SGD cache lookup from 362 to 155 µs and training from 6.716 to 6.497 ms. In subsequent paired tests, lookup plus pin fell from 170 to 162 µs, then the gated lookup kernel from 162 to 143 µs. |
| Combine storage lookup and admission, install keys directly in vacant slots, and reuse the cache lookup's bucket order for victim selection and placement | The two new ops are timed below. True storage eviction runs after exchange has consumed the old rows. The current-versus-delayed comparison measures the implementation change as a whole, including lane dispatch. |

In a separate counter run on the current forced path, the first 100 SGD batches produced 19,583,112 storage misses and 8,835,002 full-bucket requests. Replaying the same 100 batches during timing produced zero storage misses among 43,372,273 unique-key requests. Cache misses still require transfers from backing storage. The steady-state timings therefore measure cache replacement and value movement on every step, while newly admitted storage keys matter during warmup. A separate cold test with 433,720 new keys found the current storage key operations 31.6% slower than delayed insertion at 96.49% occupancy (1.580 vs 1.201 ms), and 8.6% faster at full capacity (0.998 vs 1.092 ms).

### When the independent path is faster

A separate H100 microbenchmark on this node measured only `m.prefetch` for 2,048 keys on one D8 FP32 Adam/LFU table with 65,536 backing rows and 128-slot storage buckets. Each batch of new keys was immediately revisited. We alternated routes in ABBA order, using the mean of two run medians per cell (30 timed batches per run). Instrumentation confirmed 0 placement calls in `separate` and all eligible calls in `reserve`.

| Admitter | Batch | Independent (ms) | Placement (ms) | Placement latency change |
|---|---|---:|---:|---:|
| None | new | 0.832 | 0.720 | -13.5% |
| None | revisit | 0.415 | 0.443 | +6.7% |
| Frequency (threshold 3) | new | 6.321 | 0.786 | -87.6% |
| Frequency (threshold 3) | revisit | 1.574 | 0.792 | -49.6% |
| Probability (0.33) | new | 1.232 | 0.816 | -33.7% |
| Probability (0.33) | revisit | 1.206 | 0.824 | -31.7% |

The independent path was faster in both no-admitter revisit runs. Placement saved the most time on new keys with a frequency threshold. These figures are prefetch latencies on a small single-table workload. The steady-state D128 training runs above cover the whole step.

`prefetch_inclusive_cache_path` is also the entry point that dispatches to `prefetch_with_placement`. Current placement requires training, gated unique inputs, row-based single-score backing, and a supported admitter. Deterministic mode, explicitly locked cache lookup, and custom admission use the independent path. Without an admitter the independent path remains the default.

### Reproducing the comparison

Use `benchmark/benchmark_batched_dynamicemb_tables.py --no-torchrec --num-iterations 100 -k "TestCaching and sgd and 0.8"` with pytest, and substitute `adam` for the second workload. Current uses `DEMB_INCLUSIVE_LOOKUP_IMPL=reserve`, the independent control uses `separate`, and both use `DYNAMICEMB_STORAGE_LOOKUP_IMPL=shared32_skip_zero_unlocked`. Baseline runs its own benchmark and extension from the exact `8ad5ef82` archive. The input footprints and average unique counts match.

The EOS run directory is `/lustre/fsw/coreai_devtech_all/jiashuy/codex-placement-lanes-20261210-0610/out/`. The timing JSONs are in `reference-compare/` (baseline and separate), `immediate-series/` (current and delayed), and `series/4-base-*-4.json` (delayed). The current first SGD trace is `steady-current.sqlite`. All other traces and the comparison scripts are in `reference-compare/`. The storage workload counters are in `steady-misses.log`.

## Storage reservation after a lost CAS (2026-12-10)

Both builds use the same working tree and the inclusive placement path. The control retries a failed reservation in `finish_storage_probe` from the hash-aligned segment. The new version retries in `storage_lookup_admit_kernel` from the slot after the failed CAS. It wraps within the bucket and stops at the original probe start. During this operation the table gate excludes replacement and all input keys are unique. Earlier occupied slots cannot become vacant. Digest publication, bucket size updates and row allocation still run after the lookups.

### Storage kernel timings

EOS H100, 433,720 unique keys, one table, 128 slots per bucket, no admitter. Both builds restored the same table and row snapshot before every call. Timings are Nsight Systems GPU durations in µs, median of 12 measured calls after three warmups. Each total is the median of the two kernel durations summed per call. Distance instrumentation ran in a separate binary.

| Actual load | Storage misses | Lanes/key | Lookup, control → inline | Finish, control → inline | Total, control → inline |
|---:|---:|---:|---:|---:|---:|
| 84.88% | 0% | 1 | 46.5 → 46.7 | 3.5 → 3.4 | 50.1 → 50.1 |
| 84.88% | 20% | 1 | 108.0 → 148.6 | 123.1 → 61.6 | 231.6 → 210.3 |
| 84.88% | 100% | 1 | 261.9 → 399.1 | 296.1 → 125.5 | 557.8 → 525.0 |
| 96.49% | 0% | 1 | 62.4 → 62.5 | 3.5 → 3.4 | 65.9 → 65.9 |
| 96.49% | 20% | 1 | 150.5 → 188.1 | 99.9 → 24.1 | 249.9 → 212.1 |
| 96.49% | 100% | 1 | 279.3 → 335.9 | 163.5 → 31.4 | 443.0 → 367.2 |
| 96.49% | 20% | 4 (forced) | 163.0 → 193.9 | 73.6 → 24.1 | 236.3 → 218.1 |
| 96.49% | 100% | 4 (forced) | 249.0 → 288.3 | 122.7 → 31.2 | 371.4 → 319.6 |
| 100% | 20% | 4 | 100.5 → 100.7 | 3.5 → 3.4 | 104.0 → 104.1 |

At 20% misses with one lane per key, successful retries inspected a median of one additional slot at both 84.88% and 96.49% load. At 96.49% load they inspected a mean of 8.6 and a 90th percentile of 30 slots. Retries that exhausted the bucket inspected a median of 81 and a 90th percentile of 112 slots. These counts exclude the failed CAS slot and pool four repetitions. A completely full table produced zero retries.

### Training benchmark

A separate Nsight Systems capture on the first pass through the 100 SGD batches measured `storage_lookup_admit_kernel` at 221.2 → 232.9 µs/step and `finish_storage_probe` at 204.0 → 139.8 µs/step. The pair went from 425.2 to 372.7 µs/step (12.3% less GPU time). The downstream `evict_storage` kernel used 173.6 → 173.8 µs/step. Each kernel launched once per step.

The end-to-end timings below use two fresh processes per build and optimizer on the same H100, in control / inline / inline / control order. Both optimizers used the D128 training benchmark, 10 tables, cache footprint ratio 0.8 and 100 batches per pass. Each entry is the mean of the two process means, in ms/step.

| Phase | SGD control | SGD inline | Adam control | Adam inline |
|---|---:|---:|---:|---:|
| First pass, step 1 (includes startup) | 185.214 | 185.584 | 262.180 | 191.356 |
| First pass, steps 2–100 | 7.878 | 7.809 | 11.659 | 11.645 |
| First pass, all 100 steps | 9.651 | 9.587 | 14.164 | 13.443 |
| Steady replay, all 100 steps | 6.250 | 6.217 | 9.424 | 9.412 |

The standard timed pass replays the same batches after the reporting pass. Earlier instrumentation on this configuration counted zero storage misses during that replay. The first-pass kernel profile measures the path affected by the retry change directly. The first step also includes one-time initialization costs and varies across fresh processes.

The collision tests covered wrapped probe chains, competing reservations in a single bucket, reclaimed and empty slots, exhausted buckets, row uniqueness, ordinary lookup and rollback. On EOS, 999 tests passed in the table-operation, placement and admission run (including four wraparound stress cases), and the two repository regression cases passed separately.

EOS artifacts are under `/lustre/fsw/coreai_devtech_all/jiashuy/codex-inline-retry-20261210-0829/out/`. The `micro-*.sqlite` traces contain the table above at 84.88% and 96.49% load. The reversed-order traces (`repeat-*.sqlite`) reproduced the 96.49% load, 20% miss scalar result at 248.8 → 211.0 µs. The `full-*.sqlite` traces cover the completely full table. The distance histograms are in `micro-distance.log`, the first-pass SGD traces are in `cold-trace-*.sqlite`, and the end-to-end logs and JSONs are named by run order, build and optimizer.

## Publishing storage inserts in the lookup kernel (2026-12-10)

The control is the staged inline-retry version above. The fused version allocates or reuses the row, writes the score and digest, releases the key, increments the bucket size, and records the row and rollback journal in the thread that won the slot. A miss in a full bucket still uses the eviction queue. Frequency counter publication stays in its existing kernels.

The store to the digest compiles to `STG.E.U8.STRONG.GPU` on H100. Each storage probe reads a 16-byte segment as four `ld.relaxed.gpu.global.v4.u8` groups. PTX defines each vector element as a scalar memory access, so both sides address the same single-byte elements. Existing keys retain their digest, sentinel matches are checked against the physical key, and claiming a vacancy requires CAS. For four-lane storage probes, the leader reads the changing bucket size atomically and broadcasts the result before the tile branches. [NVIDIA PTX memory model](https://docs.nvidia.com/cuda/parallel-thread-execution/#memory-operations-on-vector-data-types)

EOS H100, 433,720 unique keys per batch, identical table snapshots and inputs. The control column sums `storage_lookup_admit_kernel` and `finish_storage_probe` per call. The fused column measures one kernel. Values are the medians of 12 measured calls after three warmups, in µs.

| Storage load | Miss rate | Lanes/key | Control | Fused | Time change |
|---:|---:|---:|---:|---:|---:|
| 84.88% | 0% | 1 | 49.98 | 48.45 | −3.1% |
| 84.88% | 20% | 1 | 209.98 | 167.37 | −20.3% |
| 84.88% | 100% | 1 | 527.67 | 355.18 | −32.7% |
| 96.49% | 0% | 1 | 66.18 | 65.49 | −1.0% |
| 96.49% | 20% | 1 | 210.59 | 154.85 | −26.5% |
| 96.49% | 100% | 1 | 362.94 | 251.66 | −30.7% |
| 96.49% | 20% | 4 (forced) | 218.48 | 162.91 | −25.4% |
| 96.49% | 100% | 4 (forced) | 319.85 | 174.03 | −45.6% |
| 100% | 20% | 4 | 103.92 | 102.51 | −1.4% |

In the SGD training benchmark, Nsight Systems measured 100 first-pass batches. The control used 231.83 µs/step for lookup and 139.56 µs/step for publication. Fusion brought their sum from 371.39 to 351.66 µs/step (−5.3%) and removed one launch per step. Downstream storage eviction took 173.40 → 171.77 µs/step.

The isolated end-to-end comparison used one H100 (GPU 4), one process per version and optimizer, D128, ten tables, cache footprint ratio 0.8, and the same 100 batches. SGD ran control then fused, and Adam ran fused then control. Other training benchmarks were idle. Values are ms/step.

| Training phase | SGD control | SGD fused | Adam control | Adam fused |
|---|---:|---:|---:|---:|
| First pass, steps 2–100 | 7.795 | 7.794 | 11.633 | 11.614 |
| Steady replay, all 100 steps | 6.207 | 6.217 | 9.380 | 9.380 |

Each end-to-end number is from a single isolated run. The first-pass storage trace supports a reduction in kernel time. The whole-step measurements resolve much smaller differences. Separate exploratory runs of both optimizers in parallel had larger run-to-run variation.

The EOS placement and table suite passed 1,003 tests, including two additional multi-bucket digest stress cases and four wraparound cases. Both permanent neighbor-byte cases passed separately. The final build passed all 33 focused placement, digest and wraparound cases, and Compute Sanitizer synccheck reported zero errors on the four selected neighbor and wraparound cases. Raw timing JSONs, Nsight Systems traces and the line-mapped SASS are in `/lustre/fsw/coreai_devtech_all/jiashuy/codex-finish-fusion-20261210-a/out/`.

A single-bucket check on the final binary started at slot 112 of a 128-slot bucket. After erasing the resident at slot 114, lookup passed the reclaimed slot and found an existing target at slot 3 across the wrap. The next absent key claimed 114. A second absent key claimed empty slot 4. Both 1 and 4 lanes/key produced these results (`reclaim-demo.log`).

## Latest fused placement versus baseline on EOS (38a6696e)

Fresh H100 measurements on EOS `eos0149`, GPU 4, with DynamicEmb built separately from current commit `38a6696e` and baseline `perf/lookup-bandwidth-h100` at `8ad5ef82`. Each process ran alone on the GPU and was pinned to its local CPU set. Both branches ran their own `TestCaching` with ten D128 FP32 tables, host backing, sequence output, cache footprint ratio 0.8 and no admitter. Both used power-law input (alpha 1.05), 1,048,570 input IDs per step and averaged 433,722.73 unique keys. Current explicitly selected `DEMB_INCLUSIVE_LOOKUP_IMPL=reserve` and `DYNAMICEMB_STORAGE_LOOKUP_IMPL=shared32_skip_zero_unlocked`. The trace verified the fused storage kernel ran 100 times in steady state and the standalone storage publication kernel ran zero times.

### End-to-end CUDA event timings

Values are ms/step. The steady columns average two fresh runs per optimizer and branch with the launch order reversed for the second pair. Each run measures 100 steps after warming up on the same 100 batches. First-pass steps 2–100 come from the reporting loop with cache hit-rate recording enabled and exclude first-step initialization. Recording is disabled for steady timings.

| Metric, ms/step | SGD baseline | SGD current | Adam baseline | Adam current |
|---|---:|---:|---:|---:|
| Steady forward | 5.322 | 5.549 | 8.356 | 8.405 |
| Steady backward | 0.644 | 0.674 | 0.960 | 0.988 |
| Steady train | 5.967 | 6.223 | 9.316 | 9.392 |
| First-pass train, steps 2–100 | 6.913 | 7.784 | 10.905 | 11.613 |
| Evaluation after training | 0.899 | 1.835 | 0.998 | 1.956 |

Individual steady train means (first / second run, ms): baseline-sgd 5.980 / 5.953, current-sgd 6.220 / 6.225, baseline-adam 9.308 / 9.324, current-adam 9.377 / 9.407.

### Steady training kernel breakdown

One fresh Nsight Systems trace per branch and optimizer. Each kernel is attributed to its CPU launch using the CUDA correlation ID, including PyTorch autograd worker launches inside the training-step window. These rows are disjoint GPU kernel durations summed per step. The profiler creates a gradient with `ones_like` inside the backward range, while the ordinary timing loop reuses a preallocated gradient. The event timer also includes gaps between kernels.

| Metric, ms/step | SGD baseline | SGD current | Adam baseline | Adam current |
|---|---:|---:|---:|---:|
| Segmented unique | 0.054 | 0.054 | 0.055 | 0.054 |
| Initial storage/cache lookup | 0.369 | 0.304 | 0.370 | 0.304 |
| Rank cache victims | 0.253 | 0.219 | 0.216 | 0.219 |
| Place cache misses (main kernel) | 0.597 | 0.041 | 0.394 | 0.041 |
| Row exchange (main kernel) | 3.610 | 4.123 | 6.554 | 6.813 |
| Other cache-path work | 0.279 | 0.350 | 0.308 | 0.464 |
| Other forward | 0.003 | 0.106 | 0.279 | 0.114 |
| Reduce gradients | 0.358 | 0.390 | 0.358 | 0.390 |
| Optimizer update | 0.233 | 0.233 | 0.545 | 0.544 |
| Other backward | 0.188 | 0.188 | 0.191 | 0.190 |
| All training kernels | 5.945 | 6.007 | 9.270 | 9.132 |

Because baseline SGD overlaps backing-row reads with placement, summing the placement and exchange main kernels gives a closer comparison. This subtotal is already included above.

| Metric, ms/step | SGD baseline | SGD current | Adam baseline | Adam current |
|---|---:|---:|---:|---:|
| Placement + exchange main kernels | 4.207 | 4.164 | 6.948 | 6.853 |

Within each profiled training step, we measured the first-to-last kernel span and the time inside that span with no kernel from that step active. Gaps can contain copies, synchronization and host launch delays. Instrumentation can affect them.

| Metric, ms/step | SGD baseline | SGD current | Adam baseline | Adam current |
|---|---:|---:|---:|---:|
| First-to-last kernel span | 6.047 | 6.440 | 9.368 | 9.593 |
| Gaps inside that span | 0.102 | 0.433 | 0.098 | 0.460 |

The initial lookup row counts `lookup_cache_and_backing_rows` on baseline and `storage_lookup_admit_kernel` plus `warp_lookup` on current. Placement counts `place_cache_with_reads` (SGD) and `table_insert_and_evict_kernel` (Adam) on baseline, versus `reserve_cache_misses` on current. Baseline SGD also fetches some backing rows inside placement. The main exchange row counts all `exchange_ordered_rows` launches on baseline and `exchange_flat_rows_kernel` on current. Other cache-path work covers the remaining kernels in each corresponding outer range, including sorting, publication and any separate row installation.

### Storage and cache work during the first pass and replay

The first-pass trace covers the 100 reporting batches, starting with a cold cache after backing-table population. The replay trace covers the 100 standard profiled training batches. Nested range values in this table are lookups into the GPU profile and overlap the additive breakdown above.

| Metric, ms/step | SGD baseline | SGD current | Adam baseline | Adam current |
|---|---:|---:|---:|---:|
| First pass cache path, all kernels | 5.522 | 6.122 | 9.215 | 9.631 |
| First pass main row exchange | 0.000 | 1.209 | 0.000 | 1.845 |
| Steady replay cache path, all kernels | 5.109 | 5.037 | 7.842 | 7.841 |
| Steady replay main row exchange | 3.610 | 4.123 | 6.554 | 6.813 |

The first pass uses additional movement kernels. The durations below count only launches inside the corresponding cache path and are already included in its total.

| Metric, ms/step | SGD baseline | SGD current | Adam baseline | Adam current |
|---|---:|---:|---:|---:|
| `install_rows` | 3.042 | 0.000 | 5.748 | 0.000 |
| `install_rows_tiled` | 0.084 | 0.000 | 0.227 | 0.000 |
| `copy_victims` | 0.616 | 0.000 | 1.428 | 0.000 |
| `load_from_flat_table_kernel_vec4` | 0.000 | 0.016 | 0.000 | 0.044 |
| `store_to_flat_table_kernel_vec4` | 0.000 | 3.258 | 0.000 | 5.979 |
| `initialize_with_index_addressor_kernel` | 0.000 | 0.226 | 0.000 | 0.224 |
| `evict_storage` | 0.000 | 0.171 | 0.000 | 0.172 |

| Current placement NVTX range, ms/step | SGD first pass | SGD replay | Adam first pass | Adam replay |
|---|---:|---:|---:|---:|
| `op:storage_lookup_admit_insert` | 0.371 | 0.162 | 0.372 | 0.161 |
| `op:cache_lookup_and_insert_and_evict` | 0.622 | 0.464 | 0.621 | 0.465 |
| `op:compact_placement` | 0.037 | 0.029 | 0.037 | 0.029 |
| `op:exchange_rows` | 1.243 | 4.169 | 1.880 | 6.859 |
| `op:evict_storage_misses` | 0.204 | 0.000 | 0.204 | 0.000 |
| `op:write_storage_values` | 3.188 | 0.000 | 5.772 | 0.000 |

The baseline uses a different split. Its `op:prepare_cache_lookup` and `op:exchange_cache_storage` ranges are shown below. The latter includes cache placement and additional value movement.

| Baseline NVTX range, ms/step | SGD first pass | SGD replay | Adam first pass | Adam replay |
|---|---:|---:|---:|---:|
| `op:prepare_cache_lookup` | 0.487 | 0.396 | 0.527 | 0.397 |
| `op:exchange_cache_storage` | 5.025 | 4.713 | 8.677 | 7.445 |

### Comparison

- **SGD.** Current minus baseline on steady training was +0.256 ms/step (+4.3%), split into +0.227 ms forward and +0.029 ms backward. In the steady GPU trace, the combined cache path changed by -0.071 ms, initial lookup by -0.065 ms and the main row-exchange kernel by +0.513 ms. On the first pass, the full cache path changed by +0.599 ms and timed training (steps 2–100) changed by +0.871 ms.
- **Adam.** Current minus baseline on steady training was +0.076 ms/step (+0.8%), split into +0.048 ms forward and +0.028 ms backward. In the steady GPU trace, the combined cache path changed by -0.001 ms, initial lookup by -0.066 ms and the main row-exchange kernel by +0.259 ms. On the first pass, the full cache path changed by +0.415 ms and timed training (steps 2–100) changed by +0.708 ms.

Current steady storage lookup/admit/insert, combined cache lookup/insert/evict and compaction each stay within 0.002 ms across optimizers. The cost of moving rows changes most between SGD and Adam. On the first pass, current also writes newly initialized values to storage. The table above gives the duration of that range for each optimizer.

The EOS run directory is `/lustre/fsw/coreai_devtech_all/jiashuy/codex-bench-38a6696e-a/out/`. It contains both source archives, build logs, driver scripts, timing JSONs, Nsight Systems reports and SQLite exports. The analysis script and `measurements.json` include the full per-kernel breakdown for both passes.

## Storage eviction inside storage lookup/admit/insert

EOS `eos0065`, H100 80GB HBM3, GPU 4. Control is commit `38a6696e`. The candidate replaces full-bucket storage victims inside `storage_lookup_admit_insert`. Both use `DEMB_INCLUSIVE_LOOKUP_IMPL=reserve` and `DYNAMICEMB_STORAGE_LOOKUP_IMPL=shared32_skip_zero_unlocked`. Each process ran alone on the GPU, pinned to its local CPUs. TestCaching uses ten D128 FP32 tables, host backing, sequence output, cache footprint ratio 0.8 and no admitter. Both inputs average 433,722.73 unique keys per step out of 1,048,570 IDs.

CUDA event timings in ms/step average two fresh processes in opposite orders. The first-pass reporting loop includes cache metrics and excludes the initialization-heavy first step. Steady state covers 100 training steps replaying the same 100 batches, with metrics disabled.

| Metric (ms/step) | SGD control | SGD fused | Adam control | Adam fused |
|---|---:|---:|---:|---:|
| First pass, steps 2–100 | 7.785 | 7.792 | 11.609 | 11.614 |
| Steady training | 6.230 | 6.246 | 9.323 | 9.348 |
| Steady forward | 5.556 | 5.573 | 8.335 | 8.360 |
| Steady backward | 0.674 | 0.673 | 0.988 | 0.988 |
| Steady training, run a | 6.233 | 6.252 | 9.306 | 9.351 |
| Steady training, run b | 6.227 | 6.241 | 9.341 | 9.345 |

One separate Nsight Systems capture per optimizer and version spans the first pass and replay. The GPU times below count kernels attributed by the CPU launch correlation ID. The storage subtotal adds both storage index ranges on the control and uses the integrated storage index range on the candidate. Kernel rows are included in that subtotal.

| Metric (ms/step) | SGD control | SGD fused | Adam control | Adam fused |
|---|---:|---:|---:|---:|
| First pass storage index subtotal | 0.577 | 0.588 | 0.579 | 0.588 |
| First pass storage probe | 0.352 | 0.361 | 0.354 | 0.362 |
| First pass victim selection | 0.172 | 0.185 | 0.172 | 0.185 |
| First pass publish replacement keys (fused also publishes direct inserts) | 0.007 | 0.021 | 0.007 | 0.021 |
| First pass entire inclusive cache path | 6.126 | 6.130 | 9.637 | 9.640 |
| First pass backing value write | 3.193 | 3.183 | 5.773 | 5.772 |
| Steady replay storage index subtotal | 0.161 | 0.162 | 0.161 | 0.162 |
| Steady replay storage probe | 0.160 | 0.158 | 0.159 | 0.157 |
| Steady replay victim selection | 0.000 | 0.002 | 0.000 | 0.002 |
| Steady replay publish replacement keys (fused also publishes direct inserts) | 0.000 | 0.001 | 0.000 | 0.001 |
| Steady replay entire inclusive cache path | 5.036 | 5.045 | 7.802 | 7.782 |
| Steady replay backing value write | 0.000 | 0.000 | 0.000 | 0.000 |

The trace covers every step, including the first. A kernel that checks an empty device queue still contributes its early-exit time to the candidate. Value writes follow exchange on the same stream. The steady replay of this workload triggers no storage evictions in the control.

- SGD fused minus control was +0.007 ms (+0.09%) on the first pass and +0.016 ms (+0.26%) on steady training.
- Adam fused minus control was +0.004 ms (+0.04%) on the first pass and +0.024 ms (+0.26%) on steady training.

The EOS run directory is `/lustre/fsw/coreai_devtech_all/jiashuy/codex-storage-evict-20261210b/out/`. It contains the source patch, test logs, timing JSONs, Nsight Systems reports, SQLite exports and the derived comparison.

The retained implementation caps victim selection at 256 blocks. The original SGD control launched 656–1,000 blocks (128 threads each) in its first 100 steps. An isolated candidate raising only the fused victim kernel’s cap to 1,024 blocks measured 0.1873 ms/step for first-pass victim selection and 0.0021 ms/step for the empty steady queue, versus 0.1850 and 0.0016 with the 256-block cap. This extra experiment used one SGD Nsight trace.

EOS verification passed 69 focused placement, rollback, dirty-row and retention cases plus a dedicated Adam embedding/optimizer-state case. The broader table, admission and retention selection passed 983 cases. Ten parameterized runs verified the row-counter deltas across direct insertion, reclaimed-row reuse and full-bucket replacement for both one and four lanes per key. These selections overlap.

## Protecting batch hits and using one warp per storage victim

EOS job 6832460 ran on GPU 4 of eos0152 (H100 80 GB HBM3). The control was the staged storage-eviction implementation on top of 38a6696e. The candidate protected storage hits and successful inserts with UINT64_MAX until every full-bucket miss finished victim selection. A CUDA release store published direct inserts in the probe. One warp chose and claimed each victim by score CAS. A final kernel restored the saved scores of all placed inputs.

The TestCaching runs used ten D128 FP32 tables, cache footprint ratio 0.8, host backing and no admitter. Each timing is the mean of two fresh processes on the same GPU, with the order reversed on the second run. The first-pass timing covers reporting steps 2–100. The steady timing covers 100 training steps replaying the same batches.

| Training time (ms/step) | SGD control | SGD candidate | Adam control | Adam candidate |
|---|---:|---:|---:|---:|
| First pass | 7.799 | 7.736 | 11.604 | 11.540 |
| Steady training | 6.246 | 6.319 | 9.427 | 9.479 |
| Steady forward | 5.570 | 5.645 | 8.440 | 8.491 |
| Steady backward | 0.675 | 0.675 | 0.988 | 0.989 |

Nsight Systems GPU durations below are means over 100 steps per phase, including the first step. The selection row sums the CUB initialization and flagged-selection sweep. The final-write row covers key publication in the control and score restoration in the candidate.

| Phase and operation (µs/step) | SGD control | SGD candidate | Adam control | Adam candidate |
|---|---:|---:|---:|---:|
| First, Storage lookup/admit/insert | 584.5 | 511.9 | 585.2 | 511.7 |
| First, Probe | 359.3 | 360.5 | 360.2 | 360.1 |
| First, Flagged selection | 0.0 | 14.9 | 0.0 | 14.9 |
| First, Victim selection | 183.8 | 83.1 | 183.8 | 83.2 |
| First, Final write | 21.0 | 33.1 | 20.9 | 33.1 |
| Steady, Storage lookup/admit/insert | 162.3 | 213.3 | 162.3 | 213.3 |
| Steady, Probe | 158.2 | 165.7 | 158.2 | 165.7 |
| Steady, Flagged selection | 0.0 | 13.9 | 0.0 | 13.9 |
| Steady, Victim selection | 1.6 | 2.2 | 1.6 | 2.2 |
| Steady, Final write | 1.3 | 30.3 | 1.3 | 30.3 |

All four traces reported the same per-step counts. First-pass batches averaged 88,350 storage misses requiring a victim. All 100 replay batches had zero. Compaction and score restoration still traversed about 434,000 inputs per replay step. The two timing runs per optimizer consistently showed a first-pass gain and a steady-state regression. Both variants used the same number of input batches and full-bucket misses. The new policy also keeps a hit resident if another key in that batch needs its bucket.

Both EOS H100 and SC GH200 passed the 75 focused cases and the 988-case integration selection. The two selections overlap. On GH200 another 200 contention trials verified unique victim slots, minimum-score selection, hit protection and rollback.

EOS artifacts are under `/lustre/fsw/coreai_devtech_all/jiashuy/codex-score-warp-20261211a/out/`.

### Storage placement buffers

For the measured path without an admitter, the candidate allocates ten 64-bit vectors and three byte vectors at the input length. Their payload totals 83 bytes per input (34.33 MiB at the mean batch size), excluding CUB workspace, allocator rounding and small counts. Relative to the staged control it adds status, one slot index, one saved score and one compacted key per input, or 25 bytes (10.34 MiB).

- The saved per-input score and final slot drive score restoration. The byte status distinguishes hits, empty inserts, reclaimed inserts, full buckets and skipped inputs.
- Selecting only the input position would let each eviction warp gather its key and bucket from the original inputs. The same per-input slot can record a successful replacement and locate it during undo through the compacted positions. This would remove the compacted-key and replacement-slot vectors (6.62 MiB). Gathering the key may change memory access cost.
- The compaction pass writes the incoming score into the replacement-score vector. The consumer overwrites it with the victim score on success. The incoming copy is redundant. The victim score and old key remain necessary for rollback.
- The direct-insert journal duplicates the final slot and the original sentinel, while also recording whether this insertion allocated a row. Encoding that extra bit in status and updating rollback would remove another 3.31 MiB.
- Each lane reads only its own four 64-bit values from the shared bucket snapshot. Four register-held scores per lane could implement the same retry logic, with a possible register-pressure cost. The benchmark measured the shared-memory version.

These savings are derived from the indexed data flow. The benchmark used the buffers listed in its candidate configuration.

## Storage placement without rollback versus the project baseline

EOS H100 80 GB on eos0152, GPU 4, job 6832460. The candidate was the working tree on 08629591 with score protection, warp victim selection and input-position compaction. The reference used the perf/lookup-bandwidth-h100 build from 8ad5ef82. Each version ran TestCaching for SGD and Adam with ten D128 FP32 tables, host backing, cache footprint ratio 0.8, no admitter, 1,048,570 IDs and 433,722.73 unique keys per step on average. Each timing came from one fresh process pinned to the GPU-local CPUs. The first pass covers steps 2–100 with cache metrics enabled. Steady training replays the 100 batches with cache metrics disabled.

| Time (ms/step) | SGD baseline | SGD working tree | Difference | Adam baseline | Adam working tree | Difference |
|---|---:|---:|---:|---:|---:|---:|
| First pass | 6.891 | 7.740 | +0.849 (+12.3%) | 10.866 | 11.581 | +0.715 (+6.6%) |
| Steady training | 5.942 | 6.291 | +0.349 (+5.9%) | 9.292 | 9.540 | +0.248 (+2.7%) |
| Steady forward | 5.299 | 5.616 | +0.316 (+6.0%) | 8.333 | 8.551 | +0.217 (+2.6%) |
| Steady backward | 0.643 | 0.676 | +0.033 (+5.1%) | 0.958 | 0.989 | +0.030 (+3.2%) |

A separate SGD Nsight Systems run on the same GPU captured 100 steps in each phase. The table sums GPU kernel durations within the respective prefetch range. The baseline first pass also moves values in install and copy kernels outside its main exchange entry. The initial lookup includes the fused cache/backing lookup on baseline and the storage probe plus cache warp lookup on the working tree. Baseline overlaps some row reads with cache placement. Individual kernel sums consequently describe how work was distributed across the two implementations.

| SGD kernel time (ms/step) | First-pass baseline | First-pass working tree | Steady baseline | Steady working tree |
|---|---:|---:|---:|---:|
| Initial lookup | 0.255 | 0.399 | 0.369 | 0.310 |
| Placement and main row exchange | 0.583 | 1.628 | 4.197 | 4.172 |
| Main row exchange alone | 0.000 | 1.215 | 3.603 | 4.131 |
| Entire prefetch path | 5.531 | 6.051 | 5.099 | 5.089 |

Across the entire SGD steady training step, the mean time between consecutive GPU kernels inside the trace window was 0.465 ms in aggregate per step on the working tree and 0.109 ms on baseline. These gaps include launch and scheduling effects. The trace does not isolate a particular host synchronization as their cause.

The timing JSONs, pytest logs and both SGD trace databases are in `/lustre/fsw/coreai_devtech_all/jiashuy/codex-score-warp-20261211a/no-storage-undo/out/`.

## Three storage placement outputs and optional victim retention

The control was `f34c72f9` on `refactor-training-path`. The candidate working tree returned `(status, slot_indices, rows)`, shared one scratch buffer between storage scores and admission totals, and gathered cache-miss exchange metadata in one kernel. With `RETAIN_KEY` enabled, eviction reused the full-bucket queue to record victim keys and counted failed replacements.

Both builds ran `TestCaching` on EOS node `eos0075`, H100 GPU 4, job `6835843`, pinned to the GPU-local CPUs. The benchmark used ten D128 FP32 tables, host backing, a cache footprint ratio of 0.8 and no admitter. Each step processed 1,048,570 IDs and averaged 433,722.73 unique keys. Both builds used `DEMB_INCLUSIVE_LOOKUP_IMPL=reserve` and `DYNAMICEMB_STORAGE_LOOKUP_IMPL=shared32_skip_zero_unlocked`.

### Training time

Each independent run used a fresh process. First pass averages steps 2–100 with cache metrics enabled. Steady training replays all 100 batches with cache metrics disabled. All times are ms/step.

| Optimizer | Retention | Runs per build | First pass control → candidate (ms) | Steady control → candidate (ms) | Steady forward control → candidate (ms) | Steady backward control → candidate (ms) |
|---|---|---:|---:|---:|---:|---:|
| sgd | discard | 3 | 7.745 → 7.690 | 6.289 → 6.272 | 5.615 → 5.596 | 0.675 → 0.676 |
| sgd | retain | 1 | 8.435 → 8.200 | 6.387 → 6.346 | 5.715 → 5.672 | 0.672 → 0.674 |
| adam | discard | 3 | 11.582 → 11.523 | 9.424 → 9.406 | 8.435 → 8.418 | 0.988 → 0.988 |
| adam | retain | 1 | 12.263 → 12.029 | 9.650 → 9.610 | 8.552 → 8.507 | 1.098 → 1.104 |

With retention off, mean steady time fell by 0.27% for SGD and 0.19% for Adam. These differences were small relative to run-to-run variation. In the third Adam run the candidate took 9.456 ms versus 9.391 ms for the control. With retention on, first-pass time fell by 2.79% for SGD and 1.91% for Adam in the single run per build. Both builds retained 8,835,002 keys in 100 chunks for each optimizer.

### SGD storage kernel time with retention off

A separate Nsight Systems trace for each build captured 100 steps per phase on the same GPU. The times below sum GPU kernel execution inside the storage extension call, in µs/step.

| Storage kernel (µs/step) | Control first | Candidate first | Control steady | Candidate steady |
|---|---:|---:|---:|---:|
| storage_lookup_admit_kernel | 356.06 | 348.15 | 163.80 | 162.10 |
| DeviceCompactInitKernel | 1.03 | 1.03 | 1.04 | 1.02 |
| DeviceSelectSweepKernel | 4.58 | 4.55 | 4.35 | 4.34 |
| replace_storage_victims | 96.53 | 95.65 | 2.00 | 2.00 |
| restore_batch_scores | 32.82 | 32.80 | 31.60 | 31.57 |
| All storage kernels | 491.02 | 482.18 | 202.78 | 201.03 |

Both builds sent an average of 88,350.02 inputs per first-pass step to full-bucket eviction and zero on replay. Across the full training step, mean kernel launches fell from 69.06 to 67.06 on the first pass and from 71.02 to 69.02 on replay. Gathering the cache slot, table ID and storage read row together replaced three separate gathers.

The focused suite passed 76 tests and the broader suite passed 989, with overlap. Timing JSONs, per-run logs, retained-key counts and both SGD traces are under `/lustre/fsw/coreai_devtech_all/jiashuy/codex-storage-status-20261211b/out/` on EOS.

## Storage placement versus project baseline on EOS (573bf5b6)

The current build used `573bf5b6` on `refactor-training-path`. The project baseline used `perf/lookup-bandwidth-h100` at `8ad5ef82`. Both ran on GPU 4 of `eos0075` (H100 80 GB HBM3, Slurm job `6835843`), pinned to the GPU-local CPUs. TestCaching used 10 D128 FP32 tables, host backing, sequence output, cache footprint ratio 0.8, no admitter and retention off. Each batch contained 1,048,570 IDs and averaged 433,722.73 unique keys. The current build used `DEMB_INCLUSIVE_LOOKUP_IMPL=reserve` and `DYNAMICEMB_STORAGE_LOOKUP_IMPL=shared32_skip_zero_unlocked`. The baseline used its default dispatch.

### Unprofiled timings

Each value averages three independent processes per build and optimizer. The first pass covers steps 2–100 with cache metrics enabled. Steady training replays all 100 batches with cache metrics disabled. Differences are current minus baseline.

| ms/step | SGD baseline | SGD current | Difference | Adam baseline | Adam current | Difference |
|---|---:|---:|---:|---:|---:|---:|
| First pass | 6.904 | 7.733 | +0.829 (+12.0%) | 10.880 | 11.524 | +0.643 (+5.9%) |
| Steady training | 5.936 | 6.272 | +0.337 (+5.7%) | 9.321 | 9.387 | +0.066 (+0.7%) |
| Steady forward | 5.292 | 5.598 | +0.307 (+5.8%) | 8.360 | 8.398 | +0.038 (+0.5%) |
| Steady backward | 0.644 | 0.674 | +0.030 (+4.7%) | 0.961 | 0.989 | +0.028 (+2.9%) |
| Eval | 0.912 | 1.855 | +0.943 (+103.4%) | 0.973 | 1.932 | +0.960 (+98.6%) |

### GPU breakdown by training phase

Each build and optimizer had a separate Nsight Systems trace covering 100 steps per phase. Kernel durations were attributed to the launch range using CUDA correlation IDs. Kernel rows through “Total GPU kernel time” are disjoint. The prefetch-path subtotal is included in that total. The inter-kernel gap is the aggregate time within a step’s first-to-last kernel span with no kernel from that step running. It may include copies and host or scheduling delays. GPU kernel sums and ordinary step timings use separate runs.

Lookup includes fused cache/backing lookup on the baseline. On current it includes the storage probe and either the sorted cache probe or the scalar cache probe with vacancy reservation. Baseline SGD can read backing rows during cache placement. Separate row install, copy and initialization includes the baseline install and victim-copy kernels and the current flat-table load/store and initialization kernels.

#### First pass

| ms/step except launch count | SGD baseline | SGD current | Adam baseline | Adam current |
|---|---:|---:|---:|---:|
| Storage and cache lookup | 0.255 | 0.478 | 0.255 | 0.479 |
| Rank cache victims | 0.385 | 0.055 | 0.366 | 0.055 |
| Place cache misses | 0.584 | 0.413 | 0.581 | 0.417 |
| Main row exchange | 0.000 | 1.210 | 0.000 | 1.848 |
| Separate row install, copy and initialization | 3.735 | 3.486 | 7.400 | 6.249 |
| Other storage/cache work | 0.584 | 0.375 | 0.616 | 0.499 |
| Segmented unique | 0.054 | 0.054 | 0.054 | 0.054 |
| Reduce gradients | 0.358 | 0.389 | 0.358 | 0.389 |
| Optimizer update | 0.233 | 0.233 | 0.546 | 0.544 |
| Other training kernels | 0.469 | 0.311 | 0.470 | 0.325 |
| Total GPU kernel time | 6.656 | 7.005 | 10.646 | 10.859 |
| Storage/cache prefetch path subtotal | 5.542 | 6.018 | 9.218 | 9.547 |
| Inter-kernel gap | 1.033 | 3.547 | 1.593 | 3.108 |
| First-to-last kernel span | 7.689 | 10.551 | 12.240 | 13.967 |
| Kernel launches per step | 34.420 | 67.060 | 32.740 | 69.060 |

#### Steady replay

| ms/step except launch count | SGD baseline | SGD current | Adam baseline | Adam current |
|---|---:|---:|---:|---:|
| Storage and cache lookup | 0.369 | 0.308 | 0.370 | 0.308 |
| Rank cache victims | 0.251 | 0.218 | 0.215 | 0.219 |
| Place cache misses | 0.594 | 0.041 | 0.393 | 0.041 |
| Main row exchange | 3.579 | 4.136 | 6.588 | 6.767 |
| Separate row install, copy and initialization | 0.067 | 0.061 | 0.189 | 0.174 |
| Other storage/cache work | 0.212 | 0.316 | 0.119 | 0.316 |
| Segmented unique | 0.054 | 0.053 | 0.055 | 0.053 |
| Reduce gradients | 0.358 | 0.390 | 0.358 | 0.390 |
| Optimizer update | 0.233 | 0.233 | 0.546 | 0.544 |
| Other training kernels | 0.191 | 0.294 | 0.470 | 0.304 |
| Total GPU kernel time | 5.908 | 6.049 | 9.303 | 9.116 |
| Storage/cache prefetch path subtotal | 5.072 | 5.080 | 7.875 | 7.825 |
| Inter-kernel gap | 0.109 | 0.442 | 0.107 | 0.474 |
| First-to-last kernel span | 6.017 | 6.491 | 9.411 | 9.590 |
| Kernel launches per step | 36.000 | 69.020 | 36.000 | 69.020 |

### Prefetch operations within each build

These rows sum GPU kernels in named NVTX ranges. Operations are shown in their own build because the branches group placement and value transfer differently. The storage extension row is nested inside the current storage operation.

| current NVTX range (ms/step) | SGD first | SGD steady | Adam first | Adam steady |
|---|---:|---:|---:|---:|
| `op:storage_lookup_admit_insert` | 0.503 | 0.202 | 0.503 | 0.202 |
| `op:storage_extension_only` | 0.482 | 0.201 | 0.483 | 0.201 |
| `op:cache_lookup_and_insert_and_evict` | 0.617 | 0.465 | 0.620 | 0.465 |
| `op:compact_placement` | 0.034 | 0.027 | 0.034 | 0.027 |
| `op:initializer` | 0.229 | 0.000 | 0.228 | 0.000 |
| `op:exchange_rows` | 1.245 | 4.182 | 1.883 | 6.814 |
| `op:write_storage_values` | 3.174 | 0.000 | 5.772 | 0.000 |

| baseline NVTX range (ms/step) | SGD first | SGD steady | Adam first | Adam steady |
|---|---:|---:|---:|---:|
| `op:prepare_cache_lookup` | 0.487 | 0.396 | 0.528 | 0.397 |
| `op:exchange_cache_storage` | 5.045 | 4.677 | 8.679 | 7.478 |

During the first pass, baseline moves values through separate install and copy kernels. This accounts for the zero in the main row-exchange row. Timing JSONs, per-process logs, source manifests and the four trace databases are under `/lustre/fsw/coreai_devtech_all/jiashuy/codex-573bf5b6-baseline-11b/out/` on EOS.

### Interpreting the measurements

- **SGD.** Steady training took +0.337 ms/step relative to baseline, including +0.307 ms in forward. The main placement and exchange kernels together took 4.173 ms on baseline and 4.177 ms on current. The first-pass storage/cache path took +0.476 ms relative to baseline.
- **Adam.** Steady training took +0.066 ms/step relative to baseline, including +0.038 ms in forward. The main placement and exchange kernels together took 6.982 ms on baseline and 6.808 ms on current. The first-pass storage/cache path took +0.329 ms relative to baseline.

Steady training launched 36 kernels per step on baseline and 69.02 on current for both optimizers. Longer inter-kernel gaps accompanied the smaller placement kernels. The trace measures idle intervals within each training step. Identifying a specific host synchronization requires separate attribution.

## H100 copy-engine concurrency and SGD host writeback

### Which transfers overlap on one H100

On EOS node `eos0373`, GPU 0 sustained three concurrent transfers when their directions were host → GPU 0 (H2D), GPU 0 → host (D2H), and GPU 0 → GPU 1 (P2P over NVLink). Three D2H transfers serialized. Both H100s reported `asyncEngineCount=3`.

The standalone CUDA test created all three nonblocking streams on GPU 0, enabled peer access, and used disjoint buffers with pinned host memory. The host queued all copies before a common CUDA event released the streams. It rotated submission order and verified the complete destination buffers. Nsight Systems recorded all three GPU activities on GPU 0. Each result below is the median of 30 repetitions. The span runs from the first copy starting to the last one finishing. Three-way overlap is the intersection of the three GPU activity intervals.

| Transfers (MiB) | Span (ms) | Three-way overlap (ms) | Fraction of span |
|---|---:|---:|---:|
| D2H 64 + D2H 64 + D2H 64 | 3.667 | 0 | 0% |
| H2D 64 + D2H 64 + P2P 64 | 1.339 | 0.172 | 12.9% |
| H2D 64 + D2H 64 + P2P 384 | 1.369 | 1.013 | 73.9% |
| H2D 64 + D2H 64 + P2P 512 | 1.387 | 1.290 | 92.9% |
| Same 64 / 64 / 512 transfers on a single stream | 3.782 | 0 | 0% |

The larger P2P payload kept the faster NVLink transfer active for roughly as long as the two PCIe transfers. At 64 / 64 / 512 MiB, effective throughput over the common span was 48.4 GB/s H2D, 48.4 GB/s D2H, and 387.0 GB/s P2P. Elapsed time improved by 2.73× over serial execution. Three concurrent D2H submissions delivered 54.9 GB/s in aggregate, matching the 54.9 GB/s single-D2H control.

An independent CUPTI capture of the 64 / 64 / 384 MiB case found three GPU 0 hardware channels of type `ASYNC_MEMCPY`. H2D used channel 10, D2H used 14, and P2P used 17. They overlapped for 1.010 ms. These IDs describe the observed driver mapping on this machine. The application selected streams and transfer directions.

### Effect on steady-state SGD training

Keep one D2H stream for victim writeback on this workload. At `c72619d0`, the D128 FP32 SGD benchmark on GPU 0 used ten tables, a cache-footprint ratio of 0.8 and eight NUMA-local scatter threads. A typical step returned about 83.25 MB of payload in nine full 8 MiB chunks and a tail. In an initial 200-step trace, a full chunk took 2.37 µs to submit, 193 µs to transfer (43.4 GB/s), and 132 µs to scatter on the CPU (medians).

The candidate sent even and odd chunks to separate streams and kept CPU scatter in input order. An isolated copy of the same payload measured 53.87 GB/s on one stream and 53.84 GB/s on two (320 repetitions per configuration). In training, the A/B runs alternated configurations on the same GPU. Training times below are unprofiled means over 800 steady steps per configuration. Other rows are per-step medians from 200-step traces per configuration.

| Metric | One D2H stream | Two D2H streams |
|---|---:|---:|
| Training (ms/step) | 4.553 | 4.750 |
| Forward (ms/step) | 3.870 | 4.069 |
| Complete host writeback including CPU scatter (ms) | 2.225 | 2.656 |
| Payload D2H bandwidth including inter-chunk gaps (GB/s) | 41.8 | 41.4 |
| GPU backing-read bandwidth during exchange (GB/s) | 36.8 | 36.1 |
| Fraction of complete host writeback overlapping GPU backing reads | 99.0% | 88.4% |
| Time from the last payload DMA ending to host writeback returning (ms) | 0.122 | 0.512 |

Backing-read bandwidth uses valid rows × 512 bytes divided by the interval of the 48 GPU blocks that read backing into cache. A separate instrumented run timed those blocks independently of the sequence-output blocks. In all 200 two-stream trace steps, the ten payload copies completed in order `0,2,4,6,8,1,3,5,7,9`, with zero overlap between D2H activities. The CPU waited for chunk 1 while later even chunks were ready. The longer scatter tail raised training time by 0.197 ms/step (4.3%).

EOS artifacts are under `/lustre/fsw/coreai_devtech_all/jiashuy/`. The standalone reproducer is `copy-engines-20261215a/balanced.cu`, with `balanced.nsys-rep`, `balanced_timeline.csv` and `channel_timeline.csv` in its `out/` directory. The SGD traces and unprofiled timings are in `exchange-duald2h-20261215a/out/`. The original per-chunk measurements are in `exchange-chunk-20261215a/out/`.

## Host backing pages and exchange sort regions on H100

On EOS node `eos0373`, 2 MiB transparent huge pages (THP) reduced mean model creation time from 47.81 s to 24.90 s. At the default 512 KiB sort region, steady-state SGD training increased from 4.557 to 4.782 ms/step (+4.9%). Changing only the sort region moved the step mean by less than 0.02 ms within either page policy.

The test used GPU 0, eight NUMA-local scatter threads, 10 D128 FP32 tables, cache footprint ratio 0.8, and a single D2H stream with 8 MiB chunks. The CUDA-registered backing occupied 128 GiB. Linux reported 0% THP coverage for the base-page runs and 99.987% for the THP runs, before and after training. On this node the base page size is 4 KiB and the anonymous THP size is 2 MiB. The GPU-local NUMA node had zero reserved and free 1 GiB HugeTLB pages. The coverage measurement describes host mappings.

| Host pages | Sort region | Train (ms/step) | Exchange (ms/step) | CPU scatter (ms/step) | GPU backing reads (GB/s) |
|---|---:|---:|---:|---:|---:|
| 4 KiB | 4 KiB | 4.549 | 2.394 | 1.544 | 36.7 |
| 4 KiB | 512 KiB | 4.557 | 2.399 | 1.469 | 36.4 |
| 4 KiB | 2 MiB | 4.565 | 2.411 | 1.270 | 36.3 |
| 2 MiB THP | 4 KiB | 4.775 | 2.635 | 1.520 | 32.3 |
| 2 MiB THP | 512 KiB | 4.782 | 2.633 | 1.353 | 32.2 |
| 2 MiB THP | 2 MiB | 4.783 | 2.645 | 1.103 | 32.0 |

Training is the mean of four unprofiled 100-step replays per combination across two model initializations. Exchange uses CUDA events around the full operation in a separate production build run. CPU scatter sums chunk durations from a separate Nsight Systems trace. GPU backing-read bandwidth uses valid row bytes and device timestamps from the 48 blocks copying backing into cache, excluding sequence-output blocks. The stage measurements each cover 200 steps per combination and overlap in execution. The experiment observed lower backing-read bandwidth with THP. GPU page sizes, TLB misses and page-walk costs were not measured.

The six combinations passed cross-page row exchange after host-buffer growth. Source, test logs, coverage snapshots, timings and raw traces are in `/lustre/fsw/coreai_devtech_all/jiashuy/exchange-pages-20261215a/` on EOS. See `out/summary.csv` for the combined results.

### Where THP reduces initialization time

A separate run on EOS H100 node `eos0072` timed the host calls inside each of the ten backing allocations and synchronized CUDA around `fill_tables()` and the whole constructor. The same 128 GiB SGD configuration ran in four fresh processes in base / THP / THP / base order. The table gives the mean per model in seconds over the two processes for each policy.

| Creation phase | 4 KiB base pages | 2 MiB THP | Seconds saved with THP |
|---|---:|---:|---:|
| First write to every base page | 37.325 | 20.068 | 17.257 |
| `mlock` after first touch | 6.457 | 0.029 | 6.429 |
| `cudaHostRegister` | 3.653 | 3.790 | −0.138 |
| `fill_tables()` | 0.729 | 0.732 | −0.003 |
| Remaining creation work | 0.022 | 0.021 | <0.001 |
| **Total** | **48.186** | **24.640** | **23.546** |

Both policies wrote one byte at the same 4 KiB stride. During that loop the allocating thread recorded 33,554,560 minor faults with base pages and 69,752 with THP, with zero major faults in either case. Registered THP coverage was 99.987%. First touch and Linux page locking account for the time saved. CUDA registration was slightly slower with THP. Per-process and per-table timings are under `/lustre/fsw/coreai_devtech_all/jiashuy/exchange-init-20261215b/out/`.

## Sequence hit gather with 264 PDL blocks

EOS H100 80 GB, `eos0449`, job `6891847`. The single-kernel control at `852207a5` assigns its first blocks to exchange and the remaining 264 to sequence hits. With `DYNAMICEMB_SEQUENCE_PDL=1`, the placement path launches exchange and hit gather as separate kernels on the same stream. The new cap is 264 gather blocks for both optimizers. Both schedules use CPU victim writeback for SGD and GPU bidirectional exchange for Adam.

The caching benchmark used 10 FP32 D128 tables, sequence output, cache footprint ratio 0.8 and 1,048,570 inputs per step. GPU 4 measured four warmed runs of 100 training steps for each version. Nsight Systems measured a separate 100 steady steps on GPU 0. Each GPU process used eight OpenMP threads on its local NUMA node. The GPU interval begins when exchange starts on device and ends when both tasks finish.

| Optimizer | Schedule | Exchange / gather blocks | GPU interval (ms) | Forward (ms) | Backward (ms) | Train (ms) |
|---|---|---:|---:|---:|---:|---:|
| SGD | Single kernel | 48 / 264 | 2.3005 | 3.988 | 0.718 | 4.706 |
| SGD | PDL, original cap | 48 / 528 | 2.3428 | 3.993 | 0.691 | 4.684 |
| SGD | PDL, fixed cap | 48 / 264 | 2.3496 | 3.963 | 0.683 | 4.645 |
| Adam | Single kernel | 66 / 264 | 6.7729 | 8.386 | 0.990 | 9.376 |
| Adam | PDL, original cap | 66 / 66 | 6.6719 | 8.280 | 0.991 | 9.271 |
| Adam | PDL, fixed cap | 66 / 264 | 6.6470 | 8.279 | 0.990 | 9.269 |

At the fixed cap, both PDL kernels overlapped on all 100 sampled steps for each optimizer. The gather started 0.97 µs after exchange for SGD and 0.96 µs after exchange for Adam. The interval between exchange completion and gather completion averaged 0.80 and 0.81 µs. With block counts matched, the SGD GPU interval remained 49 µs longer than the single kernel and the Adam interval was 126 µs shorter. SGD backward also differed by 35 µs across the benchmark processes, which limits attribution of its end-to-end difference to gather scheduling.

Changing only the PDL cap from 528 to 264 on SGD increased the measured GPU interval by 7 µs. On Adam, increasing the cap from 66 to 264 shortened this interval by 25 µs while the train means differed by 2 µs.

The placement, cache and mixed-dimension buffer suites passed all 136 tests. The raw benchmark JSON, logs and Nsight Systems captures are under `/lustre/fsw/coreai_devtech_all/jiashuy/sequence-pdl264-20261216a/out/`.

### Visibility of sequence-hit values

On the same H100 we exercised two batches sharing a cache hit. Batch B also contained a storage hit that needed a cache fill and a duplicate of the shared key. The test ordered its two CUDA streams with waits and delayed batch A's backward. Forward that invoked its own prefetch after A's update, explicit output prefetch after the update, and early prefetch with the default arguments all returned the updated hit. A separate PDL test alternated table, slot, reverse indices and data written by the preceding stream over 80 rounds each at widths 7 and 128. All hit outputs, skipped positions and backing fills matched.

An early explicit `prefetch(B, sequence_output=buf)` followed by `backward(A)` and then `forward(B)` returned the old hit for PDL, the side stream and the single kernel at `852207a5`. For SGD the output was 3.0 and the live value was 2.75. For Adam the output was 3.0 and the live value was 2.900003. The second batch consumed the hit copied before the optimizer update. Slot pinning preserves its address across eviction; the optimizer can still change its contents. The default pipelined prefetch leaves hit values to forward. The benchmark uses inline prefetch. The reproduction and the observations for all three schedules are in `audit.py` and `out/audit.*.log` in the EOS experiment directory.

The subsequent freshness fix enables hit prefill only for a forward that invokes its own prefetch. Queued prefetch retains any supplied sequence output as a destination. Forward reads all its values after the preceding optimizer update. The H100 regression run passed 149 tests. The separate audit checked eight optimizer/schedule combinations each with PDL and with the side stream, including reuse of the caller's output buffer, and observed zero stale values. Logs are under `/lustre/fsw/coreai_devtech_all/jiashuy/sequence-prefetch-freshness-20261216a/out/`.

## Initializing fresh cache rows during exchange

EOS H100 80 GB, `eos0449`, job `6891847`, compared with `106977e8`. The caching workload used ten FP32 D128 tables, sequence output, 1,048,570 inputs per step and a cache footprint ratio of 0.8. GPU 4 measured forward and training with CUDA events. GPU 0 collected separate Nsight Systems traces. Each process used eight OpenMP threads on its GPU's local NUMA node.

The producer snapshots dirty victims and submits exchange. The reader initializes fresh embeddings, resets their optimizer state and stores the complete rows in the cache. The side-stream schedule then gathers hits and fresh rows together with at most 264 blocks. The split PDL schedule gathers old hits alongside exchange and gathers fresh rows on the reader after their store, also with at most 264 blocks. The two gathers own disjoint sequence positions. Forward reads the remaining backing fills after exchange. Explicit queued prefetch leaves sequence reads to its consuming forward.

| Optimizer | Schedule | Table growth, forward / train (ms) | Standard steady replay, forward / train (ms) | Steady with 1% new inputs, forward / train (ms) |
|---|---|---:|---:|---:|
| SGD | Side stream | 4.494 / 5.183 → 3.406 / 4.102 | 4.303 / 5.043 → 4.187 / 4.885 | 4.286 / 5.021 → 4.294 / 5.033 |
| SGD | PDL | 3.262 / 3.951 → 3.253 / 3.949 | 4.304 / 4.995 → 4.088 / 4.797 | 4.224 / 4.959 → 4.342 / 5.082 |
| Adam | Side stream | 6.015 / 7.007 → 4.453 / 5.443 | 8.527 / 9.519 → 8.520 / 9.513 | 9.356 / 10.359 → 9.573 / 10.576 |
| Adam | PDL | 4.366 / 5.359 → 4.273 / 5.263 | 8.329 / 9.317 → 8.369 / 9.360 | 9.222 / 10.225 → 9.289 / 10.292 |

Arrows give the committed schedule followed by the new schedule. Growth used reset cache and storage indices with existing value buffers. The seven schedules rotated across seven passes so that each saw each batch once. The growth mean covers steps 1–99, with 193,421 fresh keys per step on average. Step 0 is excluded. For steady churn, each step replaced every hundredth input with a previously unseen key, producing 10,486 fresh keys per batch. Input preparation preceded timing. Standard steady results are the means of three 100-step replays in separate processes on the original batches. Those replays initialized zero rows with both optimizers.

### Device overlap during table growth

Times below are microseconds per step over steps 1–99. Fresh work sums the kernels for row indexing, initialization, optimizer reset and cache store. Overlap sums each kernel's intersection with `exchange_flat_rows_kernel` on the GPU. The exchange column gives the bulk kernel duration on its own timeline.

| Optimizer | Schedule | Fresh work (µs) | Overlapped (µs) | Fraction | Exchange (µs) |
|---|---|---:|---:|---:|---:|
| SGD | Submit fresh work first | 330.0 | 0.0 | 0.0% | 565.8 |
| SGD | PDL graph with fresh-ready event | 330.1 | 0.0 | 0.0% | 474.3 |
| SGD | Submit exchange first, 264-block gather | 361.4 | 359.0 | 99.3% | 640.9 |
| SGD | Submit exchange first, split PDL gather | 430.5 | 429.4 | 99.7% | 725.9 |
| Adam | Submit fresh work first | 587.8 | 0.1 | 0.0% | 1721.0 |
| Adam | PDL graph with fresh-ready event | 588.0 | 0.2 | 0.0% | 1654.6 |
| Adam | Submit exchange first, 264-block gather | 926.4 | 907.5 | 98.0% | 1863.4 |
| Adam | Submit exchange first, split PDL gather | 1041.5 | 1027.1 | 98.6% | 1950.2 |

The early side-stream schedule finished most fresh work before bulk exchange. The explicit three-node PDL graph also separated bulk exchange and the sequence gather on the captured timeline. Submitting bulk first allowed fresh work to overlap. Concurrent work lengthened individual GPU operations. For example, on Adam the split PDL exchange grew from 1.740 to 1.950 ms per warm step, and the initializer kernel grew from 0.222 to 0.420 ms. The overlap percentage alone overstates the forward time saved.

### Isolating the gather block count

This four-schedule crossover used 264 blocks for the old side-stream hit gather and the new side-stream hit-plus-fresh gather on batches with fresh keys. PDL used its existing 264-block hit gather, with the additional fresh-only gather in the new version. Values are mean forward milliseconds. Each schedule saw every batch once.

| Optimizer | Schedule | Table growth, old → new (ms) | Steady with 1% new inputs, old → new (ms) |
|---|---|---:|---:|
| SGD | Side stream | 3.520 → 3.411 | 4.207 → 4.291 |
| SGD | PDL | 3.270 → 3.250 | 4.147 → 4.241 |
| Adam | Side stream | 4.761 → 4.433 | 9.999 → 9.503 |
| Adam | PDL | 4.353 → 4.258 | 9.215 → 9.174 |

With the same gather cap, moving fresh initialization and including its rows in sequence reduced the side-stream growth mean by 0.109 ms for SGD and 0.328 ms for Adam. The larger improvement against the committed side-stream schedule includes changing the gather cap. During steady churn, SGD slowed with either cap comparison. Adam improved against the fixed-cap control and slowed against the committed side-stream control. These measurements support the warmup gain more consistently than a steady-state gain.

### First pass through an empty table in separate processes

The first use of a model includes cold host writeback allocations. Both mean and median cover steps 1–99. The first call (step 0) is excluded. The matched table-growth measurements above reuse the same buffers to reduce the effect of process startup.

| Optimizer | Schedule | Old → new mean forward (ms) | Old → new median forward (ms) |
|---|---|---:|---:|
| SGD | Side stream | 8.721 → 4.428 | 4.320 → 2.772 |
| SGD | PDL | 4.231 → 5.922 | 2.575 → 2.553 |
| Adam | Side stream | 6.418 → 4.775 | 4.612 → 3.067 |
| Adam | PDL | 4.594 → 4.568 | 2.853 → 2.849 |

The placement, cache, buffer and admission suites passed all 162 cases under each scheduling mode. Regressions include delayed initialization with duplicate output positions, queued prefetch across backward, and reuse of dirty Adam slots with exact verification of the evicted embedding and optimizer moments.

The run scripts, per-batch samples, benchmark JSON and Nsight Systems captures are under `/lustre/fsw/coreai_devtech_all/jiashuy/sequence-fresh-overlap-20261216a/` on EOS.

### Single PDL gather for hits and fresh rows

On EOS H100 `eos0449`, the split control is the staged implementation. The combined gather uses the existing 264-block PDL kernel and skips all slots that exchange must fill. On fresh batches the reader first completes the victim-snapshot dependency, initializes the new rows and stores their embeddings and optimizer state. All three single-gather schedules enforce fresh visibility.

* **Event after bulk launch.** The producer submits bulk exchange, the reader initializes, and the producer queues a wait on the reader event followed by one PDL gather.
* **Host wait after bulk launch.** The host synchronizes the reader event before submitting the combined gather directly after exchange on the producer stream. Under stream capture this variant uses the device event wait.
* **Initialize before the PDL pair.** The producer waits on the reader before submitting exchange and the combined gather consecutively. Fresh initialization precedes bulk exchange.

Mean forward / train milliseconds for the same 10-table D128 cache-ratio-0.8 benchmark. The first experiment rotated the split, event and host schedules across three passes in one process per optimizer with timing separate from profiling. The second compared initialization before the PDL pair with a new split control in two passes under Nsight Systems with timing outside the capture window. Growth used reset table indices, original input batches 1–99 and warm value buffers. Steady replay used all 100 original batches. Churn replaced every hundredth input with a previously unseen key (10,486 per step).

| Comparison | Optimizer | Schedule | Table growth | Steady replay | Steady with 1% new inputs |
|---|---|---|---:|---:|---:|
| Three-way | SGD | split | 3.254 / 3.949 | 3.847 / 4.574 | 4.311 / 5.059 |
| Three-way | SGD | event | 3.555 / 4.250 | 3.844 / 4.571 | 4.654 / 5.336 |
| Three-way | SGD | host | 3.490 / 4.186 | 3.845 / 4.573 | 4.290 / 5.038 |
| Three-way | Adam | split | 4.260 / 5.248 | 8.800 / 9.791 | 9.207 / 10.208 |
| Three-way | Adam | event | 4.732 / 5.721 | 8.781 / 9.772 | 10.058 / 11.060 |
| Three-way | Adam | host | 4.477 / 5.466 | 8.754 / 9.745 | 9.150 / 10.151 |
| Two-way | SGD | split | 3.259 / 3.956 | 3.816 / 4.535 | 4.269 / 5.003 |
| Two-way | SGD | before | 3.406 / 4.102 | 3.818 / 4.535 | 4.188 / 4.920 |
| Two-way | Adam | split | 4.274 / 5.263 | 8.821 / 9.813 | 9.089 / 10.091 |
| Two-way | Adam | before | 4.523 / 5.512 | 8.808 / 9.800 | 9.246 / 10.248 |

Nsight Systems confirmed that in both optimizers the event inserted between the two producer launches yielded zero gather/exchange overlap on all 99 growth steps. The host-wait gather overlapped exchange on 96/99 SGD steps and 65/99 Adam steps. The host spent 0.285 ms per SGD step and 0.908 ms per Adam step in the fresh-ready synchronization on average. The split control launched its hit gather 1.2 µs after exchange began on both optimizers. Kernel intervals include any time spent at the PDL dependency synchronization.

On Adam growth batch 85, the event-wait version finished its fresh store at 1.824 ms, finished exchange at 5.153 ms, and started the combined gather at 5.156 ms. With host synchronization, fresh storage finished at 2.198 ms and the gather began at 2.231 ms, overlapping the bulk until 5.184 ms. Times are relative to each schedule's bulk exchange start.

Initializing before the PDL pair let the combined gather start 1.2 µs after exchange began on both optimizers in all 99 growth steps. End-to-end growth forward still increased by 0.147 ms for SGD and 0.249 ms for Adam versus the paired split control. At 1% new inputs this ordering saved 0.080 ms for SGD and cost 0.157 ms for Adam. The measured tradeoff supports retaining split PDL for batches rich in fresh keys.

All three variants passed the same 128 H100 placement, cache and buffer tests, including delayed initialization and dirty Adam slot recycling. The split schedule remains the default. The experimental schedules can be selected with `DYNAMICEMB_SEQUENCE_PDL=1` and `DYNAMICEMB_PDL_COMBINED_WAIT=event|host|before`. Raw timings, traces and the test harness are in `/lustre/fsw/coreai_devtech_all/jiashuy/pdl-combined-20261216a/` on EOS.

### In-place fresh initialization and exchange overlap

> Historical experiment. The [paired initialization measurements](cache_initialization.md) document why the in-place kernel and its switch were removed. Padded initialization still supports overlap with exchange.

![Bulk exchange, fresh initialization and sequence gather on H100, batch 85](inplace_sequence_overlap.png)

Each row shows one schedule. The auxiliary stream gathers hits and fresh rows together after initialization. Combined PDL gathers the same rows on the producer once the host observes initialization completion. Split PDL launches a hit-only gather on the producer and a fresh-only gather after initialization on the auxiliary stream. The horizontal axis starts at bulk exchange launch on the GPU. The victim snapshot precedes this interval and the gather of backing-filled rows follows it.

**Three schedules with in-place initialization.** Each cell gives mean forward / forward+backward time in milliseconds from the same unprofiled crossover run. Growth uses batches 1–99, steady replay and 1% new inputs each use 100 batches.

| Optimizer | Schedule | Table growth | Steady replay | 1% new inputs |
|---|---|---:|---:|---:|
| SGD | Auxiliary stream | 3.556 / 4.251 | 3.906 / 4.630 | 4.488 / 5.279 |
| SGD | Combined PDL (host wait) | 3.663 / 4.358 | 3.802 / 4.520 | 4.480 / 5.272 |
| SGD | Split PDL | 3.598 / 4.291 | 3.800 / 4.518 | 4.688 / 5.403 |
| Adam | Auxiliary stream | 4.599 / 5.589 | 9.272 / 10.265 | 9.428 / 10.431 |
| Adam | Combined PDL (host wait) | 4.609 / 5.598 | 8.781 / 9.772 | 9.164 / 10.166 |
| Adam | Split PDL | 4.621 / 5.611 | 8.793 / 9.785 | 9.235 / 10.238 |

On EOS H100 `eos0357`, the FP32 NORMAL fast path initializes the final cache slot directly and zeros both Adam moments in the same kernel. The victim's embedding and optimizer state are snapshotted on the producer before the auxiliary stream can overwrite its slot. The hit+fresh gather runs after the initializer. A separate gather reads the rows filled from backing after exchange. `DYNAMICEMB_INPLACE_FRESH=1` enables this experiment for SGD and Adam.

Ten crossover cases used the same D128, ten-table, cache-footprint-0.8 workload. Growth covers batches 1–99 after resetting the indices. Churn replaces 10,486 input positions per batch (1%). Timings are uninstrumented forward means. Init/gather percentages use summed GPU interval intersections with bulk exchange divided by each operation's summed time. For the host-wait PDL path, an independently instrumented build also measured how much of the gather's pre-fence warp-time fell inside bulk exchange.

| Phase | Optimizer | Combined gather | Init overlap | Gather overlap | Gather pre-fence overlap | Forward padded → direct, ms |
|---|---|---|---:|---:|---:|---:|
| growth | SGD | auxiliary stream | 80.9% | 2.6% | ordinary gather | 3.393 → 3.556 |
| growth | SGD | PDL, host wait | 82.4% | 2.4% | 2.6% | 3.463 → 3.663 |
| growth | Adam | auxiliary stream | 88.9% | 51.7% | ordinary gather | 4.440 → 4.523 |
| growth | Adam | PDL, host wait | 89.4% | 51.4% | 64.2% | 4.544 → 4.609 |
| churn | SGD | auxiliary stream | 100.0% | 100.0% | ordinary gather | 4.561 → 4.488 |
| churn | SGD | PDL, host wait | 100.0% | 100.0% | 100.0% | 4.547 → 4.480 |
| churn | Adam | auxiliary stream | 98.0% | 100.0% | ordinary gather | 9.380 → 9.458 |
| churn | Adam | PDL, host wait | 92.1% | 100.0% | 100.0% | 9.176 → 9.164 |

On growth batches 1–60, direct initialization consumed the exchange window on both optimizers, with zero combined gather overlap on both the ordinary auxiliary and host-wait PDL paths. On Adam growth batch 85, bulk exchange lasted 5.227 ms, initialization ran from +0.012 to +2.095 ms, and the combined PDL gather ran from +2.126 to +5.477 ms. In churn, the marked combined PDL gather spent 67.1% of SGD and 76.2% of Adam warp-time at its final fence. The entire pre-fence loop overlapped exchange in both cases.

The Adam auxiliary-stream forward numbers use a separate two-way crossover with a full warm pass and two measurements per batch per initializer. The ten-way run recorded a 495.086 ms padded sample on growth step 73. Its all-step means were 9.457 / 4.599 ms (padded / direct). Excluding step 73 from both cases gives 4.502 / 4.578 ms.

With the split PDL schedule, growth forward changed from 3.232 to 3.598 ms on SGD and from 4.334 to 4.621 ms on Adam. The direct initializer uses 1,024 threads per block and 52 registers per thread for this benchmark. On SGD growth batch 85 the host submitted it at +0.037 ms relative to bulk exchange start. It started at +0.593 ms, bulk ended at +0.650 ms, and the fresh-only gather started at +1.036 ms. Padded NORMAL used 43 registers per thread. Initialization before the exchange/PDL pair reduced growth forward from 3.392 to 3.342 ms on SGD and from 4.602 to 4.320 ms on Adam. Replay has zero fresh rows and no initialization kernel.

All four PDL schedule settings passed the same 133 H100 tests. These included delayed direct initialization, full-value dirty-victim preservation, mixed-width per-table normal parameters and RNG progression. The harness, traces and raw samples are in `/lustre/fsw/coreai_devtech_all/jiashuy/cache-inplace-20261216a` on EOS.

### Chaining exchange, in-place initialization and sequence gather through PDL

> The three-kernel chain described below was [retired with in-place initialization](cache_initialization.md). The two-kernel PDL exchange and gather remain available.

On EOS H100 `eos0357`, `DYNAMICEMB_PDL_COMBINED_WAIT=chain` with `DYNAMICEMB_INPLACE_FRESH=1` and `DYNAMICEMB_SEQUENCE_PDL=1` places the three kernels consecutively on the producer stream. The victim snapshot precedes exchange. Exchange triggers initialization at entry. After writing fresh slots and Adam moments, every init thread fences its global stores, the CTA rendezvous completes, and the CTA triggers the combined hit+fresh gather. Init waits for exchange and gather waits for init at their respective tails. Backing-filled rows are gathered later. Replay without fresh rows takes the existing two-kernel PDL path.

Ten FP32 tables, D128, cache footprint ratio 0.8, 1,048,570 input positions per step. Each optimizer used the same four in-place schedules in a rotating crossover after a full warm pass. Each mean uses two measurements per batch from timing runs without profiling (198 growth or 200 replay/churn measurements per schedule). Growth resets both indices and excludes step 0. Replay uses the original 100 batches. Churn replaces 10,486 input positions per batch with new keys.

Mean forward / forward+backward latency in milliseconds per step.

| Optimizer | Schedule | Growth | Steady replay | 1% new inputs |
| --- | --- | ---: | ---: | ---: |
| SGD | Auxiliary stream | 3.523 / 4.221 | 3.860 / 4.605 | 4.091 / 4.846 |
| SGD | Split PDL | 3.731 / 4.431 | 3.794 / 4.535 | 4.689 / 5.382 |
| SGD | Combined PDL, host wait | 3.659 / 4.358 | 3.803 / 4.545 | 4.131 / 4.895 |
| SGD | Chained PDL | 4.219 / 4.915 | 3.797 / 4.533 | 4.730 / 5.411 |
| Adam | Auxiliary stream | 4.527 / 5.515 | 9.519 / 10.509 | 9.476 / 10.483 |
| Adam | Split PDL | 4.556 / 5.543 | 8.720 / 9.714 | 9.204 / 10.204 |
| Adam | Combined PDL, host wait | 4.416 / 5.404 | 8.777 / 9.767 | 9.163 / 10.164 |
| Adam | Chained PDL | 4.787 / 5.775 | 8.757 / 9.751 | 10.118 / 11.119 |

The four-schedule SGD growth mean includes a 124.24 ms forward at batch 1 on the first chained pass. In the second rotation the means were 3.660 ms host and 3.625 ms chain. A fresh two-schedule run exercised both kernels on growing tables before timing four measurements per input batch. Its growth forward / train means were 3.649 / 4.346 ms for host and 3.609 / 4.303 ms for chain.

A separate Nsight Systems run checked kernel placement and launch order. Intervals below are from the GPU timeline, in milliseconds relative to bulk exchange start. Overlap is the sum of gather interval intersections with exchange divided by summed gather duration. The PDL gather interval includes its tail wait.

| Optimizer | Phase | Schedule | Exchange duration | Init start | Gather start | Gather overlap | Steps with overlap |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| SGD | growth | host | 0.535 | 0.024 | 0.631 | 2.3% | 17/99 |
| SGD | growth | chain | 0.499 | 0.009 | 0.798 | 0.0% | 0/99 |
| SGD | churn | host | 2.203 | 0.026 | 0.106 | 100.0% | 100/100 |
| SGD | churn | chain | 2.133 | 0.001 | 2.161 | 0.0% | 0/100 |
| Adam | growth | host | 1.724 | 0.009 | 1.043 | 53.6% | 28/99 |
| Adam | growth | chain | 1.699 | 0.008 | 2.023 | 0.0% | 0/99 |
| Adam | churn | host | 7.443 | -0.015 | 0.114 | 100.0% | 100/100 |
| Adam | churn | chain | 7.666 | 0.001 | 7.698 | 0.0% | 0/100 |

In a separate instrumented build, the device global timer recorded init block entry, publication immediately before trigger, exchange warp entry/exit and gather warp entry, copy-loop end and exit. Arrival of the first gather warp was checked against publication by the last init block on every sampled fresh batch. Percentages of pre-wait gather time weight each warp by time in its copy loop.

| Optimizer | Phase | Schedule | Init blocks per step | Init blocks published before exchange ended | Gather copy loop overlapping exchange | Gather tail wait share |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| SGD | growth | host | 264 | 80.6% | 2.6% | 0.0% |
| SGD | growth | chain | 264 | 26.7% | 0.0% | 0.0% |
| SGD | churn | host | 264 | 100.0% | 100.0% | 69.1% |
| SGD | churn | chain | 264 | 32.5% | 0.0% | 0.0% |
| Adam | growth | host | 264 | 82.4% | 65.7% | 13.2% |
| Adam | growth | chain | 264 | 28.6% | 0.0% | 0.0% |
| Adam | churn | host | 264 | 100.0% | 100.0% | 76.7% |
| Adam | churn | chain | 264 | 47.8% | 0.0% | 0.0% |

Each init launch had 264 blocks with 1,024 threads and 52 registers per thread. The H100 trace reports 132 SMs with 65,536 registers each. Two init blocks would require at least 106,496 registers per SM, so at most one can reside on each SM. The first wave of blocks publishes its own rows and then remains resident in the dependency wait. More init blocks still need to run. The gather becomes eligible only after the final init block publishes. On both optimizers, none of the 99 growth or 100 churn chain gathers overlapped bulk exchange. The host-wait control runs init independently on an auxiliary stream, where finished blocks retire and make room for the rest. With 1% new inputs, the chain increased mean forward latency by 0.598 ms on SGD and 0.955 ms on Adam. The chained schedule remains opt-in. [PTX grid dependency control](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#parallel-synchronization-and-communication-instructions-griddepcontrol)

![Initialization publication and gather, measured on the GPU](pdl_chain_gather.png)

### Overlap inside the row exchange

The victim snapshot captures embedding and optimizer state before slot reuse. The GPU prepares addresses, sorts address regions and launches bulk exchange. With uniform FP32 D128 rows, SGD carries 512 bytes per row. At or above the 8 MiB victim-payload threshold in this benchmark, it copies victim row indices, table IDs and contiguous value chunks on a dedicated D2H stream. Eight CPU workers scatter each completed chunk into backing while the copy engine transfers subsequent chunks. The GPU bulk kernel reads backing into cache over the host mapping concurrently. Of the 99 SGD growth steps, 62 had no victims to write, 8 used GPU writeback, and 29 used the D2H stream and CPU. All replay and churn steps used the D2H stream and CPU. Adam carries 1,536 bytes per row including both moments. The automatic width policy selects GPU reads and GPU writes in the bulk kernel. Address sorting groups rows by region and direction. Each warp stages up to four valid rows before issuing their stores, subject to the row width fitting the register staging area.

![Exchange across GPU, D2H copy engine and CPU, including per-chunk SGD pipeline](pdl_chain_exchange.png)

The following means use a third profiling run with CPU scatter boundaries and CUDA memcpy call sites annotated in NVTX. D2H counts victim **payload** only, with index traffic identified separately. Scatter measures wall time in the parallel CPU call. The three-way intersection measures time with GPU bulk, a D2H payload copy and a CPU scatter simultaneously active. Per-stage durations overlap, so their sum exceeds the elapsed interval in overlapping cases. Adam's two directions share one GPU kernel interval; useful row byte counts distinguish their volumes.

| Optimizer | Phase | Host writeback steps | Bulk ms | D2H ms | CPU scatter ms | Bulk ∩ D2H ms | Bulk ∩ CPU ms | D2H ∩ CPU ms | All three ms | Backing read / victim write, MB per step |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| SGD | growth | 29/99 | 0.500 | 0.412 | 0.648 | 0.122 | 0.074 | 0.354 | 0.072 | 0.9 / 21.1 |
| SGD | steady | 100/100 | 2.384 | 1.953 | 2.395 | 1.952 | 1.973 | 1.709 | 1.709 | 83.2 / 83.2 |
| SGD | churn | 100/100 | 2.415 | 2.079 | 2.455 | 2.032 | 1.765 | 1.670 | 1.628 | 83.3 / 88.7 |
| Adam | growth | 0/99 | 1.698 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 2.6 / 63.4 |
| Adam | steady | 0/100 | 7.171 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 249.7 / 249.7 |
| Adam | churn | 0/100 | 7.685 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 249.9 / 266.0 |

H100 correctness tests passed all 153 cases, including dirty victim writeback, synchronization with backpropagation, scalar and vec4 sequence gather, reused fresh slots with Adam moments and the no-bulk fallback. The production extension contains the opt-in chain. GPU clock probes and CPU NVTX probes were added only to isolated profiling copies. Raw traces and runs are in `/lustre/fsw/coreai_devtech_all/jiashuy/cache-chain-20261216a` on EOS.

### Cache victim backing lookup during exchange

The two retained-key producers have different inputs. Cache writeback probes the victims leaving the cache and reports those absent from backing at writeback time. With an external tier it spills the value there. Storage placement reports the old keys whose slots it actually reused in the current batch. Failed replacements have no victim. In the EOS same-batch regression, the cache path contributed 1,032 unique keys, storage contributed 2,048, and 873 occurred in both. The final pop for that table returned 2,207. Entries are deduplicated per table at pop time. Separate pops can report a key again if the corresponding evictions land in different windows.

EOS H100 SXM, node `eos0177`, comparison with `18b9f7e3`. Ten FP32 D128 tables, cache ratio 0.8, 1,048,570 sequence entries per step. The early schedule enqueues a read-only lookup on the reader stream before submitting the victim snapshot. The consumer-timed schedule forks at the same metadata dependency, submits the snapshot on the producer, then submits lookup for GPU-only tables. With mapped writeback tables, the native exchange selects the consumer. CPU scatter submits lookup after launching the bulk backing read, and the D2H stream waits before copying victim row indices. GPU writeback submits any pending lookup and waits before computing write addresses. The ordinary dual-stream schedule initializes fresh slots then gathers hits and fresh rows on the reader. Combined PDL initializes on the reader, then submits the combined gather on the producer.

Mean **forward / forward+backward milliseconds per batch**. Growth excludes step 0 after an index reset. Steady replays the original 100 batches. Churn uses 10,486 new inputs per batch. In each run the two gather schedules rotate across the same batches. The early comparison uses two process runs per implementation in reverse order, each with two observations per gather schedule per batch. The consumer-timed comparison uses fresh processes and two observations per gather schedule per batch, timed before enabling Nsight capture. Each comparison has its own committed control. Timing and profiling use separate iterations.

The experiment enabled overlap with `DYNAMICEMB_OVERLAP_VICTIM_LOOKUP=1`. An unprofiled crossover isolated scheduling within one process per optimizer. The same binary, value buffers and GPU serve all four combinations of lookup timing and gather placement. Each of the 99 growth or 100 replay/churn input batches was measured twice per combination. The paired median uses the difference of the two per-batch means.

| Optimizer | Gather | Workload | Serial forward / train (ms) | Overlap forward / train (ms) | Mean forward change | Median paired change (ms) |
|---|---|---|---:|---:|---:|---:|
| SGD | Side stream | growth | 3.584 / 4.278 | 7.320 / 8.017 | +104.2% | +0.006 |
| SGD | Combined PDL | growth | 3.612 / 4.307 | 3.652 / 4.350 | +1.1% | +0.019 |
| SGD | Side stream | steady | 3.788 / 4.504 | 3.809 / 4.540 | +0.5% | +0.018 |
| SGD | Combined PDL | steady | 3.738 / 4.448 | 3.790 / 4.520 | +1.4% | +0.052 |
| SGD | Side stream | churn | 4.000 / 4.731 | 4.030 / 4.781 | +0.8% | +0.031 |
| SGD | Combined PDL | churn | 4.044 / 4.779 | 4.084 / 4.836 | +1.0% | +0.043 |
| Adam | Side stream | growth | 4.552 / 5.543 | 4.503 / 5.494 | -1.1% | -0.005 |
| Adam | Combined PDL | growth | 4.330 / 5.320 | 4.347 / 5.337 | +0.4% | +0.007 |
| Adam | Side stream | steady | 9.271 / 10.265 | 9.104 / 10.097 | -1.8% | -0.149 |
| Adam | Combined PDL | steady | 8.772 / 9.765 | 8.791 / 9.784 | +0.2% | +0.022 |
| Adam | Side stream | churn | 10.040 / 11.044 | 9.708 / 10.711 | -3.3% | -0.338 |
| Adam | Combined PDL | churn | 9.202 / 10.206 | 9.176 / 10.179 | -0.3% | -0.019 |

The SGD growth mean in the crossover includes one 742.216 ms sample at batch 1 in the overlap/side case. The independent trace for this input had no victims and issued no victim lookup. A repeat prewarmed all four schedules on growing tables before taking two observations per batch. The resulting growth forward means were side 3.511 → 3.524 ms and host 3.567 → 3.586 ms.

Separate-process comparison against the committed extension, forward / train in milliseconds.

| Optimizer | Gather | Workload | Committed | Early lookup | Committed (second comparison) | Consumer-timed lookup | Change in forward |
|---|---|---|---:|---:|---:|---:|---:|
| SGD | Side stream | growth | 3.507 / 4.202 | 3.520 / 4.215 | 3.619 / 4.310 | 3.552 / 4.243 | -1.9% |
| SGD | Side stream | steady | 3.801 / 4.507 | 3.871 / 4.586 | 4.093 / 4.810 | 3.832 / 4.538 | -6.4% |
| SGD | Side stream | churn | 4.044 / 4.770 | 4.128 / 4.865 | 4.361 / 5.097 | 4.113 / 4.839 | -5.7% |
| SGD | Combined PDL | growth | 3.547 / 4.242 | 3.541 / 4.237 | 3.758 / 4.450 | 3.702 / 4.394 | -1.5% |
| SGD | Combined PDL | steady | 3.751 / 4.448 | 3.825 / 4.531 | 4.004 / 4.720 | 3.795 / 4.500 | -5.2% |
| SGD | Combined PDL | churn | 4.065 / 4.795 | 4.136 / 4.878 | 4.403 / 5.138 | 4.146 / 4.874 | -5.8% |
| Adam | Side stream | growth | 4.542 / 5.530 | 4.559 / 5.549 | 4.581 / 5.572 | 4.472 / 5.462 | -2.4% |
| Adam | Side stream | steady | 9.420 / 10.411 | 9.241 / 10.234 | 9.088 / 10.082 | 8.986 / 9.979 | -1.1% |
| Adam | Side stream | churn | 10.025 / 11.027 | 10.208 / 11.211 | 9.561 / 10.565 | 9.319 / 10.322 | -2.5% |
| Adam | Combined PDL | growth | 4.390 / 5.378 | 4.357 / 5.346 | 4.474 / 5.464 | 4.485 / 5.474 | +0.2% |
| Adam | Combined PDL | steady | 8.736 / 9.727 | 8.797 / 9.789 | 8.762 / 9.755 | 8.770 / 9.762 | +0.1% |
| Adam | Combined PDL | churn | 9.140 / 10.141 | 9.376 / 10.378 | 9.126 / 10.129 | 9.172 / 10.174 | +0.5% |

GPU timeline during 1% churn, microseconds per step.

| Optimizer | Schedule | Version | Victim lookup | During snapshot | During sorting/preparation | During bulk | Bulk start | D2H start | Gather start |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| SGD | Side stream | Committed | 41.5 | 0.0 | 0.0 | 0.0 | 452.1 | 667.3 | 547.0 |
| SGD | Side stream | Early | 39.8 | 0.9 | 0.0 | 0.0 | 504.2 | 708.7 | 585.2 |
| SGD | Side stream | Consumer-timed | 67.7 | 0.0 | 0.0 | 67.7 | 366.4 | 719.5 | 604.7 |
| SGD | Combined PDL | Committed | 41.4 | 0.0 | 0.0 | 0.0 | 457.5 | 702.5 | 560.3 |
| SGD | Combined PDL | Early | 39.9 | 1.0 | 0.0 | 0.0 | 494.6 | 723.1 | 580.1 |
| SGD | Combined PDL | Consumer-timed | 68.0 | 0.0 | 0.0 | 68.0 | 361.3 | 746.8 | 604.1 |
| Adam | Side stream | Committed | 41.8 | 0.0 | 0.0 | 0.0 | 432.0 | — | 553.0 |
| Adam | Side stream | Early | 39.8 | 0.0 | 0.0 | 0.0 | 728.2 | — | 531.2 |
| Adam | Side stream | Consumer-timed | 69.5 | 53.3 | 0.0 | 0.0 | 474.0 | — | 679.4 |
| Adam | Combined PDL | Committed | 41.8 | 0.0 | 0.0 | 0.0 | 439.1 | — | 536.9 |
| Adam | Combined PDL | Early | 39.8 | 0.0 | 0.0 | 0.0 | 581.0 | — | 584.1 |
| Adam | Combined PDL | Consumer-timed | 68.3 | 52.0 | 0.0 | 0.0 | 485.4 | — | 661.4 |

GPU timeline means cover 100 batches per schedule with 1% new inputs. Lookup is the sum of kernel durations launched inside the victim lookup NVTX range, including row resolution and masking. Intersections count only simultaneous GPU execution. Start times use the start of `gather_miss_rows_kernel` as time zero. D2H start refers to the first full victim payload chunk, after the indices. Gather start refers to the first hit/fresh sequence load. Adam uses GPU writeback for these rows. The PDL gather bar in the figure includes its dependency wait at the tail.

![Victim lookup, exchange and sequence gather in a matched churn batch](victim_lookup_exchange.png)

Across all 100 steady and 100 churn steps, the combined PDL SGD lookup ran during bulk exchange. In churn, the average 68.0 µs of lookup was fully covered. Bulk started 96.2 µs earlier relative to miss-row preparation, while the first full D2H victim payload and hit/fresh gather each started about 44 µs later. On Adam, the lookup overlapped the snapshot on every steady and churn step. In churn, 52.0 µs of 68.3 µs overlapped the snapshot. GPU write address generation followed the lookup.

The unprofiled crossover favors serial lookup on SGD. On Adam, overlapping the lookup improved the ordinary side-stream forward by 0.167 ms in replay and 0.332 ms in churn. Combined PDL changed by +0.019 ms and −0.026 ms in those phases. The branch kept serial victim lookup and dropped the experimental switch.

During the experiment, the serial and overlap configurations each passed 174 H100 correctness cases, including GPU and CPU writers with delayed row production, writeback-only batches, cache slot reuse, Adam moments, retained keys and queued prefetch across backward. Raw runs and Nsight reports are under `/lustre/fsw/coreai_devtech_all/jiashuy/victim-overlap-20261216b` on EOS, with the consumer-timed variant under `late/`.
