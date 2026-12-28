# HSTU Inference Benchmarks

This benchmark note summarizes the checked-in HSTU ranking inference paths that
use the Triton Python backend, PyTorch AOTInductor (AOTI), native C++ replay,
Triton Server, and the KV-cache runtime.

Covered paths:

- [Triton Python-backend client](../../inference/triton/hstu_model/client.py)
- [PyTorch export, no cache](../export_inference_gr_ranking.py)
- [PyTorch export, with KV cache](../export_inference_gr_ranking_kvcache.py)
- C++ Torch replay, no cache:
`../cpp_inference/build/inference_hstu_gr_ranking_exported_model`
- C++ Torch replay, with KV cache:
`../cpp_inference/build/inference_hstu_gr_ranking_kvcache_exported_model`
- [Triton AOTI deployment
config](../triton_aoti/hstu_gr_ranking_kvcache/config.pbtxt)
- [Triton AOTI request replay
client](../test_tritonserver_aoti_hstu_model.py)
- [Online serving benchmark](#online-serving-with-the-triton-kv-cache-model)

## Online serving with the Triton KV-cache model

Use [hstu_online_serving_benchmark.py](../hstu_online_serving_benchmark.py)
to see when arrivals outpace completions. The serial replay waits for each
response. The online client schedules calls at a fixed rate even when
earlier calls are still in flight. Keep the default single model instance
and disabled scheduler batching to measure queueing at that instance.

### Run

1. Follow the [KV-cache example](../README.md) through step 5. Verify the
   serial replay and skip the final `docker volume rm exported_hstu_model`.
   The online client needs the dump and its `batch_*_compiled_logits.pt` files.
2. Repeat the step 5 container command to start fresh Triton and FlexKV
   processes. Add `--volume "$PWD/hstu-results:/results"` to `docker run`
   to persist the output. Use a dedicated server without other clients.
3. In the container command, replace the serial client invocation through
   `cat test_benchmark.log` with **one** of the following commands. Keep the
   server startup and cleanup. Use a new output directory for every run.

The first example sweeps the offered rate in Triton calls per second, with
one pass per point.

```bash
python3 hstu_online_serving_benchmark.py --dump_dir export_test_dump \
  --request_rates 30 60 100 180 300 --prewarm_fractions 0 0.5 1 \
  --seed 460 --output_dir /results/sweep
```

The second example schedules arrivals at one rate for at least 60 seconds.
It raises the concurrency cap to observe backlog. For this run, also pass
`--ulimit nofile=8192:8192` to `docker run`.

```bash
python3 hstu_online_serving_benchmark.py --dump_dir export_test_dump \
  --request_rates 60 --prewarm_fractions 0 --min_duration_seconds 60 \
  --max_inflight 4096 --seed 460 --output_dir /results/sustained
```

Start below saturation and increase the rate for your hardware. For
independent comparisons, restart both servers between runs. The client uses
the image's `tritonclient.http.aio`. Run its CPU tests in the development
image from `examples/hstu` with
`python3 -m pytest -q test/test_hstu_online_serving_benchmark.py`.

### Workload and cache keys

- Each Triton call carries one full exported batch. Both users in a batch of
  two wait for the same response. The client reserves the final dump batch
  for startup, checks that the measured user IDs are unique and disjoint
  from startup, and keeps the export order and batch boundaries.
- A seeded subset of users is prewarmed once before each point. The client
  excludes startup, prewarming and input preparation from timing. A prewarm
  fraction describes the workload. Eviction and offload affect actual cache
  hits, which the model's logits output does not report.
- `--min_duration_seconds` rounds up to complete passes over the export.
  There is no pause or drain between passes. Prewarmed users keep their
  keys. Every other visit gets a fresh key, so cycling through the dump
  does not silently warm the cold users. Only lookup keys (`INPUT__3`)
  change. Features, lengths, candidates and reference logits stay fixed.
- `--repeats` runs the entire sweep again in one process. Each point gets a
  disjoint key range, but earlier points can leave cache pressure behind.
  Restart both servers before invoking the client again with the same keys.

### Reading the results

`summary.jsonl` contains one row per point. `point_0000.jsonl`, etc. record
each planned call, including the pass and batch indices, per-user history
lengths, candidate counts, prewarm mask, status and nanosecond offsets
from the point start. Latency distributions report p50, p95, p99 and max.

| Metric | Interpretation |
| --- | --- |
| `actual_send_rate` | Send intervals divided by the time from first to last dispatch. Undefined for one send. |
| `successful_calls_per_s` | Valid responses divided by elapsed seconds through the last completion, including drain time. |
| `client_latency_ms` | Client dispatch through response decoding for successful calls. |
| `scheduled_latency_ms` | Planned arrival through response decoding for successful calls. |
| `send_lag_ms` | Delay from planned arrival to dispatch for all sent calls. Check this before attributing latency to the server. |
| `server_queue_mean_ms` | Mean queue time from Triton counter differences, only for one version with a matching count and no failures. |
| `peak_inflight` | Maximum number of dispatched calls awaiting a response or error at the client. |
| `inflight_at_last_send`, `drain_ms` | Calls outstanding at the last dispatch (including that call) and time until the last response or error. |
| `failure_fraction` | Fraction of planned calls dropped, timed out, failed or outside the logits tolerance. See `status_counts`. |
| `max_abs_diff` | Largest absolute difference from reference logits across successful calls. Null if any logits mismatch or no calls succeed. |

`--timeout_seconds` applies to each measured call. Startup, prewarming and
statistics queries use the serial replay's 300-second timeout so that a
short request timeout still allows the model to initialize.

At `--max_inflight` (default 256), the client drops new arrivals without
retrying. If drops are the only failures, the client saves the point and
continues the sweep. A timeout, request error or logits mismatch stops the
sweep after the client drains pending calls and saves the point. The exit
code is nonzero if any point had failures, including drops. Restart before
retrying a timeout because work can still be running on the server. For a
higher cap, allow enough file descriptors on both sides for concurrent HTTP
connections.

The client temporarily disables automatic cyclic garbage collection during
dispatch and drain to avoid event-loop pauses. It checks response IDs on
arrival and compares logits after drain using the serial replay's absolute
tolerance of 0.0625. The client holds the plan and returned logits in
memory until the point ends. Size long runs accordingly.

### Example sweep

These medians cover three runs of the first workload on one A100 PCIe 40 GB.
Both services restarted before each sweep. Each point sent 145 calls and
all passed validation.

- KuaiRand-1K, two users per call, 100 candidates per user. The exported
  `total_history_lengths` ranged from 202 to 8,198 tokens, including item,
  action and contextual features. Of 290 users, 228 had the maximum length.
- Three BF16 HSTU layers, four attention heads of dimension 128, hidden
  size 512. The checkpoint used 200 training steps and an 8 GiB value
  budget per dynamic embedding table.
- Local PyTorch and Triton 26.07 builds, NVE 26.05, Triton client 2.71.0.

| Users prewarmed | Offered calls/s | Successful calls/s | Client p99 (ms) | Mean Triton queue (ms) |
| ---: | ---: | ---: | ---: | ---: |
| 0% | 60 | 59.96 | 20.51 | 0.26 |
| 0% | 100 | 65.11 | 778.54 | 379.10 |
| 50% | 100 | 97.01 | 47.00 | 8.38 |
| 100% | 100 | 100.00 | 9.11 | 0.10 |

These short bursts help locate rates to investigate. With only 145 calls,
a few responses can move p99 substantially. The first call is scheduled at
time zero, so the measured throughput can slightly exceed the offered rate.
Repeat longer runs near the transition. Look for growth in outstanding
calls and latency over time before drawing conclusions about capacity.

### Check for sustained queueing

After the second example finishes, run this on the host with NumPy. Each
row counts completions during a ten-second window and calls still in flight
at its end. The p99 uses calls scheduled in that window, including any that
finished later.

```bash
python3 - hstu-results/sustained/point_0000.jsonl <<'PY'
import json
import sys

import numpy as np

with open(sys.argv[1]) as f:
    calls = [json.loads(line) for line in f]
assert all(r["status"] == "ok" for r in calls)
print("end_s  completions/s  in_flight  client_p99_ms")
for second in range(10, 61, 10):
    start, end = (second - 10) * 10**9, second * 10**9
    done = sum(start <= r["end_ns"] < end for r in calls)
    pending = sum(r["sent_ns"] < end <= r["end_ns"] for r in calls)
    cohort = [r for r in calls if start <= r["scheduled_ns"] < end]
    latency = [r["end_ns"] - r["sent_ns"] for r in cohort]
    print(second, done / 10, pending, round(np.percentile(latency, 99) / 1e6, 2))
PY
```

## Benchmark results

The tables below report single-GPU KuaiRand-1K ranking measurements. Unless
otherwise specified, all results use the same model and dataset configuration.

### 1. No-cache HSTU model with Torch C++ runtime

These results are emitted by the no-cache
[export script](../export_inference_gr_ranking.py), which exports the model,
loads the packaged AOTI artifact, and compares Python runtime time against the
native C++ replay executable on the KuaiRand-1K evaluation data.

- 3-Layer HSTU Model (See [below](./README.md#model-structure) for details)


| Hardware                                   | Python runtime per-request latency (ms) | C++ runtime per-request latency (ms) | C++ speedup |
| ------------------------------------------ | --------------------------------------- | ------------------------------------ | ----------- |
| L20                                        | 6.031                                   | 3.708                                | **1.63x**   |
| L40                                        | 4.866                                   | 2.921                                | **1.66x**   |
| L40S                                       | 4.605                                   | 2.419                                | **1.90x**   |
| RTX PRO 6000 Blackwell Workstation Edition | 2.809                                   | 1.950                                | **1.44x**   |




### 2. Triton Server backend comparison

The PyTorch AOTI results use the Triton
[AOTI model config](../triton_aoti/hstu_gr_ranking_kvcache/config.pbtxt).

- Hardware: **NVIDIA RTX PRO 6000 Blackwell Workstation Edition**



#### Runtime and backend comparison

Benchmark with Triton batch size = 2.

- 3-Layer HSTU Model

| Runtime or serving path            | Cache state      | Latency per logical request (ms) | Latency Speedup   |
| ---------------------------------- | ---------------- | -------------------------------- | ----------------- |
| Triton Server Python backend       | No cache         | 3.161                            | Baseline          |
| Triton Server PyTorch AOTI backend | No cache         | 2.471                            | **1.28x**         |
| Triton Server PyTorch AOTI backend | GPU KV-cache hit | 1.436                            | **2.20x**         |


- 8-Layer HSTU Model


| Runtime or serving path            | Cache state      | Latency per logical request (ms) | Latency Speedup   |
| ---------------------------------- | ---------------- | -------------------------------- | ----------------- |
| Triton Server Python backend       | No cache         | 5.879                            | Baseline          |
| Triton Server PyTorch AOTI backend | No cache         | 5.156                            | **1.14x**         |
| Triton Server PyTorch AOTI backend | GPU KV-cache hit | 2.467                            | **2.38x**         |




#### PyTorch AOTI backend by batch size

- 3-Layer HSTU Model


| Batch Size | No-cache latency per logical request (ms) | GPU KV-cache-hit latency per logical request (ms) | GPU KV-cache-hit speedup |
| ---------- | ----------------------------------------- | ------------------------------------------------- | ------------------------ |
| 2          | 2.471                                     | 1.436                                             | **1.72x**                |
| 4          | 1.956                                     | 0.763                                             | **2.56x**                |
| 8          | 1.890                                     | 0.423                                             | **4.47x**                |


- 8-Layer HSTU Model


| Batch Size | No-cache latency per logical request (ms) | GPU KV-cache-hit latency per logical request (ms) | GPU KV-cache-hit speedup |
| ---------- | ----------------------------------------- | ------------------------------------------------- | ------------------------ |
| 2          | 5.156                                     | 2.467                                             | **2.09x**                |
| 4          | 4.406                                     | 1.267                                             | **3.48x**                |
| 8          | 4.020                                     | 0.678                                             | **5.93x**                |




### Notes:



#### Model structure

The model settings come from the KuaiRand-1K ranking
[gin configuration](../../inference/configs/kuairand_1k_inference_ranking.gin).
The effective sequence capacity follows the
[AOTI exporter](../export_inference_gr_ranking_kvcache.py).


| Model property                             | Value                               |
| ------------------------------------------ | ----------------------------------- |
| HSTU layers                                | 3 / 8                               |
| Hidden size                                | 512                                 |
| Attention heads                            | 4                                   |
| Head dimension (`kv_channels`)             | 128                                 |
| Model and KV-cache dtype                   | BF16                                |
| Maximum history sequence length            | 4096 per item/action history stream |
| Maximum candidate sequence length          | 100                                 |
| Contextual features                        | 6                                   |
| Effective sequence length before alignment | 8298 (`2 * 4096 + 100 + 6`)         |
| Exported maximum sequence length           | 8320 (aligned to 32 tokens)         |


The gin file does not override `NetworkArgs.dtype_str`; its BF16 default is
propagated by the exporter and checked against the KV-cache runtime
configuration.

#### Triton benchmark protocol

- The client uses KuaiRand-1K evaluation data.
- A fresh Triton process and a fresh FlexKV process are started for each batch
size.
- Triton's scheduler-level batching is disabled due to jagged data input format.
One Triton call contains one logical batch, so latency per logical request is
the pass E2E time divided by `number of Triton calls * logical batch size`.
- Dataset loading, validation, rebatching, user-ID generation, server
startup, warmup, and the post-warmup sleep are excluded from measured time.

