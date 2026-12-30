# Training batches and table access

Each `BatchedDynamicEmbeddingTablesV2` owns a [TableRuntime](../dynamicemb/state/table_runtime.py).
The training loop decides when to stop accepting input and when to consume
the last batch. The runtime tracks batches, orders CUDA work and waits for
submitted operations at a checkpoint or reset boundary.

## Lifetime of a batch

```mermaid
stateDiagram-v2
    [*] --> Queued: prefetch submits work
    Queued --> Active: forward takes the oldest batch
    Active --> Finished: no-grad read releases pins
    Active --> Finished: backward submits update and releases pins
    Finished --> [*]
```

When forward finds an empty queue it runs prefetch inline. An explicit
prefetch saves the deduplicated inputs, offsets and a readiness event in
[PrefetchState](../dynamicemb/lookup/prefetch.py). For host-only DDR and
hybrid storage, it also keeps the per-table unique counts. Forward checks
capacity under the table gate immediately before lookup and insertion.
This lets a second queued batch account for the first batch's inserts.
Only inline prefetch can gather output early.

| Host submission | Queued batches | Active batches |
|---|---:|---:|
| Prefetch A, then B | 2 | 0 |
| Forward A with gradients | 1 | 1 |
| Backward A | 1 | 0 |
| Forward B under `torch.no_grad()` | 0 | 0 |

The counters are available as `tables.runtime.num_queued_batches` and
`tables.runtime.num_active_batches`. Both can reach zero while the GPU or
a background writer is still busy. Keep each batch's keys and bag boundaries
consistent with prefetch order and its offsets unchanged until the last use.

A training forward owns one [table backward](../dynamicemb/batched_dynamicemb_function.py).
Combine losses into one backward even when retaining the autograd graph.
Dropping a graph leaves its batch active. Cache and direct HBM layouts can
have several forwards awaiting backward. Generic storage updates a private
copy of each row, so finish the previous backward before the next training
forward. It can queue the next prefetch in the meantime.

## Streams and ownership

For a local inclusive cache, the following example queues two batches on a
producer stream. Run it on the tables' CUDA device. Inputs are produced on
the consumer stream before the loop. Explicit host refills run on a separate
stream by default. Set `DYNAMICEMB_PREFETCH_REFILL_STREAM=0` before table
construction to order them on the producer.

```python
consumer = torch.cuda.current_stream()
producer = torch.cuda.Stream()
batches = [(indices_a, offsets_a), (indices_b, offsets_b)]
producer.wait_stream(consumer)
with torch.cuda.stream(producer):
    for indices, offsets in batches:
        tables.prefetch(indices, offsets, forward_stream=consumer)

for indices, offsets in batches:
    output = tables(indices, offsets)
    output.sum().backward()

with tables.exclusive_access():
    tables.flush()
```

Omit `forward_stream` when prefetch and forward share a stream. If they
differ, pass the consumer and keep input tensors alive until the producer
has used them. Forward waits for its own batch's event. A CUDA stream wait
orders execution, while `record_stream` prevents the allocator from recycling
storage still in use. Order dependent reads after updates on the same
stream or add an explicit dependency between them.

The [table gate](../dynamicemb/state/table_access.py) orders submissions
across threads and streams. It tracks two completion events. The producer
event covers the last table operation on the submitting stream or a later
table size read. The access event also joins the refill for that table
operation. Consecutive placements on the same refill stream need only the
producer event because the stream already orders the transfers.

For direct HBM and cache placement, `submit_table_size_read()` queues a
copy of key and row counts to the CPU before deduplication. The copy can
overlap refill. Deduplication's existing CPU wait covers the copy. Under the gate,
`is_table_size_read_current()` compares event identity to detect another
read or access since sampling. Placement refreshes stale counts before
deciding whether to grow. An erase or a change of refill stream waits for
both the previous access and any subsequent size read.

For local inclusive caching, the runtime holds an immutable `PrefetchConfig`
and a set of `PrefetchStreams` bound to the cache device. Configuration is
read once at construction. Each CUDA stream is created on first use and
reused across batches. Refill scheduling, initialization, CPU gather,
H2D copies and victim writeback use separate nonblocking streams outside
the PyTorch stream pool. This keeps a background writer from taking the
training or prefetch stream when the pool wraps around. The executor
checks refill eligibility on each call,
including whether CUDA graph capture is active.

A separate cache backward gate orders optimizer updates to pinned cache
rows, allowing later placement to proceed. See the
[local inclusive path](inclusive_cache.md) for the victim snapshot and
output dependencies.

| Operation | Ordering and caller obligations |
|---|---|
| Growth and placement | Enter the table gate. Refresh sampled sizes if another operation intervened. Growth can replace the key map. |
| Backward | Keep pins through the last update. Direct HBM refreshes slots after rehash under the table gate before unpinning. |
| Async erase | Acquire the table gate per chunk. Wait on the handle before standalone evaluation or reading removal records. |
| Flush and evaluation | Join table access and local cache backward in that order. Flush writes back values for surviving storage members and keeps cache entries. |
| Local inclusive cache reset | Enter exclusive access, flush and clear the cache. A cache-only key has no backing row to restore. |
| Dump, load, export, incremental dump and replay | Finish the training pipeline first. The V2 entry points acquire exclusive access. |

## Ending a training interval

1. Stop supplying inputs at the next save, evaluation or end-of-training
   boundary. Consume all prefetched batches and finish each pending backward.
   The [HSTU trainer](../../../examples/hstu/training/trainer/training.py)
   limits lookahead by slicing its input and runs each slice to exhaustion.
2. Call a single maintenance operation directly. For multiple operations or
   an external save that must wait for tables, use
   [DynamicEmbExclusiveAccess](../DynamicEmb_APIs.md#dynamicembexclusiveaccess).
   Entry waits for erase and host writeback outside the gates, synchronizes
   once per affected device and reserves the tables. It leaves cache contents
   in place. Explicitly flush if the next reader needs backing values.
3. With an explicit process group, every rank enters in the same order,
   including ranks without tables. The entry vote propagates local errors
   before checkpoint work starts. Use the same model, group, thread and
   CUDA stream for nested access. Coordinate failures during the body
   before starting the next collective.

## Recovery

If entry reports missing forwards or backwards, finish them and retry.
Waiting for CUDA alone cannot execute missing Python calls. A rejected
second forward on generic storage leaves its queued batch intact.

The runtime records the first exception inside a submission. This includes
prefetch setup and queue insertion, forward stream handoff, backward,
flush, cache reset and checkpoint loading. Even a failure during the
first shard's validation stops further use of that table. Restore a known
good checkpoint into a new instance. Exclusive access waits for outstanding
producers even on failure and offers no rollback of table mutations or files.

The [lifetime tests](../test/unit_tests/test_no_grad_slot_lifetime.py)
cover pin release without backward. The [runtime tests](../test/unit_tests/test_table_runtime.py)
exercise handoff failures, repeated backward, nested access and background
errors. See also [async erase](async_erase_design.md) and
[checkpoint loading](../DynamicEmb_APIs.md#dynamicembload).
