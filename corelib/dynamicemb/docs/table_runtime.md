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
[PrefetchState](../dynamicemb/lookup/prefetch.py). For generic storage,
placement happens in forward. Only inline prefetch can gather output early.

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
the consumer stream before the loop. Set `DYNAMICEMB_PREFETCH_REFILL_STREAM=1`
before table construction to run host refills on a separate stream.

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
across threads and streams. Consecutive placements using the same ordered
refill stream can wait only for the previous metadata. The refill stream
serializes backing transfers and joins initialization before recording
each batch's readiness. Other table users wait for the full access event.
A separate cache backward gate orders optimizer updates to pinned cache
rows, allowing later placement to proceed. See the
[local inclusive path](inclusive_cache.md) for the victim snapshot and
output dependencies.

| Operation | Ordering and caller obligations |
|---|---|
| Growth and placement | Enter the table gate. Recheck a size snapshot if another operation changed metadata. Growth can replace the key map. |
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

The runtime starts recording failures when a submission can mutate state.
Read-only validation before that point can be retried. A failed stream
handoff can leave an explicitly prefetched batch queued. Inline output that
was gathered early cannot safely be reused after intervening updates.
After mutation or ownership transfer, the runtime retains the first
failure. Restore a known good checkpoint into a new instance. Exclusive
access waits for outstanding producers even on failure and offers no
rollback of table mutations or files.

The [lifetime tests](../test/unit_tests/test_no_grad_slot_lifetime.py)
cover pin release without backward. The [runtime tests](../test/unit_tests/test_table_runtime.py)
exercise handoff failures, repeated backward, nested access and background
errors. See also [async erase](async_erase_design.md) and
[checkpoint loading](../DynamicEmb_APIs.md#dynamicembload).
