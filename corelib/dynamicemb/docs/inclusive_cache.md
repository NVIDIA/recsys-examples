# Local inclusive cache training

Use this guide to trace a batch through `BatchedDynamicEmbeddingTablesV2`
with a GPU cache over a single local backing table group. This path supports
both sequence and pooled outputs, with or without admission. The
[prefetch dispatcher](../dynamicemb/lookup/prefetch.py) handles external
storage, NINE, direct HBM and uncached layouts separately.

The key invariant is that **the cache owns the latest value of a resident
key**, including optimizer state. Storage tracks membership and assigns
backing rows. The two indexes can evict different keys. Even when a storage
row exists, reading it directly can return stale data.

## How a batch gets its values

[Deduplication](../dynamicemb/lookup/unique.py) groups inputs by table,
sums frequencies, takes the maximum custom score per key and preserves
the reverse map to input positions. Exclude the [reserved keys](../src/table_operation/types.cuh)
`-4` through `-1` and their unsigned 64-bit representations from input.
Their output is undefined. Other negative keys such as `-5` are valid. Local
placement takes exact-sized unique keys and their table IDs. The table gate
orders growth and placement against other index mutations. Fetch each
[KeyTable](../src/table_operation/key_table.cuh) after growth because a
rehash replaces it.

```mermaid
flowchart TD
    A[Deduplicate and check growth] --> B[Place storage keys and apply admission]
    B --> C[Pin cache hits and place new keys]
    C --> D[Wait for counts and compact work lists]
    D --> E[Save victim rows and resolve writeback destinations]
    E --> F[Refill cache from backing]
    E --> G[Initialize fresh cache rows]
    E --> H[Write surviving victims to backing]
    G --> I[Optional early gather of hits and fresh rows]
    I --> J[Forward completes output]
    F --> J
    H --> K[Next dependent backing access]
    J --> L[Release pins after backward or no-grad read]
```

The arrows show dependencies for a mixed batch. Empty work lists skip their
steps. An explicit prefetch skips early gather and leaves all output reads to
forward. A background writeback can finish after forward starts.

### Admission and placement

[Admission](../dynamicemb/lookup/admission.py) applies to storage misses,
including keys that still have a trained cache row. A built-in frequency
counter can participate in storage placement. Probability admission supplies
a mask. A custom admitter or counter uses a read-only storage probe and
receives only unique misses. For LFU, a hit adds the batch frequency and an
admitted insert can start at the cumulative count. See
[score selection](../dynamicemb/score/args.py).

| Cache | Storage | Admission | Value used by this batch |
|---|---|---|---|
| Hit | Hit | Unneeded | Pin the current cache row and update the storage score once. |
| Hit | Miss | Accepted | Try to restore storage membership. Keep the trained cache row and optimizer state. |
| Hit | Miss | Rejected | Pin the existing row. A later storage miss can retry admission. |
| Miss | Hit | Unneeded | Refill the entire row from backing. |
| Miss | Miss | Accepted | Initialize a fresh cache row and reset optimizer state. |
| Miss | Miss | Rejected | Initialize only the unique embedding for this output. No slot or pin is allocated. |

Without an admitter, new keys pass admission. Admission does not guarantee
storage capacity. Placement protects this batch's hits and new keys during
victim selection. An eviction-enabled table can temporarily have cache-only
keys. Those keys have no durable backing copy.

[Key placement](../dynamicemb/lookup/key_placement.py) distinguishes a
request for eviction from its outcome. A full initial probe can still obtain
a row. With [key retention](../DynamicEmb_APIs.md#pop_evicted_keys)
enabled, only successful storage evictions enter the retained-key list.
Record changes even for an all-hit cache batch because a readmitted hit
can displace a storage key.
With `NO_EVICTION`, even after growth a single bucket can be full. A failed
admitted insert raises before cache placement. Cache refusal can also occur
when pinned entries leave no eligible slot. Other mutations may have already
succeeded. Stop training on the failed instance and restore a valid checkpoint.

### Slot, row and batch position

A unique position indexes [batch data](../dynamicemb/lookup/embedding_batch.py).
A slot identifies an entry in one hash index. A row locates its values.
Cache slots address cache rows directly. Storage uses
[RowMapping](../dynamicemb/key_value_table.py) for the entire group.

- `SLOT` uses the storage slot as the row for fixed-capacity tables.
- `INDIRECT` maintains a slot-to-row map so rehash can move keys while
  preserving value rows.
- `AUTO` selects `INDIRECT` if any table can grow or uses `NO_EVICTION`.
  Explicit `SLOT` is invalid in that case.

The [native placement guide](../src/table_operation/placement/README.md)
covers probe dispatch, occupancy sampling and ordered probing. Python waits
for the cache placement counts before it can allocate exact-sized work
lists. This wait is distinct from asynchronous occupancy sampling, unique
size discovery, growth checks and payload transfers. For reproducibility
see [deterministic mode](../DynamicEmb_APIs.md#deterministic-mode).

### Ordered placement and growth

Deterministic mode preserves first occurrence within each table during
deduplication. Storage, admission counters and cache use ordered probing.
Ordering determines which key probes first. Each key still follows its own
hash probe sequence, so subsequent lookups can reach it. For combined
LRU/LFU storage, a custom `score_function` ranks eligible victims and
physical slot order breaks ties. The counter keeps its own frequency order.

[Ordered rehash](../src/table_operation/deterministic_rehash.cu) uses old
slot order when the new bucket count is a multiple of the old count. Each
destination then has one source bucket. Otherwise it stably groups input
positions by destination in chunks and checks for overflow. Live keys move
before reclaimed rows. See the [rehash](../test/unit_tests/table_operation/test_ordered_rehash.py)
and [training replay](../test/unit_tests/lookup/test_ordered_inclusive_training.py)
tests for layout and value checks.

## When values are safe to read

The [inclusive cache path](../dynamicemb/lookup/inclusive_cache_path.py) can publish a
new key while its slot still holds the victim's values. Before overwriting it,
save the entire old row. Resolve its destination against storage **after**
storage placement. Skip the write if the victim has lost storage membership.
Fresh and readmitted rows need no immediate backing write. Eviction or flush
copies resident data back for keys that still exist in storage.

[RowExchange](../dynamicemb/state/exchange.py) moves rows between tiers.
[PrefetchExecutor](../dynamicemb/lookup/prefetch_executor.py) schedules the
exchange, [initialization](../dynamicemb/lookup/initialization.py) and gather.
Initialization produces padded rows and writes them to slots disjoint from
the refill destinations.

| Caller | Work that can overlap exchange | What forward still does |
|---|---|---|
| Forward calls prefetch | An auxiliary stream initializes fresh rows, then gathers ready rows. Optional programmatic dependent launch (PDL) submits gather on the exchange stream once fresh values are safe. | Gather pending refills and finish any pooling or conversion. |
| Explicit prefetch | Initialization can overlap exchange. With a separate ordered refill stream, later batches can place keys while values move. | Wait for this batch and read its current cache values, including earlier optimizer updates. |

Early gather uses exactly one [destination](../dynamicemb/lookup/output.py).
An eligible sequence can write directly to the final output. Pooling, dtype
conversion or rejected keys require unique embeddings first. Rejected
positions receive their initializer output separately. A direct sequence
with a communication allocator reserves its output in forward. Batches with
no cache insertions or with every row pending also gather in forward.

## Training and exclusive access

[TableRuntime](table_runtime.md) manages queued batches, cache pins,
background work and failure reporting. See the [two-stream example](table_runtime.md#streams-and-ownership)
for explicit prefetch, [exclusive access](../DynamicEmb_APIs.md#dynamicembexclusiveaccess)
for checkpoint boundaries and [performance measurements](inclusive_cache_performance.md)
for transfer settings and profiling.

## Regression coverage

At the table level, run the [storage](../test/unit_tests/table_operation/test_storage_placement.py),
[counter](../test/unit_tests/table_operation/test_counter_placement.py),
[cache](../test/unit_tests/table_operation/test_cache_placement.py) and
[ordered cache](../test/unit_tests/table_operation/test_ordered_cache_placement.py)
placement tests. The training entry point has separate tests for
[placement](../test/unit_tests/lookup/test_prefetch_placement.py),
[output and refill](../test/unit_tests/lookup/test_prefetch_output.py)
and [refusal](../test/unit_tests/lookup/test_cache_refused_insert.py).
For changes to ordering, also exercise [row exchange](../test/unit_tests/test_exchange.py),
[async erase](../test/unit_tests/erase_async/) and
[V2 training](../test/test_batched_dynamic_embedding_tables_v2.py).
