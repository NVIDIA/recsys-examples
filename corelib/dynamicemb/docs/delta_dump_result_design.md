# Incremental dump and DeltaDumpResult

[`incremental_dump`](../DynamicEmb_APIs.md#incremental_dump) returns one
`DeltaDumpResult` per embedding collection, keyed by its module path.
Finish the [training interval](table_runtime.md#ending-a-training-interval)
before calling it. Entry waits for submitted table work, including async
erase and background writes. A dump also consumes removal records for the
selected tables. Store the result if more than one consumer needs it.

## Selecting tables and rows

Pass an integer threshold for all tables, or a mapping from collection
paths to table names and thresholds. The module emits rows meeting the
threshold. A timestamp column selects recent touches. Without one the
threshold is an absolute score, such as an LFU count. The module flushes
local cache values for surviving storage keys before scanning storage.
A table with `NO_EVICTION` in its strategy is skipped with a
warning and keeps its pending removal records. Use a full checkpoint for
these tables.

With `pg=None`, each rank gets its own local delta. With a group, participating
ranks gather aligned columns. The table's shard group determines ownership
and slot numbering even when the gathering group is different. A gathered
delta can be passed to all matching replica ranks. Keep a local delta on
its source shard.

## Column alignment

[DeltaDumpResult](../dynamicemb/incremental_dump.py) uses parallel lists.
Index `i` identifies the same table in every list. Within a table, the
N entries in `keys[i]` index the rows in the value, optimizer, score and
slot columns. The two removal lists have independent lengths.

| Field | Contents for one table |
|---|---|
| `table_names` | Logical table name |
| `keys` and `values` | Selected keys and their embedding vectors on the host |
| `optimizer_states` | State at checkpoint width, or `None` for a stateless optimizer such as SGD |
| `scores` | Score columns in configured order. Timestamps travel as ages for rebasing on the replica. |
| `evicted_keys` | Storage replacements recorded with `evicted_item_mode=RETAIN_KEY`, otherwise `None` |
| `erased_keys` | Keys removed by explicit erases that requested retention |
| `meta` | Alignment, table layout, shard identity and replay information |

## Layout and replay metadata

[The slot encoder](../dynamicemb/state/value_rows.py) uses the resolved
value row mapping. Each `meta[i]["slot_index"]` is an int64 host tensor.

| Storage | Shape | Representation |
|---|---|---|
| Single tier, `SLOT` | `[N]` | The key slot also addresses its value row. |
| Single tier, `INDIRECT` | `[N, 2]` | Column 0 holds the key slot and column 1 the independent value row. |
| Hybrid | `[N]` | Bit 63 selects HBM (0) or host (1). The lower 63 bits hold the tier-local slot. |

`current_capacity`, `row_capacity`, `bucket_capacity`, `num_scores` and
`table_options` describe the source layout. `world_size` is the number of
shards for this table. `shard_index` and `shard_ranks` identify its source.
`current_score` provides the score boundary for the next window.

For `INDIRECT`, `num_rows` carries the number of rows handed out on each
source rank. The largest changed row alone cannot recover that counter.
`erased_slot_index` identifies reclaimed slots per source rank, including
their row IDs where applicable. A retained erase followed by an insert in
the same window is applied in that order on the replica.

## Removal records and recovery

A slot overwrite reproduces an eviction in storage. A cached replica also
needs the displaced keys to invalidate stale cache entries. Enable
[eviction retention](../DynamicEmb_APIs.md#pop_evicted_keys) for that use.
Explicit erases require their own per-call retention. Standalone
`pop_evicted_keys` and `pop_erased_keys` drain the same records that an
incremental dump would consume.

An untracked erase, including a score scan that removes a key, sets
`erase_untracked`. A later dump cannot recover the missing removal history.
[Replay](replay_increment_design.md) rejects such a delta. Start a new
chain from a full checkpoint after rebuilding a consistent source and
replica. A layout change such as growth also requires a compatible base.

See [module tests](../test/unit_tests/incremental_dump/test_batched_dynamicemb_tables.py),
[distributed tests](../test/unit_tests/incremental_dump/test_distributed_dynamicemb.py)
and [mapping and replay tests](../test/unit_tests/incremental_dump/test_replay_increment.py).
