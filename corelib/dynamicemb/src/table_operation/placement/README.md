# Key placement

See the [batch dependencies](../../../docs/inclusive_cache.md) for how
placement hands off to value exchange. Python calls these operations from
[place_inclusive_keys](../../../dynamicemb/lookup/key_placement.py).
The three CUDA translation units register their Python bindings in
[table.cu](../table.cu). Each entry launches several kernels.

1. [storage_key_placement](storage/storage_key_placement.cu) returns the status,
   physical slot and value row of each input. [Dispatch](storage/dispatch.cuh)
   selects the probe strategy. The [storage probe](storage/probe.cuh) can run
   the [admission counter probe](counter/probe.cuh) inside the same kernel.
   Storage owns the launch order, including the separate wide-counter path.
   The fourth result owns this batch's zeroed queue counters. Pass it to cache
   placement on the same stream to include storage eviction statistics in the
   count readback. Standalone cache calls allocate their own counters. A retry
   clears refusals but preserves storage statistics.
2. [cache_key_placement](cache/cache_key_placement.cu) pins hits and reserves
   slots before replacing victims. [Publication](cache/publish.cuh) commits
   the batch or releases its reservations on refusal. The op enqueues a
   nonblocking copy of the counts and returns a [CachePlacement](cache_placement.h)
   that keeps the tensors, offsets, stream and completion event together.
3. Python calls `placement.synchronize()` before
   [compact_placement_results](compact/compact_placement_results.cu) allocates
   exact-sized outputs and builds the [work lists](compact/worklists.cuh) on
   the original stream. Publication replaces the private hit bytes with each
   key's action, so callers can reuse storage status after publication on that
   stream. Keep keys, table IDs and storage rows unchanged until compaction
   finishes. Both passes use the same block size and bit fields in
   [counts.cuh](counts.cuh). Value exchange runs downstream of placement.

## Implementation boundaries

- [KeyTable](../key_table.cuh) holds the tensors and eviction policy of one
  physical hash table. Storage, cache and the built-in counter expose it as
  `key_table`. Fetch it after expansion for each batch. Rehash creates a new
  object, while reset and in-place changes to row limits keep the same one.
  The constructor checks tensor layouts. Keep tensor shapes and backing
  allocations stable for that generation. Each launch checks the input
  device and builds short-lived views for its kernels.
- The optional `RowAllocator` groups the slot-to-row map, allocation counters
  and row limits. Cache placement uses `OverflowTable` and pin counts.
- [TableOccupancy](../table_occupancy.h) belongs to one `KeyTable`. Storage
  and counter dispatch poll the latest completed main-bucket count only when
  it affects kernel selection. One reduction and pinned host copy can be
  outstanding per table. Mutations during a copy request another sample.
  Storage placement requests a refresh even without a cache. The paired
  cache wait cancels that request only if no storage slot was added and no
  other mutation needs a refresh. CUDA graph capture defers sampling.
- Cache placement chooses sorted lookup at an estimated 95% occupancy.
  Automatic dispatch requests an asynchronous main-bucket count when the
  estimate is unknown, crosses the threshold or follows a keyed erase.
  It uses the current estimate
  immediately, defaulting to unsorted lookup when unknown. Fixed dispatch
  skips sampling. CUDA graph capture defers sampling and polling.
  The first successful placement wait adds inserts minus victims using
  counts already available for compaction. When a sample arrives, the
  estimate includes all net inserts since that snapshot. A keyed erase
  temporarily subtracts the number of requests until the next snapshot
  accounts for missing keys. Reset, bulk erase and refusal invalidate the
  estimate and discard any pending correction.
- The [storage](storage/deterministic.cuh) and [cache](cache/deterministic.cuh)
  deterministic schedules share [ordered probing](ordered_probe.cuh). The
  storage schedule groups storage and counter requests together. Its ordering
  and row assignment stay in one implementation.
- [Digest verification](digest.cuh) and [victim selection](victim_selection.cuh)
  also serve ordinary counter operations. Neither requires a deterministic
  schedule.
- [Probe status and score comparator](types.cuh) and both storage eviction headers are also used by
  the [standalone eviction fatbins](../../jit/evict_lrulfu.cu). Keep those
  dependencies free of PyTorch and pybind11.
- `dyn_emb::table` provides [key and bucket types](../types.cuh) and
  [table views and validation](../table_view.cuh) to both `dyn_emb::placement`
  and [dyn_emb::rehash](../deterministic_rehash.cu). The storage, counter and
  cache [views](views.cuh) belong to placement. Rehash can run independently
  during table expansion.
