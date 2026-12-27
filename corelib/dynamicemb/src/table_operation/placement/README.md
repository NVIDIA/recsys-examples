# Key placement

Start at [prefetch_inclusive_cache_path](../../../dynamicemb/lookup/inclusive_cache_path.py).
The three CUDA translation units register their Python bindings in
[table.cu](../table.cu). Each entry launches several kernels.

1. [storage_key_placement](storage/storage_key_placement.cu) returns the status,
   physical slot and value row of each input. [Dispatch](storage/dispatch.cuh)
   selects the probe strategy. The [storage probe](storage/probe.cuh) can run
   the [admission counter probe](counter/probe.cuh) inside the same kernel.
   Storage owns the launch order, including the separate wide-counter path.
2. [cache_key_placement](cache/cache_key_placement.cu) pins hits and reserves
   slots before replacing victims. [Publication](cache/publish.cuh) commits
   the batch or releases its reservations on refusal. The op enqueues a
   nonblocking copy of the counts and returns a [CachePlacement](cache_placement.h)
   that keeps the tensors, offsets, stream and completion event together.
3. Python calls `placement.synchronize()` before
   [compact_placement_results](compact/compact_placement_results.cu) allocates
   exact-sized outputs and builds the [work lists](compact/worklists.cuh) on
   the original stream. Both passes use the same block size and bit fields in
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
  Storage and counter dispatch query the existing Python load factor tracker
  lazily. Its callback retains the tracker and bucket sizes without retaining
  the Python table. Cache dispatch still receives a per-batch sorting hint.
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
