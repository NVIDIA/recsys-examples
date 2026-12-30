# Replaying an incremental dump

Use [replay_increment](../DynamicEmb_APIs.md#replay_increment) on a replica
derived from the source and updated only by its deltas. Replay can replace
a slot occupied by an unrelated key on an independently trained model.
Finish the [training interval](table_runtime.md#ending-a-training-interval)
before replay. The model API enters local exclusive access.

## What travels with a key

[DeltaDumpResult](delta_dump_result_design.md) keeps the key, embedding,
optimizer state, score words and source slot aligned. The two removal
lists have independent lengths. A delta uses checkpoint widths, so a
rowwise Adagrad accumulator needs only one scalar even if its runtime
storage is padded. Timestamp columns travel as ages and are rebased against
the destination clock. Other score columns travel verbatim.

`ReplayContent.ALL` restores both scores and optimizer state by default.
Without `SCORE` a restored key receives a fresh score under the destination
policy. Without `OPTIMIZER_STATE` it keeps its optimizer state only if it
already occupies the target slot. Omitting either can change subsequent
training or eviction. The source skips tables with `NO_EVICTION` and
replay rejects a delta that names one.

## Checking compatibility

The target has to find each key by probing its home bucket. Its hash,
distribution and physical geometry must therefore map that key to the
bucket containing the source slot. With `hash_bucket`, this also depends on
the [global bucket layout](global_bucket_layout_design.md).

[Replay planning](../dynamicemb/batched_dynamicemb_tables.py) checks all
selected tables in a module before applying any of them. It validates
capacities, bucket width, global layout, distribution, shard count,
embedding dimensions, storage kind, number of score columns and their
configured order. Reversing a pair of score columns changes its meaning
even when the internal physical layout is identical.

The resolved mapping must match. The presence of `num_rows` distinguishes
independent rows from direct indexing. A source using `AUTO` can replay
into explicit `INDIRECT` if both resolved to independent rows. Validation
also checks column shapes and the state width needed by the requested
`ReplayContent`. A validation error leaves that module's replay unapplied.
Previous modules might have completed. An error during device writes can
leave partial updates and requires recovery from a known good base.

### Slot encoding

[The encoder](../dynamicemb/state/value_rows.py) emits `[N]` int64 slots
for `SLOT` and `[N, 2]` int64 (slot, row) pairs for `INDIRECT`. The latter
restores the source rank's `num_rows` counter, including rows absent from
the changed keys. Hybrid storage uses bit 63 to select the tier and bits
0–62 for the tier-local slot.

### Key-level enforcement

The [scatter kernel](../src/table_operation/kernels.cuh) writes each key
directly to its source slot. It assumes the replica has followed one source
and each delta targets distinct slots. It does not search for or reclaim a
second copy of the key elsewhere in the bucket. Matching layout metadata
alone cannot guarantee that two independently trained tables are aligned.

1. Reject reserved keys, out-of-range slots and slots outside the key's
   home bucket. Each rejected input keeps `status[i] = -1`.
2. Try to lock the specified slot once. A locked slot or a failed lock
   indicates conflicting access and also leaves a negative status.
3. Write scores and digest, then release the slot with the incoming key.
   Increment the bucket size only when replacing an invalid key. Return the
   slot in `status[i]` and record whether the old key matched in `same_key[i]`.

[Replay](../dynamicemb/checkpoint/state_replay.py) raises on any negative
status. Other slots may already have changed. On success it installs the
indirect row mapping where required, then writes the values.

## Value writes and optimizer state

Replay always writes the embedding. For an optimizer with per-row state,
`ReplayContent.OPTIMIZER_STATE` controls what happens to the rest of the row.

| Replay option | Optimizer state |
|---|---|
| Included | Require the expected checkpoint width and convert to runtime width with `states_from_checkpoint`. |
| Omitted, same key in the slot | Write only the embedding and preserve the existing state. |
| Omitted, new occupant | Initialize the state so the key cannot inherit another key's moments. |

## Sharding and removals

[OwnershipRule](../dynamicemb/key_ownership.py) filters upserts and removal
lists to the current shard using the target's ownership rule. Shard counts
refer to the table's shard group, which can be smaller than the world with
table-row-wise sharding. Negative int32 keys are sign-extended to int64
before ownership is computed. Multi-rank `continuous` sharding is unsupported.

The delta's scope depends on how it was dumped: `incremental_dump(..., pg)`
all-gathers, so every rank holds the *global* delta and the filter hands each
rank its share; `pg=None` leaves each rank holding only its own keys, so that
delta belongs on the rank that produced it (elsewhere the filter drops all of it,
reported as `skipped` rather than as an error).

**The world size must match.** `meta["world_size"]` is compared with the
target's and a difference is rejected, so replay never reshards. It cannot: a
`slot_index` names a position inside *one rank's* table and carries no rank of
its own, and the delta is all-gathered, so it holds every source rank's keys
each with its own rank-local slot. Shrink 8 ranks to 4 and target rank 0 takes
both source rank 0's and source rank 4's keys — two independent slot spaces of
the same size, collapsed onto one table where a pair that shared a slot number
now shares a slot, one silently overwriting the other. (The `current_capacity`
check forbids growing the target to compensate, and would not fix the collision
anyway.) Reshard by loading a full checkpoint instead.

Within a fixed world, ownership is still recomputed from the key rather than
read off the delta's ordering, which is what lets one globally gathered delta be
handed to every rank unchanged. `world_size == 1` skips filtering entirely.

**Removals.** Replay applies retained explicit erases before it restores
reclaimed slots and writes upserts. If the same key was erased and reinserted
during one window, the upsert wins. The target restores reclaimed slots even
for keys it never saw. A delta with `erase_untracked` is rejected.

Storage replacement already occurs when the target writes the incoming
slot. The source records evictions only when `evicted_item_mode=RETAIN_KEY`.
Explicit erase retention is chosen per call. In hybrid storage only the
last tier reports evictions, while explicit erases can affect both tiers.

## Cache interaction

For a local inclusive cache, replay validates the module, flushes resident
values to their surviving backing rows, then validates again. After applying
each table it invalidates the upserted, erased and reported evicted keys in
cache. Enable eviction retention at the source so a replica can also drop
cached copies of displaced keys. A source configured to discard eviction
records cannot identify those keys for the replica.

## Regression coverage

The [replay tests](../test/unit_tests/incremental_dump/test_replay_increment.py)
cover layout changes, score order, state restoration, retained erases,
reclaimed rows, invalidation of cached victims, and validation before and
after flush. The [distributed tests](../test/unit_tests/incremental_dump/test_distributed_dynamicemb.py)
cover gathered deltas and rank ownership. For full checkpoints use
[DynamicEmbLoad](../DynamicEmb_APIs.md#dynamicembload).
