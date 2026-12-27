# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import abc
import enum
import functools
import os
import warnings
from typing import Any, Dict, Iterator, List, NamedTuple, Optional, Tuple

import numpy as np
import torch
import torch.distributed as dist
from dynamicemb.dynamicemb_config import dtype_to_bytes
from dynamicemb.key_ownership import OwnershipRule, murmur3_hash_64bits
from dynamicemb.load_factor import AsyncLoadFactorTracker
from dynamicemb.score.args import ScoreArg  # noqa: F401 (re-exported)
from dynamicemb.score.spec import (  # noqa: F401 (re-exported)
    ScoreSpec,
    score_policy_num_scores,
)
from dynamicemb.types import KEY_TYPE, SCORE_TYPE, MemoryType, torch_dtype_to_np_dtype
from dynamicemb_extensions import (
    EvictionPolicy,
    KeyTable,
    OverflowTable,
    RowAllocator,
    ScorePolicy,
    bucketize_keys,
    device_timestamp,
    table_collect_reclaimed_rows,
    table_copy_score_blocks,
    table_count_matched,
    table_erase,
    table_erase_by_score,
    table_export_batch,
    table_gather_score_blocks,
    table_insert,
    table_insert_and_evict,
    table_insert_collect_evicted,
    table_lookup,
    table_partition,
    table_place_reclaimed_rows,
    table_rehash_ordered,
    table_resolve_rows,
    table_restore_reclaimed_slots,
    table_scatter_keys_at_slots,
    table_scatter_score_blocks,
    table_update_counter_with_layout,
)


@enum.unique
class ProbingType(enum.Enum):
    LINEAR = "linear"
    CHAINED = "separate_chain"


@enum.unique
class ReductionType(enum.Enum):
    LINEAR = "linear"
    DOUBLY_LINKED = "doubly_linked"


class ScoredHashTable(abc.ABC):
    """
    Multiple scores are supported.
    If a hash collision cannot be resolved during insertion, the key with the lower score will be evicted.
    The value of the table is the index/ID of each key in the table， which is read-only.
    """

    @property
    @abc.abstractmethod
    def key_type(self) -> torch.dtype:
        """
        Return the key type.
        """

    @property
    def index_type(self) -> torch.dtype:
        """
        Return the index type.
        """
        return torch.int64

    @property
    @abc.abstractmethod
    def score_specs(
        self,
        score_names: List[str] = None,
    ) -> List[ScoreSpec]:
        """
        Return the score specifics.
        """

    @property
    def result_type(self) -> torch.dtype:
        """
        Return the insert-result type.
        """
        return torch.uint8

    @abc.abstractmethod
    def lookup(
        self,
        keys: torch.Tensor,
        table_ids: torch.Tensor,
        score: ScoreArg,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Lookup keys in the table.
        Args:
            keys: input keys tensor.
            table_ids: int32 tensor of same length as keys, identifying which logical table each key belongs to.
            score: score argument.
        Returns:
            (score_out, founds, indices)
        """

    @abc.abstractmethod
    def insert(
        self,
        keys: torch.Tensor,
        table_ids: torch.Tensor,
        score: ScoreArg,
        insert_results: Optional[torch.Tensor] = None,
        score_out: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Keys have to be unique.
        Args:
            table_ids: int32 tensor of same length as keys, identifying which logical table each key belongs to.
        Returns:
            indices
        If score_out is provided (caller-allocated int64 tensor), it is filled with output scores.
        """

    @abc.abstractmethod
    def insert_and_evict(
        self,
        keys: torch.Tensor,
        table_ids: torch.Tensor,
        score: ScoreArg,
        insert_results: Optional[torch.Tensor] = None,
        score_out: Optional[torch.Tensor] = None,
    ) -> Tuple[
        torch.Tensor, int, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor
    ]:
        """
        Keys have to be unique.
        Args:
            table_ids: int32 tensor of same length as keys, identifying which logical table each key belongs to.
        Returns:
            (indices, num_evicted, evicted_keys, evicted_indices, evicted_scores, evicted_table_ids)
        If score_out is provided (caller-allocated int64 tensor), it is filled with output scores.
        """

    @abc.abstractmethod
    def erase(
        self,
        keys: torch.Tensor,
        table_ids: torch.Tensor,
    ) -> None:
        """
        Erase Keys
        Args:
            table_ids: int32 tensor of same length as keys, identifying which logical table each key belongs to.
        """

    @abc.abstractmethod
    def load(
        self,
        key_file: str,
        score_files: Dict[str, str],
        table_id: Optional[int] = None,
        dist_type: Optional[str] = None,
        shard_index: Optional[int] = None,
        num_shards: Optional[int] = None,
        global_capacity: Optional[int] = None,
        bucket_capacity: Optional[int] = None,
    ) -> None:
        """
        Load keys and scores from input file path.

        Args:
            key_file (str): the file path of keys.
            score_files: Dict[str, str]: Dict from score name to score file path.
            dist_type (Optional[str]): the key -> rank rule the file's keys were
                distributed by, consulted only when the world size is > 1.
                ``None`` keeps every key: a table loaded on its own, outside any
                sharding, has no rule to apply. Optional here and required on
                :class:`~dynamicemb.types.Counter` because a table can be loaded
                standalone and a counter cannot.
        """

    @abc.abstractmethod
    def dump(
        self,
        key_file: str,
        score_files: Dict[str, str],
        table_id: Optional[int] = None,
    ) -> None:
        """
        Dump keys and scores to output file path.

        Args:
            key_file (str): the file path of keys.
            score_files: Dict[str, str]: Dict from score name to score file path.
            table_id (Optional[int]): if provided, only dump the specified table.
        """

    @abc.abstractmethod
    def incremental_dump(
        self,
        score_threshold: Dict[str, int],
        table_id: int,
        batch_size: int = 65536,
        pg: Optional[dist.ProcessGroup] = None,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """
        Dump incremental keys and scores into cpu tensors.

        Args:
            score_threshold (Dict[str, int]): input threshold of each score.
            table_id (int): the logical table to dump.
            batch_size (int): the batch size when scan the table.
            pg (Optional[dist.ProcessGroup]): process group.

        Returns:
            out_key (torch.Tensor): output tensor of keys
            out_scores (Dict[str, torch.Tensor]): output tensors of scores.
        """

    @abc.abstractmethod
    def reset(self) -> None:
        """
        Reset the table.
        """

    @abc.abstractmethod
    def capacity(self, table_id: Optional[int] = None) -> int:
        """
        Return the capacity of the table, or a specific logical table.
        """

    @abc.abstractmethod
    def size(self, table_id: Optional[int] = None) -> int:
        """
        Return the size of the table, or a specific logical table.
        """

    @abc.abstractmethod
    def load_factor(self) -> float:
        """
        Return the load factor of the table.
        """

    @abc.abstractmethod
    def memory_usage(self, mem_type=MemoryType.DEVICE) -> int:
        """
        Get the consumption of a specific memory type.

        Args:
            mem_type (MemoryType): the specific memory type, default to MemoryType.DEVICE.
        """


def uint64_to_int64(x):
    return x if x < (1 << 63) else x - (1 << 64)


class _WaveEvictions(NamedTuple):
    count: torch.Tensor
    keys: torch.Tensor
    table_ids: torch.Tensor

    def append(
        self, count: torch.Tensor, keys: torch.Tensor, table_ids: torch.Tensor
    ) -> None:
        # Each wave reserves at most one victim per input. Copy its entire
        # buffer, then advance only by the valid prefix. The next wave can
        # overwrite the unused tail without reading the count on the host.
        positions = torch.arange(keys.numel(), device=keys.device) + self.count
        self.keys.view(torch.int64).index_copy_(0, positions, keys.view(torch.int64))
        self.table_ids.index_copy_(0, positions, table_ids)
        self.count.add_(count)


def _changes_occupancy(method):
    """Invalidate the cached occupancy after a key mutation."""

    @functools.wraps(method)
    def wrapper(self, *args, **kwargs):
        self.invalidate_occupancy()
        return method(self, *args, **kwargs)

    return wrapper


class LinearBucketTable(ScoredHashTable):
    def __init__(
        self,
        capacity: List[int],
        score_specs: List[ScoreSpec],
        key_type: torch.dtype = torch.int64,
        bucket_capacity: Optional[int] = None,
        device: torch.device = None,
        enable_overflow: bool = False,
        eviction_policy: Optional[EvictionPolicy] = None,
        use_rows: bool = False,
        global_capacities: Optional[List[Optional[int]]] = None,
        use_ref_counter: bool = True,
    ):
        """
        Args:
            capacity: List of capacities, one per logical table.
            global_capacities: per logical table, the row capacity of the whole
                table across every shard, or ``None`` / ``0`` for "this table's
                own capacity". When set, a key's bucket is
                ``(hash % global_capacity) // bucket_capacity % num_buckets``
                instead of ``(hash % capacity) // bucket_capacity``, so the
                keys that share a bucket do not depend on how many shards the
                table is split over (see ``LinearBucketTable::home_bucket`` in
                ``src/table_operation/types.cuh``). Must be a multiple of the
                bucket capacity and at least the table's own capacity.
            score_specs: List of ScoreSpec (currently only one is supported).
            eviction_policy: Bound two-column ranker, shared across rehash.
                If omitted, two-column tables evict by frequency then timestamp.
            key_type: key data type, torch.int64 or torch.uint64.
            bucket_capacity: number of slots per bucket (default 128).
            device: CUDA device.
            enable_overflow: when True, allocate a per-table overflow buffer
                (capacity = 3 * bucket_capacity) and a per-slot reference counter.
            use_rows: when True, every slot owns a value row kept in ``rows_``
                and the indices this table hands out are rows, not hash slots
                (see :meth:`_rows_of`). The first key to occupy a slot takes the
                next row of its table; later occupants -- the key that evicts
                it, or the one that reuses it after an erase -- inherit that
                row, so a rehash can carry rows along instead of moving values.
                Meant for tables that grow and keep every key's value (storage);
                a cache never rehashes, and its reference counters are keyed by
                the same index its values use, so it keeps slot == row and
                ``enable_overflow`` is not supported together with this.
            use_ref_counter: when False, no per-slot reference counter is
                allocated (``_ref_counter`` is ``None``): nothing pins a slot, so
                the evict kernels skip their counter check and
                :meth:`increment_counter` / :meth:`decrement_counter` raise. For
                a table whose slots are never pinned -- the backing storage under
                a cache, where the cache's counters do the pinning -- and so it
                does not pay 4 bytes per slot. ``enable_overflow`` needs it.
        """
        self.device = (
            device
            if device is not None
            else torch.device("cuda", torch.cuda.current_device())
        )

        # key type
        self.key_type_ = key_type
        accepted_key_types = {torch.int64, torch.uint64}
        assert (
            key_type in accepted_key_types
        ), "Only accept 64 bits integer as key's type."

        # score type
        # A ScoreSpec may occupy more than one physical score word: the LRU_LFU
        # policy is a single spec that spans two AoS words per key -- word 0 is a
        # last-access timestamp (used only for time-based incremental dump) and
        # word 1 is the frequency, which drives eviction. Every other policy is a
        # single word. The number of score *words* (num_scores_) is therefore the
        # sum of each spec's word count, which can exceed the number of specs.
        assert len(score_specs) == 1, "Only a single ScoreSpec is supported."
        self.score_specs_ = list(score_specs)
        assert (
            self.score_specs_[-1].is_reduction is True
        ), "The last score column must be the reduction (eviction) score."
        accepted_score_types = {torch.uint64}
        self.score_types_ = []  # one entry per physical score word
        self.score_names_ = []  # one entry per ScoreSpec
        for score_spec in self.score_specs_:
            assert (
                score_spec.dtype in accepted_score_types
            ), "Only accept 64 bits unsigned integer as score's type."
            self.score_types_.extend(
                [score_spec.dtype] * score_policy_num_scores(score_spec.policy)
            )
            self.score_names_.append(score_spec.name)

        if len(self.score_types_) == 2:
            if eviction_policy is None:
                from dynamicemb.score.jit import make_eviction_policy

                eviction_policy = make_eviction_policy(device=self.device)
            else:
                with torch.cuda.device(self.device):
                    if eviction_policy.device_index != torch.cuda.current_device():
                        raise ValueError("EvictionPolicy belongs to another CUDA device")
        elif eviction_policy is not None:
            raise ValueError("EvictionPolicy requires a two-column LRU_LFU table")
        self.eviction_policy_ = eviction_policy

        # digest type
        self.digest_type_ = torch.uint8

        # capacity & bucket capacity
        if bucket_capacity is None:
            bucket_capacity = 128

        assert (
            isinstance(capacity, list) and len(capacity) >= 1
        ), "capacity must be a non-empty list of ints (one per logical table)."

        max_load_bytes = 16
        digest_load_dim = max_load_bytes // dtype_to_bytes(self.digest_type_)
        if bucket_capacity % digest_load_dim == 0:
            self.bucket_capacity_ = bucket_capacity
        else:
            self.bucket_capacity_ = (
                (bucket_capacity + digest_load_dim - 1) // digest_load_dim
            ) * digest_load_dim

        if self.bucket_capacity_ != bucket_capacity:
            warnings.warn(
                f"Bucket capacity is rounded from {bucket_capacity} to {self.bucket_capacity_}.",
                UserWarning,
            )

        # storage
        self.fileds_type_ = [self.key_type_, self.digest_type_] + self.score_types_
        self.fields_byte_ = [dtype_to_bytes(x) for x in self.fileds_type_]

        # Multi-table: compute per-table bucket counts and offsets
        self.num_tables_ = len(capacity)
        self.per_table_num_buckets_: List[int] = []
        self.per_table_capacity_: List[int] = []
        bucket_offset_list = [0]
        for cap in capacity:
            nb = (cap + self.bucket_capacity_ - 1) // self.bucket_capacity_
            self.per_table_num_buckets_.append(nb)
            self.per_table_capacity_.append(nb * self.bucket_capacity_)
            bucket_offset_list.append(bucket_offset_list[-1] + nb)

        self.num_buckets_ = bucket_offset_list[-1]
        self.capacity_ = self.num_buckets_ * self.bucket_capacity_

        self.table_bucket_offsets_ = torch.tensor(
            bucket_offset_list, dtype=torch.int64, device=self.device
        )
        self.table_bucket_offsets_cpu_ = self.table_bucket_offsets_.cpu()

        total_input_capacity = sum(capacity)
        if self.capacity_ != total_input_capacity:
            warnings.warn(
                f"Table total capacity is rounded from {total_input_capacity} to {self.capacity_}.",
                UserWarning,
            )

        # Whole-table capacities for the global bucket map; 0 means "own
        # capacity", which the kernels treat as today's arithmetic.
        if global_capacities is None:
            global_capacities = [None] * self.num_tables_
        if len(global_capacities) != self.num_tables_:
            raise ValueError(
                f"global_capacities has {len(global_capacities)} entries for "
                f"{self.num_tables_} tables"
            )
        self.global_capacities_: List[int] = []
        for t, gc in enumerate(global_capacities):
            gc = int(gc) if gc else 0
            if gc:
                if gc % self.bucket_capacity_ != 0:
                    raise ValueError(
                        f"global_capacities[{t}]={gc} is not a multiple of "
                        f"bucket_capacity {self.bucket_capacity_}"
                    )
                if gc < self.per_table_capacity_[t]:
                    raise ValueError(
                        f"global_capacities[{t}]={gc} is smaller than the "
                        f"table's own capacity {self.per_table_capacity_[t]}"
                    )
                if gc == self.per_table_capacity_[t]:
                    # A single shard: the whole table is this table, and the
                    # formula with its own capacity is the same arithmetic.
                    gc = 0
            self.global_capacities_.append(gc)
        self.table_global_capacities_: Optional[torch.Tensor] = (
            torch.tensor(self.global_capacities_, dtype=torch.int64, device=self.device)
            if any(self.global_capacities_)
            else None
        )

        self.storage_bytes_ = (
            sum(self.fields_byte_) * self.bucket_capacity_ * self.num_buckets_
        )
        self.table_storage_ = torch.empty(
            self.storage_bytes_, dtype=torch.uint8, device=self.device
        )

        self.keys_, self.digests_, *self.scores_list = table_partition(
            self.table_storage_,
            self.fileds_type_,
            self.bucket_capacity_,
            self.num_buckets_,
        )
        self._init_table(self.keys_, self.scores_list, self.digests_)

        self.bucket_sizes = torch.zeros(
            self.num_buckets_, dtype=torch.int32, device=self.device
        )
        # How many slots hold a key, as far as the host knows (None: not known),
        # and whether it was read from the device while the table was that full.
        # See ``nearly_full``.
        self._occupied: Optional[int] = None
        self._full_checked = False
        self._load_factor_tracker = AsyncLoadFactorTracker()

        # Value rows: one int64 per slot, -1 until a key first occupies it.
        self.use_rows_ = use_rows
        if self.use_rows_:
            assert (
                not enable_overflow
            ), "use_rows is for storage tables; a cache (overflow) keeps slot == row."
            self.rows_ = torch.full(
                (self.capacity_,), -1, dtype=torch.int64, device=self.device
            )
            self.row_counters_ = torch.zeros(
                self.num_tables_, dtype=torch.int64, device=self.device
            )
            # Rows a table's value buffer has. A slot is never more than one row
            # of its own, so the table's capacity is the most that can be handed
            # out; a buffer that is smaller says so through ``set_row_limits``.
            self.row_limits_ = torch.tensor(
                self.per_table_capacity_, dtype=torch.int64, device=self.device
            )
        else:
            self.rows_ = None
            self.row_counters_ = None
            self.row_limits_ = None

        # Overflow buffer & counter
        self.enable_overflow_ = enable_overflow
        self.use_ref_counter_ = use_ref_counter
        assert (
            use_ref_counter or not enable_overflow
        ), "enable_overflow needs the reference counter (use_ref_counter=True)"
        if self.enable_overflow_:
            self.overflow_bucket_capacity_ = 3 * self.bucket_capacity_
            self.overflow_num_buckets_ = self.num_tables_

            ovf_storage_bytes = (
                sum(self.fields_byte_)
                * self.overflow_bucket_capacity_
                * self.overflow_num_buckets_
            )
            self.overflow_table_storage_ = torch.empty(
                ovf_storage_bytes, dtype=torch.uint8, device=self.device
            )

            ovf_keys, ovf_digests, *ovf_scores = table_partition(
                self.overflow_table_storage_,
                self.fileds_type_,
                self.overflow_bucket_capacity_,
                self.overflow_num_buckets_,
            )
            self._init_table(ovf_keys, ovf_scores, ovf_digests)

            self.overflow_bucket_sizes = torch.zeros(
                self.overflow_num_buckets_, dtype=torch.int32, device=self.device
            )

            ovf_offsets = [self.per_table_capacity_[i] for i in range(self.num_tables_)]
            self.overflow_output_offsets_ = torch.tensor(
                ovf_offsets, dtype=torch.int64, device=self.device
            )

            total_counter_slots = (
                self.capacity_ + self.overflow_bucket_capacity_ * self.num_tables_
            )
            self._ref_counter = torch.zeros(
                total_counter_slots, dtype=torch.int32, device=self.device
            )
            self._ovf_counter = self._ref_counter[self.capacity_ :]
        else:
            self.overflow_bucket_capacity_ = 0
            self.overflow_num_buckets_ = 0
            self.overflow_table_storage_ = None
            self.overflow_bucket_sizes = None
            self.overflow_output_offsets_ = None
            self._ref_counter = (
                torch.zeros(self.capacity_, dtype=torch.int32, device=self.device)
                if use_ref_counter
                else None
            )
            self._ovf_counter = None

        self._key_table = self._make_key_table()

    @property
    def key_table(self) -> KeyTable:
        """Native tensors and layout for this generation of the hash table."""
        return self._key_table

    def _make_key_table(self, cached_load_factor=None) -> KeyTable:
        # Holding self.cached_load_factor in C++ would keep the table alive
        # through its own KeyTable. Share only the tracker and its inputs.
        if cached_load_factor is None:
            cached_load_factor = functools.partial(
                self._load_factor_tracker.get, self.bucket_sizes, self.capacity_
            )
        allocator = None
        if self.use_rows_:
            allocator = RowAllocator(self.rows_, self.row_counters_, self.row_limits_)
        overflow = None
        if self.enable_overflow_:
            overflow = OverflowTable(
                self.overflow_table_storage_,
                self.overflow_bucket_sizes,
                self.overflow_output_offsets_,
                self.overflow_bucket_capacity_,
            )
        return KeyTable(
            storage=self.table_storage_,
            bucket_offsets=self.table_bucket_offsets_,
            bucket_sizes=self.bucket_sizes,
            bucket_capacity=self.bucket_capacity_,
            num_scores=self.num_scores_,
            cached_load_factor=cached_load_factor,
            global_capacities=self.table_global_capacities_,
            eviction_policy=self.eviction_policy_,
            row_allocator=allocator,
            overflow=overflow,
            ref_counts=self._ref_counter,
        )

    def _init_table(
        self,
        keys,
        scores_list,
        digests,
    ):
        # init keys
        empty_key = 0xFFFFFFFFFFFFFFFF
        if self.key_type_ == torch.int64:
            empty_key = uint64_to_int64(empty_key)
        keys.fill_(empty_key)

        # init scores
        empty_score = 0
        for scores in scores_list:
            scores.fill_(empty_score)

        # init digest
        empty_digest = (murmur3_hash_64bits(empty_key) >> 32) & 0xFF
        digests.fill_(empty_digest)

    @property
    def key_type(self) -> torch.dtype:
        """
        Return the key type.
        """
        return self.key_type_

    @property
    def score_specs(
        self,
        score_names: List[str] = None,
    ) -> List[ScoreSpec]:
        """
        Return the score specifics.
        """
        return self.score_specs_

    def _rows_of(
        self, slots: torch.Tensor, table_ids: torch.Tensor, allocate: bool
    ) -> torch.Tensor:
        """Table-relative hash slots -> the value rows they own.

        The kernels report the slot a key sits in. With ``use_rows`` that is not
        the row its value lives in, so every index leaving this table goes
        through here. ``allocate`` gives a slot that has never held a key the
        next row of its table; it is set where a key was just placed, and clear
        where the slot must already own a row (a lookup hit, an evicted
        victim). Negative entries pass through, as do overflow slots.
        """
        if not self.use_rows_:
            return slots
        return table_resolve_rows(
            self.rows_,
            self.row_counters_,
            self.row_limits_,
            self.table_bucket_offsets_,
            self.bucket_capacity_,
            slots,
            table_ids,
            allocate,
        )

    def _evicted_rows_of(self, result: Tuple, table_ids: torch.Tensor) -> Tuple:
        """``_rows_of`` over an ``insert_and_evict`` result: the inserted keys'
        indices take (and allocate) their rows, the evicted victims' indices
        resolve to the rows they held, which the inserting keys now hold too.
        An input key the table rejected comes back as an "evicted" entry with a
        negative index and stays negative."""
        if not self.use_rows_:
            return result
        (
            indices,
            num_evicted,
            evicted_keys,
            evicted_indices,
            evicted_scores,
            evicted_table_ids,
        ) = result
        return (
            self._rows_of(indices, table_ids, True),
            num_evicted,
            evicted_keys,
            self._rows_of(evicted_indices, evicted_table_ids, False),
            evicted_scores,
            evicted_table_ids,
        )

    def slots_of(self, keys: torch.Tensor, table_ids: torch.Tensor) -> torch.Tensor:
        """The hash slots ``keys`` sit in (``-1`` where absent), whatever
        ``use_rows`` is.

        :meth:`lookup` and :meth:`insert` report rows for a table that stores
        them. State that is keyed by slot -- the score blocks, the reference
        counters -- needs the slot instead, and this is how to get it.
        """
        _, _, slots = table_lookup(
            self.table_storage_,
            self.table_bucket_offsets_,
            self.bucket_capacity_,
            keys,
            table_ids,
            None,
            ScorePolicy.CONST,
            num_scores=self.num_scores_,
            table_global_capacities=self.table_global_capacities_,
        )
        return slots

    def set_row_limits(self, limits: List[int]) -> None:
        """Tell the table how many rows each table's value buffer has.

        Allocating a row at or past its table's limit is asserted on the device
        (no host sync), so a caller that sizes the buffer wrongly fails loudly
        instead of writing past it. Call again whenever a buffer grows.
        """
        assert self.use_rows_ and len(limits) == self.num_tables_
        self.row_limits_.copy_(
            torch.tensor(limits, dtype=torch.int64), non_blocking=False
        )

    def num_rows(self, table_id: int) -> int:
        """Rows handed out so far for ``table_id``: rows ``[0, num_rows)`` are
        the ones values may live in."""
        assert self.use_rows_
        return int(self.row_counters_[table_id].item())

    def _parse_score(
        self,
        score: ScoreArg,
    ) -> Tuple[Optional[torch.Tensor], ScorePolicy]:
        index = self.score_names_.index(score.name)
        policy = (
            score.policy
            if score.policy is not None
            else self.score_specs_[index].policy
        )
        if policy == ScorePolicy.GLOBAL_TIMER:
            assert (
                self.score_specs_[index].dtype == torch.uint64
            ), "Global timer can only work for torch.uint64"
        return score.value, policy

    @property
    def num_scores_(self) -> int:
        """Number of physical score words per key. 2 for the LruLfu (timestamp,
        frequency) layout, 1 otherwise. Threaded to the kernels so bucket striding
        and reduce() pick the right layout. Note: this counts words, not specs."""
        return len(self.score_types_)

    def lookup(
        self,
        keys: torch.Tensor,
        table_ids: torch.Tensor,
        score: ScoreArg,
        return_slots: bool = False,
        *,
        exclusive_unique: bool = False,
    ) -> Tuple:
        """
        Lookup keys in the table. Score is optional input for Assign/Accumulate policies.
        Args:
            table_ids: int64 tensor of same length as keys, identifying which logical table each key belongs to.
            exclusive_unique: keys are unique per table and concurrent accesses to its
                keys and scores are excluded for this launch.
            return_slots: also return the hash slots as a fourth element. For a
                table that stores rows ``indices`` are rows, but the reference
                counters sit beside the hash table and are keyed by slot.
        Returns:
            (score_out, founds, indices): score tensor (int64), found mask, indices;
            plus ``slots`` when asked.
        """
        score_value, policy = self._parse_score(score)
        num_scores = self.num_scores_

        score_out, founds, indices = table_lookup(
            self.table_storage_,
            self.table_bucket_offsets_,
            self.bucket_capacity_,
            keys,
            table_ids,
            score_value,
            policy,
            num_scores=num_scores,
            exclusive_unique=exclusive_unique,
            four_lane_lookup=(
                self.use_rows_
                and self.bucket_capacity_ == 128
                and keys.numel() > 0
                and self._prefer_four_lane_lookup()
            ),
            table_global_capacities=self.table_global_capacities_,
        )
        if return_slots:
            return score_out, founds, self._rows_of(indices, table_ids, False), indices
        return score_out, founds, self._rows_of(indices, table_ids, False)

    @_changes_occupancy
    def insert(
        self,
        keys: torch.Tensor,
        table_ids: torch.Tensor,
        score: ScoreArg,
        insert_results: Optional[torch.Tensor] = None,
        score_out: Optional[torch.Tensor] = None,
        collect_evicted: bool = False,
        return_slots: bool = False,
    ):
        """
        Keys have to be unique.
        Args:
            table_ids: int32 tensor of same length as keys, identifying which logical table each key belongs to.
        Returns:
            indices; or, when ``collect_evicted`` is True, the 4-tuple
            ``(indices, num_evicted, evicted_keys, evicted_table_ids)`` where the
            evicted_* tensors are sized at the batch upper bound (slice to
            ``num_evicted``). Used by the last-tier retain-evicted-keys path.
        If score_out is provided (caller-allocated int64 tensor), it is filled with output scores.
        With ``return_slots`` the hash slots follow as the last element of what is
        returned (they are the indices unless the table stores rows).
        """
        score_value, policy = self._parse_score(score)
        num_scores = self.num_scores_

        if os.environ.get("DEMB_DETERMINISM_MODE") is not None:
            if num_scores != 1 and policy != ScorePolicy.LRU_LFU:
                raise RuntimeError("Deterministic two-column insert requires LRU_LFU")
            victims = None
            if collect_evicted:
                victims = _WaveEvictions(
                    table_ids.new_zeros(1),
                    torch.empty_like(keys),
                    torch.empty_like(table_ids),
                )
            slots = self._deterministic_insert(
                keys, table_ids, score_value, policy, score_out, insert_results, victims
            )
            rows = self._rows_of(slots, table_ids, True)
            if victims is not None:
                return (rows, *victims, slots) if return_slots else (rows, *victims)
            return (rows, slots) if return_slots else rows

        if collect_evicted:
            indices, *rest = table_insert_collect_evicted(
                self.table_storage_,
                self.table_bucket_offsets_,
                self.bucket_capacity_,
                self.bucket_sizes,
                keys,
                table_ids,
                score_value,
                policy,
                self._ref_counter,
                insert_results,
                score_out,
                num_scores=num_scores,
                eviction_policy=self.eviction_policy_,
                table_global_capacities=self.table_global_capacities_,
            )
            rows = self._rows_of(indices, table_ids, True)
            return (rows, *rest, indices) if return_slots else (rows, *rest)

        indices = table_insert(
            self.table_storage_,
            self.table_bucket_offsets_,
            self.bucket_capacity_,
            self.bucket_sizes,
            keys,
            table_ids,
            score_value,
            policy,
            self._ref_counter,
            insert_results,
            score_out,
            num_scores=num_scores,
            eviction_policy=self.eviction_policy_,
            table_global_capacities=self.table_global_capacities_,
        )
        rows = self._rows_of(indices, table_ids, True)
        return (rows, indices) if return_slots else rows

    @_changes_occupancy
    def insert_and_evict(
        self,
        keys: torch.Tensor,
        table_ids: torch.Tensor,
        score: ScoreArg,
        insert_results: Optional[torch.Tensor] = None,
        score_out: Optional[torch.Tensor] = None,
    ) -> Tuple[
        torch.Tensor, int, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor
    ]:
        """
        Keys have to be unique.
        Args:
            table_ids: int32 tensor of same length as keys, identifying which logical table each key belongs to.
        Returns:
            (indices, num_evicted, evicted_keys, evicted_indices, evicted_scores, evicted_table_ids)
        If score_out is provided (caller-allocated int64 tensor), it is filled with output scores.
        """

        score_value, policy = self._parse_score(score)
        num_scores = self.num_scores_

        if os.environ.get("DEMB_DETERMINISM_MODE") is not None:
            assert (
                num_scores == 1
            ), "DEMB_DETERMINISM_MODE does not support auxiliary score columns yet."
            return self._evicted_rows_of(
                self._deterministic_insert_and_evict(
                    keys, table_ids, score_value, policy
                ),
                table_ids,
            )

        (
            indices,
            num_evicted,
            evicted_keys,
            evicted_indices,
            evicted_scores,
            evicted_table_ids,
        ) = table_insert_and_evict(
            self.table_storage_,
            self.table_bucket_offsets_,
            self.bucket_capacity_,
            self.bucket_sizes,
            keys,
            table_ids,
            score_value,
            policy,
            self._ref_counter,
            insert_results,
            score_out,
            num_scores=num_scores,
            eviction_policy=self.eviction_policy_,
            table_global_capacities=self.table_global_capacities_,
        )

        h_num_evicted = num_evicted.cpu().item()
        return self._evicted_rows_of(
            (
                indices,
                h_num_evicted,
                evicted_keys[:h_num_evicted],
                evicted_indices[:h_num_evicted],
                evicted_scores[:h_num_evicted],
                evicted_table_ids[:h_num_evicted],
            ),
            table_ids,
        )

    @_changes_occupancy
    def insert_carrying_rows(
        self,
        keys: torch.Tensor,
        table_id: int,
        score: ScoreArg,
        rows: torch.Tensor,
    ) -> torch.Tensor:
        """Insert ``keys`` of logical table ``table_id`` and give them ``rows``
        instead of fresh ones: the rehash path, where a key keeps the row its
        value already lives in.

        Keys have to be unique and the table must have room for all of them (no
        eviction is expected). Returns the hash slots the keys landed in -- what
        the caller needs to copy slot-keyed state (score blocks, counters). The
        row counters are left to :meth:`carry_rows_from`.
        """
        assert self.use_rows_
        table_ids = torch.full(
            (keys.numel(),), table_id, dtype=torch.int64, device=keys.device
        )
        score_value, policy = self._parse_score(score)
        if os.environ.get("DEMB_DETERMINISM_MODE") is not None:
            # The deterministic helper reads and writes one score word per key.
            assert (
                self.num_scores_ == 1
            ), "DEMB_DETERMINISM_MODE does not support auxiliary score columns yet."
            slots = self._deterministic_insert(keys, table_ids, score_value, policy)
        else:
            slots = table_insert(
                self.table_storage_,
                self.table_bucket_offsets_,
                self.bucket_capacity_,
                self.bucket_sizes,
                keys,
                table_ids,
                score_value,
                policy,
                self._ref_counter,
                num_scores=self.num_scores_,
                eviction_policy=self.eviction_policy_,
                table_global_capacities=self.table_global_capacities_,
            )
        assert bool((slots >= 0).all()), "rehash insert must not reject keys"
        self.set_rows(slots, table_id, rows)
        return slots

    def set_rows(self, slots: torch.Tensor, table_id: int, rows: torch.Tensor) -> None:
        """Make the given table-relative ``slots`` own ``rows``."""
        assert self.use_rows_
        base = (
            int(self.table_bucket_offsets_cpu_[table_id].item()) * self.bucket_capacity_
        )
        self.rows_[base + slots] = rows.to(torch.int64)

    @_changes_occupancy
    def restore_reclaimed_slots(self, slot_index: torch.Tensor, table_id: int) -> None:
        """Leave the slots a dump names reclaimed, owning their rows. The int64
        indices are ``[n]`` slots or ``[n, 2]`` (slot, row) pairs.

        What an erase leaves behind, recreated for a replica that never held the
        erased key. A slot that is empty becomes reclaimed with the row; one that
        already is reclaimed must own that row (asserted on the device); one that
        still holds a key -- the source evicted it with a key it then erased, so
        nothing in the delta overwrites it -- has that key erased, with
        ``bucket_sizes`` fixed, and then owns the row like the others.
        Reclaimed slots are not counted in ``bucket_sizes``.
        """
        table_restore_reclaimed_slots(
            self.table_storage_,
            self.table_bucket_offsets_,
            self.bucket_capacity_,
            self.bucket_sizes,
            self.rows_,
            slot_index,
            table_id,
            self.num_scores_,
            self.key_type_,
        )

    def reserve_rows(self, table_id: int, num_rows: int) -> None:
        """Make sure rows ``[0, num_rows)`` of ``table_id`` count as handed out,
        so a later insert cannot allocate one that a replay restored."""
        assert self.use_rows_
        counter = self.row_counters_[table_id]
        self.row_counters_[table_id] = torch.clamp(counter, min=num_rows)

    def _rehash_region(
        self, table_id: int
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]:
        """Return the byte storage, row and optional pin slices of one table."""
        start = int(self.table_bucket_offsets_cpu_[table_id]) * self.bucket_capacity_
        end = start + self.per_table_capacity_[table_id]
        stride = sum(self.fields_byte_)
        return (
            self.table_storage_[start * stride : end * stride],
            self.rows_[start:end] if self.use_rows_ else None,
            self._ref_counter[start:end] if self._ref_counter is not None else None,
        )

    @_changes_occupancy
    def rehash_ordered_from(
        self, other: "LinearBucketTable", table_id: int
    ) -> Optional[torch.Tensor]:
        """Migrate one table into a fresh map, returning a move plan only for SLOT."""
        if (
            self.enable_overflow_
            or other.enable_overflow_
            or self.use_rows_ != other.use_rows_
            or self.bucket_capacity_ != other.bucket_capacity_
            or self.num_scores_ != other.num_scores_
        ):
            raise ValueError("rehash requires matching storage layouts")
        old_global = other.global_capacities_[table_id]
        if old_global == self.per_table_capacity_[table_id]:
            old_global = 0  # no folding when the new map spans the whole table
        if old_global != self.global_capacities_[table_id]:
            raise ValueError("rehash requires the same global bucket map")
        start = int(self.table_bucket_offsets_cpu_[table_id])
        end = start + self.per_table_num_buckets_[table_id]
        dst_slot_by_src = table_rehash_ordered(
            other._rehash_region(table_id),
            self._rehash_region(table_id),
            self.bucket_sizes[start:end],
            self.bucket_capacity_,
            self.num_scores_,
            self.global_capacities_[table_id],
        )
        if self.use_rows_:
            self.row_counters_[table_id].copy_(other.row_counters_[table_id])
        return dst_slot_by_src

    def carry_rows_from(self, other: "LinearBucketTable", table_id: int) -> None:
        """Finish a rehash of ``table_id`` from ``other``, after its live keys
        were re-inserted with :meth:`insert_carrying_rows`.

        An erased key leaves its slot reclaimed rather than empty, still owning
        its row for the next key that takes the slot. Those slots have no key to
        hash by, so they go to free slots of this table, spread evenly, with
        their rows. That keeps every row below the counter in use: rehashing
        leaves no holes, and no value has to move. The counter carries over.

        Both steps are single kernels over the table's slots, and what they
        allocate scales with the number of reclaimed slots, not the capacity.
        """
        assert self.use_rows_ and other.use_rows_
        assert self.bucket_capacity_ == other.bucket_capacity_
        cap = self.bucket_capacity_
        o_b0 = int(other.table_bucket_offsets_cpu_[table_id].item())
        o_b1 = int(other.table_bucket_offsets_cpu_[table_id + 1].item())
        # Every row below the counter sits on a live or a reclaimed slot, so the
        # reclaimed ones are what is left once the live keys are subtracted.
        n = int(
            (other.row_counters_[table_id] - other.bucket_sizes[o_b0:o_b1].sum()).item()
        )
        if n > 0:
            carried = table_collect_reclaimed_rows(
                other.keys_.view(torch.int64), other.rows_, o_b0, o_b1, cap, n
            )
            b0 = int(self.table_bucket_offsets_cpu_[table_id].item())
            b1 = int(self.table_bucket_offsets_cpu_[table_id + 1].item())
            table_place_reclaimed_rows(
                self.keys_.view(torch.int64),
                self.digests_,
                self.rows_,
                carried,
                b0,
                b1,
                cap,
            )
        self.row_counters_[table_id] = other.row_counters_[table_id]

    def _check_has_ref_counter(self) -> None:
        if self._ref_counter is None:
            raise RuntimeError(
                "this table was built with use_ref_counter=False: its slots "
                "cannot be pinned"
            )

    def increment_counter(
        self,
        slot_indices: torch.Tensor,
        table_ids: torch.Tensor,
    ) -> None:
        """Increment ref-counter at given per-table slot indices.

        table_ids: Must be provided and aligned with slot_indices (same length).
        slot_indices are 0-based within each table; table_ids[i] identifies which
        table slot_indices[i] belongs to, so the kernel can map (table_id, slot)
        to the flat _ref_counter index.

        The kernel uses non-atomic addition: the caller must ensure no two
        (slot_indices[i], table_ids[i]) pairs in this call map to the same flat
        index (e.g. slot_indices from unique_keys lookup), so no two threads
        write the same counter element.
        """
        self._check_has_ref_counter()
        table_update_counter_with_layout(
            self._ref_counter,
            slot_indices,
            1,
            self.table_bucket_offsets_,
            self.bucket_capacity_,
            self.capacity_,
            self.num_tables_,
            table_ids=table_ids,
            overflow_output_offsets=(
                self.overflow_output_offsets_ if self.enable_overflow_ else None
            ),
            overflow_bucket_capacity=(
                self.overflow_bucket_capacity_ if self.enable_overflow_ else 0
            ),
        )

    def decrement_counter(
        self,
        slot_indices: torch.Tensor,
        table_ids: torch.Tensor,
    ) -> None:
        """Decrement ref-counter at given per-table slot indices.

        table_ids: Must be provided and aligned with slot_indices (same length).
        slot_indices are 0-based within each table; table_ids[i] identifies which
        table slot_indices[i] belongs to, so the kernel can map (table_id, slot)
        to the flat _ref_counter index.

        The kernel uses non-atomic addition: the caller must ensure no two
        (slot_indices[i], table_ids[i]) pairs in this call map to the same flat
        index (e.g. slot_indices from unique_keys lookup), so no two threads
        write the same counter element.
        """
        self._check_has_ref_counter()
        table_update_counter_with_layout(
            self._ref_counter,
            slot_indices,
            -1,
            self.table_bucket_offsets_,
            self.bucket_capacity_,
            self.capacity_,
            self.num_tables_,
            table_ids=table_ids,
            overflow_output_offsets=(
                self.overflow_output_offsets_ if self.enable_overflow_ else None
            ),
            overflow_bucket_capacity=(
                self.overflow_bucket_capacity_ if self.enable_overflow_ else 0
            ),
        )

    def invalidate_occupancy(self) -> None:
        """Mark both occupancy estimates stale after a key mutation."""
        self._occupied = None
        self._load_factor_tracker.invalidate()

    def record_cache_insert(self, num_keys: int, num_evicted: int) -> None:
        """Update the cache occupancy estimate without reading the device."""
        self._load_factor_tracker.invalidate()
        if self._occupied is not None:
            # Hits and overflow slots can inflate this estimate. nearly_full()
            # checks the main table when it first appears to be full.
            self._occupied = min(self.capacity_, self._occupied + num_keys - num_evicted)

    def cached_load_factor(self) -> float:
        """Return the last completed main-table load factor, initially zero."""
        return self._load_factor_tracker.get(self.bucket_sizes, self.capacity_)

    def _prefer_four_lane_lookup(self) -> bool:
        return self.cached_load_factor() >= 0.95

    # A lookup or an insert that sorts the batch by bucket and gives a warp the
    # keys of a bucket (src/table_operation/bucket_sorted_lookup.cuh,
    # bucket_sorted_evict.cuh) beats the one that probes each key from its hash
    # only when the buckets are nearly full: a probe then runs through the
    # bucket, and nearly every insert evicts. A bucket that has free slots is
    # probed up to the first of them, and the sort and the ranking of the victims
    # cost more than they save.
    SORTED_LOAD_FACTOR = 0.95

    def nearly_full(self) -> bool:
        """Whether the table is full enough for the sorted lookup and insert.

        The host follows the occupancy: ``insert_and_evict_with_counter_and_overflow``
        (the cache's insert) adds the keys it was given less the ones it evicted,
        and anything else that changes the keys forgets it. A table that is not
        known, or that the host takes to be full but has not looked at since it
        got there, is read from the device (one sync); after that, the lookups
        cost none.
        """
        slots = self.num_buckets_ * self.bucket_capacity_
        threshold = self.SORTED_LOAD_FACTOR * slots
        if self._occupied is None or (
            self._occupied >= threshold and not self._full_checked
        ):
            self._occupied = int(self.bucket_sizes.sum().item())
            self._full_checked = self._occupied >= threshold
        return self._occupied >= threshold

    def lookup_with_overflow(
        self,
        keys: torch.Tensor,
        table_ids: torch.Tensor,
        score: ScoreArg,
        *,
        pin: bool = False,
        exclusive_unique: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Lookup with overflow buffer fallback. Indices for overflow entries
        are offset by the per-table main capacity."""
        assert (
            self.enable_overflow_
        ), "lookup_with_overflow requires enable_overflow=True"
        score_value, policy = self._parse_score(score)
        num_scores = self.num_scores_

        score_out, founds, indices = table_lookup(
            self.table_storage_,
            self.table_bucket_offsets_,
            self.bucket_capacity_,
            keys,
            table_ids,
            score_value,
            policy,
            ovf_storage=self.overflow_table_storage_,
            ovf_bucket_capacity=self.overflow_bucket_capacity_,
            ovf_output_offsets=self.overflow_output_offsets_,
            num_scores=num_scores,
            table_global_capacities=self.table_global_capacities_,
            sorted_lookup=self.nearly_full(),
            pin_counter=self._ref_counter if pin else None,
            exclusive_unique=exclusive_unique,
        )
        return score_out, founds, indices

    def insert_and_evict_with_counter_and_overflow(
        self,
        keys: torch.Tensor,
        table_ids: torch.Tensor,
        score: ScoreArg,
        insert_results: Optional[torch.Tensor] = None,
        score_out: Optional[torch.Tensor] = None,
        report_refused: bool = False,
    ) -> Tuple:
        """Insert with counter-aware eviction and overflow fallback.
        Returns same tuple as insert_and_evict.

        With ``report_refused``, the number of keys the insert could not place
        follows: keys whose bucket and table's overflow area held nothing it may
        evict (pinned, or placed by the same insert). They are among the evicted
        ones, with a negative index. The kernel flags them in pinned host memory,
        which the read of the number of evicted keys waits for: no read is added,
        and the keys are counted only when there are some."""
        assert (
            self.enable_overflow_
        ), "insert_and_evict_with_counter_and_overflow requires enable_overflow=True"
        score_value, policy = self._parse_score(score)
        num_scores = self.num_scores_
        sorted_insert = self.nearly_full()

        if os.environ.get("DEMB_DETERMINISM_MODE") is not None:
            assert (
                num_scores == 1
            ), "DEMB_DETERMINISM_MODE does not support auxiliary score columns yet."
            self.invalidate_occupancy()
            return self._deterministic_insert_and_evict_with_overflow(
                keys, table_ids, score_value, policy, report_refused=report_refused
            )

        refused = (
            torch.zeros(1, dtype=torch.int64, pin_memory=True)
            if report_refused
            else None
        )
        (
            indices,
            num_evicted,
            evicted_keys,
            evicted_indices,
            evicted_scores,
            evicted_table_ids,
        ) = table_insert_and_evict(
            self.table_storage_,
            self.table_bucket_offsets_,
            self.bucket_capacity_,
            self.bucket_sizes,
            keys,
            table_ids,
            score_value,
            policy,
            self._ref_counter,
            insert_results=insert_results,
            score_output=score_out,
            ovf_storage=self.overflow_table_storage_,
            ovf_bucket_capacity=self.overflow_bucket_capacity_,
            ovf_bucket_sizes=self.overflow_bucket_sizes,
            ovf_counter=self._ovf_counter,
            ovf_output_offsets=self.overflow_output_offsets_,
            num_scores=num_scores,
            eviction_policy=self.eviction_policy_,
            refused=refused,
            table_global_capacities=self.table_global_capacities_,
            sorted_insert=sorted_insert,
        )

        h_num_evicted = num_evicted.cpu().item()
        self.record_cache_insert(keys.numel(), h_num_evicted)
        result = (
            indices,
            h_num_evicted,
            evicted_keys[:h_num_evicted],
            evicted_indices[:h_num_evicted],
            evicted_scores[:h_num_evicted],
            evicted_table_ids[:h_num_evicted],
        )
        if not report_refused:
            return result
        h_refused = (
            int((evicted_indices[:h_num_evicted] < 0).sum()) if refused.item() else 0
        )
        return (*result, h_refused)

    @_changes_occupancy
    def erase(
        self,
        keys: torch.Tensor,
        table_ids: torch.Tensor,
        return_indices: bool = False,
    ) -> Optional[torch.Tensor]:
        """
        Erase Keys
        Args:
            table_ids: int32 tensor of same length as keys, identifying which logical table each key belongs to.
            return_indices: also report which keys were actually present. Costs
                one int64 tensor of ``keys.numel()``; callers that only need the
                erase itself should leave it False.

        Returns:
            ``None`` unless *return_indices*, else a tensor that is ``-1`` where
            the key was not in the table and non-negative where it was erased
            (the slot it was erased from -- not its value row, which stays with
            that slot for whichever key takes it next). Callers only test it for
            presence.
        """
        indices = (
            torch.empty(keys.numel(), dtype=self.index_type, device=keys.device)
            if return_indices
            else None
        )
        table_erase(
            self.table_storage_,
            self.table_bucket_offsets_,
            self.bucket_capacity_,
            self.bucket_sizes,
            keys,
            table_ids,
            indices=indices,
            num_scores=self.num_scores_,
            table_global_capacities=self.table_global_capacities_,
        )
        return indices

    @_changes_occupancy
    def erase_by_score(
        self,
        table_id: int,
        threshold: int,
        counts: torch.Tensor,
        *,
        score_word: Optional[int] = None,
        begin: Optional[int] = None,
        end: Optional[int] = None,
    ) -> None:
        """Erase the keys of logical table ``table_id`` whose score is **below**
        ``threshold``, over the table's slots ``[begin, end)``.

        ``begin`` and ``end`` are slots counted from the start of the table
        (default: all of it), so a caller scans a big table in chunks. A slot the
        ref counter pins -- a prefetched batch is using it -- is spared, whatever
        its score. Only the key, digest and score arrays are touched: an erased
        slot stays reclaimed and keeps its value row, as after :meth:`erase`.

        ``counts`` is an int64 tensor of two on the device, ``[erased, spared]``,
        that this adds to: zero it once, pass it for every chunk, and read it when
        the work is done. Nothing here waits for the GPU; the kernel runs on the
        current stream and the binding releases the GIL.

        One score word is compared. A single-score table has one; an ``LRU_LFU``
        table has two, and ``score_word`` names the one: ``0`` the last-access
        timestamp, ``1`` the frequency. Whichever is compared, an erased slot has
        all its score words cleared. Any other multi-word layout is refused, and so
        is a table with an overflow area (a cache).
        """
        if self.num_scores_ != 1:
            if self.score_specs_[0].policy != ScorePolicy.LRU_LFU:
                raise NotImplementedError(
                    "erase_by_score compares one score word; a multi-word score "
                    f"({self.num_scores_} words) other than LRU_LFU is not supported"
                )
            if score_word is None or not 0 <= score_word < self.num_scores_:
                raise ValueError(
                    f"an LRU_LFU table keeps {self.num_scores_} score words per key "
                    "(0: last-access timestamp, 1: frequency); score_word must name "
                    f"the one to compare, got {score_word}"
                )
        elif score_word not in (None, 0):
            raise ValueError(
                f"a single-score table has score word 0 only, got score_word {score_word}"
            )
        if self.enable_overflow_:
            raise NotImplementedError(
                "erase_by_score scans the main region only; a table with an "
                "overflow area (a cache) is not supported"
            )
        if threshold < 0:
            raise ValueError(f"threshold must not be negative, got {threshold}")
        if not 0 <= table_id < self.num_tables_:
            raise ValueError(
                f"table_id {table_id} is not one of the {self.num_tables_} tables"
            )
        score_index = 0 if score_word is None else score_word

        bucket_begin = int(self.table_bucket_offsets_cpu_[table_id].item())
        bucket_end = int(self.table_bucket_offsets_cpu_[table_id + 1].item())
        table_slots = (bucket_end - bucket_begin) * self.bucket_capacity_
        begin = 0 if begin is None else begin
        end = table_slots if end is None else end
        if not 0 <= begin <= end <= table_slots:
            raise ValueError(
                f"the range [{begin}, {end}) is not inside table {table_id}'s "
                f"{table_slots} slots"
            )

        base = bucket_begin * self.bucket_capacity_
        table_erase_by_score(
            self.table_storage_,
            self.key_type_,
            self.bucket_capacity_,
            self.bucket_sizes,
            self._ref_counter,
            threshold,
            base + begin,
            base + end,
            self.num_scores_,
            score_index,
            counts,
        )

    @_changes_occupancy
    def load(
        self,
        key_file: str,
        score_files: Dict[str, str],
        table_id: Optional[int] = None,
        dist_type: Optional[str] = None,
        shard_index: Optional[int] = None,
        num_shards: Optional[int] = None,
        global_capacity: Optional[int] = None,
        bucket_capacity: Optional[int] = None,
    ) -> None:
        """
        Load keys and scores from input file path.

        Args:
            key_file (str): the file path of keys.
            score_files: Dict[str, str]: Dict from score name to score file path.
            table_id (Optional[int]): if provided, load keys into the specified logical table.
                If None, defaults to table 0.
            dist_type (Optional[str]): the key -> rank rule the file's keys were
                distributed by, consulted only when the world size is > 1.
                ``None`` keeps every key in the file: a table loaded on its own,
                outside any sharding, has no rule to apply, and guessing one
                would silently drop the keys it guessed wrong about.
            global_capacity / bucket_capacity: the parameters of the
                ``hash_bucket`` rule (the *module's* table layout, not this
                table's own), see :func:`dynamicemb.key_ownership.owning_shard`.
        """

        load_table_id = table_id if table_id is not None else 0

        for score_name in self.score_names_:
            if score_name not in score_files or not os.path.exists(
                score_files[score_name]
            ):
                print(
                    f"Will not load scores for {score_name}, as not provide the file path or file path not existed."
                )

        fkey = open(key_file, "rb")

        fscores: Dict[str, Any] = {}
        for score_name, score_path in score_files.items():
            if score_name not in self.score_names_:
                print(
                    f"Score name {score_name} not existed, will not load from {score_path}."
                )
            elif os.path.exists(score_path):
                fscores[score_name] = open(score_path, "rb")

        device = torch.device(f"cuda:{torch.cuda.current_device()}")

        num_keys = os.path.getsize(key_file) // KEY_TYPE.itemsize

        for score_name in fscores.keys():
            num_scores = os.path.getsize(score_files[score_name]) // SCORE_TYPE.itemsize

            if num_keys != num_scores:
                raise ValueError(
                    f"The number of keys({num_keys}) in {key_file} does not match with number of scores({num_keys}) in {score_files[score_name]}."
                )

        if num_shards is None or shard_index is None:
            num_shards = dist.get_world_size() if dist.is_initialized() else 1
            shard_index = dist.get_rank() if dist.is_initialized() else 0
        rule = (
            OwnershipRule(dist_type, num_shards, global_capacity, bucket_capacity)
            if dist_type is not None
            else None
        )

        dump_timestamp = device_timestamp()

        batch_size = 65536
        for start in range(0, num_keys, batch_size):
            num_keys_to_read = min(num_keys - start, batch_size)
            keys_bytes = fkey.read(KEY_TYPE.itemsize * num_keys_to_read)

            score_bytes_dict: Dict[str, Any] = {}
            for score_name in fscores.keys():
                score_bytes_dict[score_name] = fscores[score_name].read(
                    SCORE_TYPE.itemsize * num_keys_to_read
                )

            keys = torch.tensor(
                np.frombuffer(keys_bytes, dtype=torch_dtype_to_np_dtype[KEY_TYPE]),
                dtype=KEY_TYPE,
                device=device,
            )
            scores_dict: Dict[str, torch.Tensor] = {}
            for score_name, score_bytes in score_bytes_dict.items():
                scores = torch.tensor(
                    np.frombuffer(
                        score_bytes, dtype=torch_dtype_to_np_dtype[SCORE_TYPE]
                    ),
                    dtype=SCORE_TYPE,
                    device=device,
                )
                index = self.score_names_.index(score_name)
                if self.score_specs_[index].policy == ScorePolicy.GLOBAL_TIMER:
                    scores = torch.clamp(dump_timestamp - scores, min=0)
                scores_dict[score_name] = scores

            masks = rule.mask(keys, shard_index) if rule is not None else None
            if masks is not None:
                keys = keys[masks]
                for score_name in scores_dict:
                    scores_dict[score_name] = scores_dict[score_name][masks]

            assert len(scores_dict) == 1, "Only single score is supported."
            score_name, scores = next(iter(scores_dict.items()))
            score_arg = ScoreArg(
                name=score_name, value=scores, policy=ScorePolicy.ASSIGN
            )
            tid = torch.full(
                (keys.numel(),), load_table_id, dtype=torch.int64, device=device
            )
            self.insert(keys, tid, score_arg)

        fkey.close()
        for name in fscores.keys():
            fscores[name].close()

    def _batched_export_keys_scores(
        self,
        score_names: List[str],
        target_device: torch.device,
        table_id: int,
        thresholds: Optional[List[int]] = None,
        batch_size: int = 65536,
        return_index: bool = False,
        return_slots: bool = False,
    ) -> Iterator[Tuple]:
        """
        export keys, {score_name: scores}, indices

        ``indices`` are the rows the keys' values live in when the table
        ``use_rows``, hash slots otherwise. With ``return_slots`` the hash slots
        follow as a fourth element -- what a rehash needs to copy the slot-keyed
        score blocks and counters alongside the rows.

        Args:
            score_names (List[str]): list of score names
            target_device (torch.device): the device where to put the dumped keys, scores.
            table_id (int): the logical table to export from.
            thresholds (Optional[List[int]]): maps to score_names, the threshold to determine whether dump a key or not:
                only dump a key when all its scores which in score_names are not less than thresholds.
                only dump scores for score_names.
            batch_size (int): the batch size when scan the table.
            return_index (bool) : whether export indices or not, default to False.

        Returns:
            out_keys (torch.Tensor): output tensor of keys
            out_scores (Dict[str, torch.Tensor]): output tensors of scores.
            out_indices (Optional[torch.Tensor]): output tensor of indices
        """

        begin_slot = (
            int(self.table_bucket_offsets_cpu_[table_id].item()) * self.bucket_capacity_
        )
        end_slot = (
            int(self.table_bucket_offsets_cpu_[table_id + 1].item())
            * self.bucket_capacity_
        )
        search_capacity = end_slot - begin_slot

        offset = 0

        key_dtype = self.key_type_

        # Resolve which score column to threshold and export on. Only one score
        # threshold per export call is supported; for multi-column tables the
        # requested score name selects the column (e.g. the timestamp column for
        # time-based incremental dump). Defaults to the reduction column (0).
        num_scores = self.num_scores_
        threshold_: Optional[int] = None
        score_index = 0
        if thresholds is not None:
            assert len(score_names) == len(
                thresholds
            ), "Thresholds' length have to consistent with score names."
            matched = [n for n in score_names if n in self.score_names_]
            assert (
                len(matched) <= 1
            ), "Only a single score threshold per export is supported."
            if matched:
                name = matched[0]
                threshold_ = thresholds[score_names.index(name)]
                score_index = self.score_names_.index(name)

        while offset < search_capacity:
            batch_ = min(batch_size, search_capacity - offset)

            d_counter, keys, score, indices = table_export_batch(
                self.table_storage_,
                self.bucket_capacity_,
                batch_,
                begin_slot + offset,
                key_dtype,
                threshold_,
                begin_slot,
                num_scores=num_scores,
                score_index=score_index,
            )

            actual_length = d_counter.item()
            if actual_length > 0:
                named_scores: Dict[str, torch.Tensor] = {}
                for score_name in score_names:
                    if score_name in self.score_names_:
                        named_scores[score_name] = (
                            score[:actual_length].to(SCORE_TYPE).to(target_device)
                        )

                out_indices = None
                out_slots = None
                if return_index or return_slots:
                    out_slots = indices[:actual_length]
                    out_indices = self._rows_of(
                        out_slots,
                        torch.full(
                            (actual_length,),
                            table_id,
                            dtype=torch.int64,
                            device=out_slots.device,
                        ),
                        False,
                    )
                yield (
                    keys[:actual_length].to(KEY_TYPE).to(target_device),
                    named_scores,
                    out_indices.to(target_device) if return_index else None,
                    *((out_slots.to(target_device),) if return_slots else ()),
                )
            offset += batch_size

        if self.enable_overflow_:
            ovf_cap = self.overflow_bucket_capacity_
            ovf_begin = table_id * ovf_cap
            ovf_offset = 0
            while ovf_offset < ovf_cap:
                ovf_batch = min(batch_size, ovf_cap - ovf_offset)
                d_counter, keys, score, indices = table_export_batch(
                    self.overflow_table_storage_,
                    self.overflow_bucket_capacity_,
                    ovf_batch,
                    ovf_begin + ovf_offset,
                    key_dtype,
                    threshold_,
                    ovf_begin,
                    num_scores=num_scores,
                    score_index=score_index,
                )
                actual_length = d_counter.item()
                if actual_length > 0:
                    named_scores: Dict[str, torch.Tensor] = {}
                    for score_name in score_names:
                        if score_name in self.score_names_:
                            named_scores[score_name] = (
                                score[:actual_length].to(SCORE_TYPE).to(target_device)
                            )
                    ovf_out_offset = (
                        int(self.overflow_output_offsets_[table_id].item())
                        if return_index or return_slots
                        else 0
                    )
                    ovf_slots = (indices[:actual_length] + ovf_out_offset).to(
                        target_device
                    )
                    yield (
                        keys[:actual_length].to(KEY_TYPE).to(target_device),
                        named_scores,
                        ovf_slots if return_index else None,
                        *((ovf_slots,) if return_slots else ()),
                    )
                ovf_offset += batch_size

    def dump(
        self,
        key_file: str,
        score_files: Dict[str, str],
        table_id: Optional[int] = None,
    ) -> None:
        """
        Dump keys and scores to output file path.

        Args:
            key_file (str): the file path of keys.
            score_files: Dict[str, str]: Dict from score name to score file path.
            table_id (Optional[int]): if provided, only dump the specified logical table.
        """

        fkey = open(key_file, "wb")
        fscores: Dict[str, Any] = {}
        for score_name, score_path in score_files.items():
            if score_name not in self.score_names_:
                print(
                    f"Score name {score_name} not existed, will not dump to {score_path}."
                )
            else:
                fscores[score_name] = open(score_path, "wb")

        dump_timestamp = device_timestamp()

        table_ids = [table_id] if table_id is not None else range(self.num_tables_)
        for tid in table_ids:
            for keys, named_scores, _ in self._batched_export_keys_scores(
                fscores.keys(), self.device, tid
            ):
                fkey.write(keys.cpu().numpy().tobytes())
                for name, scores in named_scores.items():
                    index = self.score_names_.index(name)
                    if self.score_specs_[index].policy == ScorePolicy.GLOBAL_TIMER:
                        scores = dump_timestamp - scores
                    fscores[name].write(scores.cpu().numpy().tobytes())

        fkey.close()
        for fscore in fscores.values():
            fscore.close()

        return

    def incremental_dump(
        self,
        score_threshold: Dict[str, int],
        table_id: int,
        batch_size: int = 65536,
        pg: Optional[dist.ProcessGroup] = None,
        return_index: bool = False,
        return_slots: bool = False,
    ) -> Tuple:
        """
        Dump incremental keys and scores into cpu tensors.

        Args:
            score_threshold (Dict[str, int]): input threshold of each score.
            table_id (int): the logical table to dump.
            batch_size (int): the batch size when scan the table.
            pg (Optional[dist.ProcessGroup]): process group.
            return_index: whether return the index or not (rows when the table
                ``use_rows``, hash slots otherwise).
            return_slots: also return the hash slots, as a fourth element; the
                score blocks and a replay are keyed by slot.

        Returns:
            out_keys (torch.Tensor): output tensor of keys
            out_scores (Dict[str, torch.Tensor]): output tensors of scores.
            out_indices (Optional[torch.Tensor]): output tensors of indices.
            out_slots (torch.Tensor): only with ``return_slots``.
        """

        out_keys: torch.Tensor
        out_scores: Dict[str, torch.Tensor] = {}
        out_indices: torch.Tensor

        scores = []
        thresholds = []
        threshold_val: int = 0
        # Column the threshold applies to (and counts/exports on). Defaults to the
        # reduction column; for time-based incremental dump it is the timestamp
        # column selected by the requested score name.
        num_scores = self.num_scores_
        score_index = 0
        for score_name, threshold in score_threshold.items():
            if score_name not in self.score_names_:
                print(f"Score name {score_name} not existed, will not dump it.")
            else:
                scores.append(score_name)
                thresholds.append(threshold)

                out_scores[score_name] = None

                threshold_val = threshold
                score_index = self.score_names_.index(score_name)

        count_begin = (
            int(self.table_bucket_offsets_cpu_[table_id].item()) * self.bucket_capacity_
        )
        count_end = (
            int(self.table_bucket_offsets_cpu_[table_id + 1].item())
            * self.bucket_capacity_
        )

        d_num_matched = table_count_matched(
            self.table_storage_,
            self.key_type_,
            self.bucket_capacity_,
            threshold_val,
            count_begin,
            count_end,
            num_scores,
            score_index,
        )

        # if not dist.is_initialized() or dist.get_world_size(group=pg) == 1:
        total_matched = d_num_matched.cpu().item()

        if self.enable_overflow_:
            ovf_begin = table_id * self.overflow_bucket_capacity_
            ovf_end = (table_id + 1) * self.overflow_bucket_capacity_
            d_ovf_matched = table_count_matched(
                self.overflow_table_storage_,
                self.key_type_,
                self.overflow_bucket_capacity_,
                threshold_val,
                ovf_begin,
                ovf_end,
                num_scores,
                score_index,
            )
            total_matched += d_ovf_matched.cpu().item()

        out_keys = torch.empty(total_matched, dtype=KEY_TYPE, device="cpu")
        out_indices = (
            torch.empty(total_matched, dtype=self.index_type, device="cpu")
            if return_index
            else None
        )
        out_slots = (
            torch.empty(total_matched, dtype=self.index_type, device="cpu")
            if return_slots
            else None
        )
        for score_name in out_scores.keys():
            out_scores[score_name] = torch.empty(
                total_matched, dtype=SCORE_TYPE, device="cpu"
            )

        out_offset = 0
        for keys, named_scores, indices, *slots in self._batched_export_keys_scores(
            scores,
            self.device,
            table_id,
            thresholds,
            batch_size,
            return_index=return_index,
            return_slots=return_slots,
        ):
            h_count = keys.numel()
            out_keys[out_offset : out_offset + h_count].copy_(keys, non_blocking=True)
            if indices is not None:
                out_indices[out_offset : out_offset + h_count].copy_(
                    indices, non_blocking=True
                )
            if return_slots:
                out_slots[out_offset : out_offset + h_count].copy_(
                    slots[0], non_blocking=True
                )
            for score_name in out_scores.keys():
                out_scores[score_name][out_offset : out_offset + h_count].copy_(
                    named_scores[score_name], non_blocking=True
                )

            out_offset += h_count

        assert (
            total_matched == out_offset
        ), "Dumped keys number mismatched with the expected count."

        if return_slots:
            return out_keys, out_scores, out_indices, out_slots
        return out_keys, out_scores, out_indices

    @_changes_occupancy
    def reset(self) -> None:
        """
        Reset the table.
        """
        self._init_table(self.keys_, self.scores_list, self.digests_)
        self.bucket_sizes.zero_()
        if self._ref_counter is not None:
            self._ref_counter.zero_()
        if self.use_rows_:
            self.rows_.fill_(-1)
            self.row_counters_.zero_()

        if self.enable_overflow_:
            ovf_keys, ovf_digests, *ovf_scores = table_partition(
                self.overflow_table_storage_,
                self.fileds_type_,
                self.overflow_bucket_capacity_,
                self.overflow_num_buckets_,
            )
            self._init_table(ovf_keys, ovf_scores, ovf_digests)
            self.overflow_bucket_sizes.zero_()

    @_changes_occupancy
    def copy_table_from(self, other: "LinearBucketTable", table_id: int) -> None:
        """Copy one logical table's data from another table. Both must have the same
        capacity for that table_id (e.g. when this table did not expand)."""
        assert (
            self.per_table_capacity_[table_id] == other.per_table_capacity_[table_id]
        ), "copy_table_from requires same per-table capacity"
        b_start = int(self.table_bucket_offsets_cpu_[table_id].item())
        b_end = int(self.table_bucket_offsets_cpu_[table_id + 1].item())
        o_b_start = int(other.table_bucket_offsets_cpu_[table_id].item())
        o_b_end = int(other.table_bucket_offsets_cpu_[table_id + 1].item())
        assert (b_end - b_start) == (o_b_end - o_b_start)
        # Main table: keys, digests, scores, bucket_sizes, ref_counter
        self.keys_[b_start:b_end, :].copy_(other.keys_[o_b_start:o_b_end, :])
        self.digests_[b_start:b_end, :].copy_(other.digests_[o_b_start:o_b_end, :])
        for s, o in zip(self.scores_list, other.scores_list):
            s[b_start:b_end, :].copy_(o[o_b_start:o_b_end, :])
        self.bucket_sizes[b_start:b_end].copy_(other.bucket_sizes[o_b_start:o_b_end])
        slot_start = b_start * self.bucket_capacity_
        slot_end = b_end * self.bucket_capacity_
        o_slot_start = o_b_start * other.bucket_capacity_
        o_slot_end = o_b_end * other.bucket_capacity_
        if self._ref_counter is not None:
            self._ref_counter[slot_start:slot_end].copy_(
                other._ref_counter[o_slot_start:o_slot_end]
            )
        if self.use_rows_:
            assert other.use_rows_
            self.rows_[slot_start:slot_end].copy_(other.rows_[o_slot_start:o_slot_end])
            self.row_counters_[table_id].copy_(other.row_counters_[table_id])
        if self.enable_overflow_:
            assert other.enable_overflow_
            bytes_per_ovf_bucket = self.overflow_bucket_capacity_ * sum(
                self.fields_byte_
            )
            off = table_id * bytes_per_ovf_bucket
            self.overflow_table_storage_[off : off + bytes_per_ovf_bucket].copy_(
                other.overflow_table_storage_[off : off + bytes_per_ovf_bucket]
            )
            self.overflow_bucket_sizes[table_id].copy_(
                other.overflow_bucket_sizes[table_id]
            )
            ovf_slot_start = self.capacity_ + table_id * self.overflow_bucket_capacity_
            ovf_slot_end = ovf_slot_start + self.overflow_bucket_capacity_
            o_ovf_slot_start = (
                other.capacity_ + table_id * other.overflow_bucket_capacity_
            )
            self._ref_counter[ovf_slot_start:ovf_slot_end].copy_(
                other._ref_counter[
                    o_ovf_slot_start : o_ovf_slot_start
                    + other.overflow_bucket_capacity_
                ]
            )

    def copy_score_blocks_from(
        self,
        other: "LinearBucketTable",
        table_id: int,
        src_slots: torch.Tensor,
        dst_slots: torch.Tensor,
    ) -> None:
        """Copy every score word for aligned key pairs from ``other`` (at
        ``src_slots``) to ``self`` (at ``dst_slots``). ``src_slots``/``dst_slots``
        are table-relative flat slot indices (as returned by export / insert) and
        must correspond element-wise to the same key. Used during rehash to
        preserve multi-word score layouts (e.g. LruLfu's timestamp+frequency)
        that a single-value re-insert cannot restore. num_scores must match."""
        assert self.num_scores_ == other.num_scores_, "num_scores mismatch"
        if src_slots.numel() == 0:
            return
        src_bkt_begin = int(other.table_bucket_offsets_cpu_[table_id].item())
        dst_bkt_begin = int(self.table_bucket_offsets_cpu_[table_id].item())
        table_copy_score_blocks(
            other.table_storage_,
            other.bucket_capacity_,
            self.table_storage_,
            self.bucket_capacity_,
            self.num_scores_,
            src_bkt_begin,
            dst_bkt_begin,
            src_slots,
            dst_slots,
            self.key_type_,
        )

    def gather_score_blocks(self, table_id: int, slots: torch.Tensor) -> torch.Tensor:
        """Gather all score words at ``slots`` (table-relative flat indices) into a
        [N, num_scores_] tensor. Used by dump to persist multi-word layouts."""
        bkt_begin = int(self.table_bucket_offsets_cpu_[table_id].item())
        return table_gather_score_blocks(
            self.table_storage_,
            self.bucket_capacity_,
            self.num_scores_,
            bkt_begin,
            slots,
            self.key_type_,
        )

    def scatter_score_blocks(
        self, table_id: int, slots: torch.Tensor, values: torch.Tensor
    ) -> None:
        """Scatter a [N, num_scores_] score block into ``slots`` (table-relative
        flat indices). Used by load to restore multi-word layouts after keys are
        placed."""
        bkt_begin = int(self.table_bucket_offsets_cpu_[table_id].item())
        table_scatter_score_blocks(
            self.table_storage_,
            self.bucket_capacity_,
            self.num_scores_,
            bkt_begin,
            slots,
            values,
            self.key_type_,
        )

    @_changes_occupancy
    def scatter_keys_at_slots(
        self,
        keys: torch.Tensor,
        table_ids: torch.Tensor,
        slots: torch.Tensor,
        scores: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Place ``keys`` (with their full score blocks) at exact ``slots``.

        The precise write-back behind ``replay_increment``: ``slots`` are
        table-relative flat slot indices taken from the source table's
        ``incremental_dump``, and are only usable when this table's capacity and
        bucket_capacity match the source's -- a key can only ever be found inside
        its own home bucket.

        Args:
            keys: 1-D key tensor on device.
            table_ids: int64 tensor aligned with ``keys``.
            slots: int64 table-relative flat slot per key.
            scores: ``[N, num_scores_]`` score words (physical column order).

        Returns:
            (status, same_key): ``status[i]`` is the slot written, or ``-1`` when
            the key was NOT placed because its home bucket does not contain that
            slot. The caller treats that as a fatal layout divergence and raises
            -- the key cannot be reached from anywhere else, so writing it
            elsewhere would silently lose it.
            ``same_key[i]`` is True when the slot already held this very key, so
            its value row (and optimizer state) can be kept.
        """
        if scores.dim() != 2 or scores.size(1) != self.num_scores_:
            raise ValueError(
                f"scatter_keys_at_slots expects [{keys.numel()}, "
                f"{self.num_scores_}] scores, got {tuple(scores.shape)}"
            )
        return table_scatter_keys_at_slots(
            self.table_storage_,
            self.table_bucket_offsets_,
            self.bucket_capacity_,
            self.bucket_sizes,
            keys,
            table_ids,
            slots,
            scores,
            num_scores=self.num_scores_,
            table_global_capacities=self.table_global_capacities_,
        )

    def capacity(self, table_id: Optional[int] = None) -> int:
        """
        Return the capacity (main + overflow) of the table, or a specific logical table.
        """
        if table_id is not None:
            cap = self.per_table_capacity_[table_id]
            if self.enable_overflow_:
                cap += self.overflow_bucket_capacity_
            return cap
        total = self.capacity_
        if self.enable_overflow_:
            total += self.overflow_bucket_capacity_ * self.num_tables_
        return total

    def main_capacity(self, table_id: Optional[int] = None) -> int:
        """Return the main-table capacity (excluding overflow)."""
        if table_id is not None:
            return self.per_table_capacity_[table_id]
        return self.capacity_

    def size(self, table_id: Optional[int] = None) -> int:
        """
        Return the size (main + overflow) of the table, or a specific logical table.
        """
        if table_id is not None:
            bkt_begin = int(self.table_bucket_offsets_cpu_[table_id].item())
            bkt_end = int(self.table_bucket_offsets_cpu_[table_id + 1].item())
            s = self.bucket_sizes[bkt_begin:bkt_end].sum()
            if self.enable_overflow_:
                s += self.overflow_bucket_sizes[table_id]
            return s
        s = self.bucket_sizes.sum()
        if self.enable_overflow_:
            s += self.overflow_bucket_sizes.sum()
        return s

    def load_factor(self) -> float:
        """
        Return the load factor of the table.
        """
        return self.bucket_sizes.sum() / self.capacity_

    def memory_usage(self, mem_type=MemoryType.DEVICE) -> int:
        """
        Get the consumption of a specific memory type.

        Args:
            mem_type (MemoryType): the specific memory type, default to MemoryType.DEVICE.
        """
        return (
            self.storage_bytes_
            + self.bucket_sizes.numel() * self.bucket_sizes.element_size()
        )

    def bucketize_keys(
        self,
        keys,
        table_ids,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        bkt_keys, offsets, inverse = bucketize_keys(
            keys,
            table_ids,
            self.table_bucket_offsets_,
            self.num_buckets_,
            self.bucket_capacity_,
            table_global_capacities=self.table_global_capacities_,
        )
        return bkt_keys, offsets, inverse

    # ------------------------------------------------------------------
    # Deterministic insert helpers
    # ------------------------------------------------------------------

    def _bucketize_and_pad(
        self,
        keys: torch.Tensor,
        table_ids: torch.Tensor,
        score_value: Optional[torch.Tensor],
        return_positions: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]:
        """Bucketize keys and pad into waves of non-conflicting inserts.

        Returns ``(keys_t, tids_t, scores_t, positions_t)`` each shaped
        ``[max_bucket_len, num_buckets]``.  Each row ("wave") contains at most
        one key per bucket so that sequential per-wave inserts are
        deterministic. Padding uses -1 for keys and input positions and 0 for tids/scores.
        """
        bkt_keys, offsets, inverse = self.bucketize_keys(keys, table_ids)
        bkt_tids = table_ids[inverse]
        # uint64 doesn't support index_cuda; reinterpret as int64 for gather/scatter
        if score_value is not None:
            bkt_scores = score_value.view(torch.int64)[inverse].view(torch.uint64)
        else:
            bkt_scores = None

        num_buckets = offsets.numel() - 1
        lengths = offsets[1:] - offsets[:-1]
        max_len = int(lengths.max().item()) if num_buckets > 0 else 0

        if max_len == 0:
            empty_k = torch.empty(
                (0, num_buckets), dtype=keys.dtype, device=keys.device
            )
            empty_t = torch.empty(
                (0, num_buckets), dtype=torch.int64, device=keys.device
            )
            return empty_k, empty_t, None, empty_t if return_positions else None

        device = keys.device
        bucket_idx = torch.repeat_interleave(
            torch.arange(num_buckets, device=device), lengths
        )
        starts = torch.repeat_interleave(offsets[:-1], lengths)
        positions = torch.arange(bkt_keys.numel(), device=device) - starts

        pad_keys = torch.full(
            (num_buckets, max_len), -1, dtype=keys.dtype, device=device
        )
        pad_tids = torch.zeros((num_buckets, max_len), dtype=torch.int64, device=device)
        # CUDA index_put does not support uint64. Preserve the key bits.
        pad_keys.view(torch.int64)[bucket_idx, positions] = bkt_keys.view(torch.int64)
        pad_tids[bucket_idx, positions] = bkt_tids

        pad_scores = None
        if bkt_scores is not None:
            pad_scores = torch.zeros(
                (num_buckets, max_len), dtype=torch.int64, device=device
            )
            pad_scores[bucket_idx, positions] = bkt_scores.view(torch.int64)

        keys_t = pad_keys.transpose(0, 1).contiguous()
        tids_t = pad_tids.transpose(0, 1).contiguous()
        scores_t = (
            pad_scores.transpose(0, 1).contiguous() if pad_scores is not None else None
        )
        positions_t = None
        if return_positions:
            positions_t = torch.full_like(tids_t, -1)
            positions_t[positions, bucket_idx] = inverse
        return keys_t, tids_t, scores_t, positions_t

    def _deterministic_insert(
        self,
        keys: torch.Tensor,
        table_ids: torch.Tensor,
        score_value: Optional[torch.Tensor],
        policy: ScorePolicy,
        score_out: Optional[torch.Tensor] = None,
        insert_results: Optional[torch.Tensor] = None,
        victims: Optional[_WaveEvictions] = None,
    ) -> torch.Tensor:
        """Deterministic insert: bucketize, insert one wave at a time, then
        lookup to get final indices."""
        if keys.numel() == 0:
            return torch.empty(0, dtype=torch.int64, device=keys.device)

        insert = table_insert_collect_evicted if victims is not None else table_insert
        keys_t, tids_t, scores_t, positions_t = self._bucketize_and_pad(
            keys,
            table_ids,
            score_value,
            return_positions=score_out is not None or insert_results is not None,
        )
        for i in range(keys_t.size(0)):
            valid = positions_t[i] >= 0 if positions_t is not None else keys_t[i] != -1
            if not valid.any():
                continue
            vk = keys_t[i].view(torch.int64)[valid].view(keys.dtype)
            vt = tids_t[i][valid].contiguous()
            vs = (
                scores_t[i][valid].contiguous().to(torch.uint64)
                if scores_t is not None
                else None
            )
            wave_scores = torch.empty_like(vt) if score_out is not None else None
            wave_results = (
                insert_results.new_empty(vt.shape) if insert_results is not None else None
            )
            result = insert(
                self.table_storage_,
                self.table_bucket_offsets_,
                self.bucket_capacity_,
                self.bucket_sizes,
                vk,
                vt,
                vs,
                policy,
                self._ref_counter,
                insert_results=wave_results,
                score_output=wave_scores,
                num_scores=self.num_scores_,
                eviction_policy=self.eviction_policy_,
                table_global_capacities=self.table_global_capacities_,
            )
            if victims is not None:
                victims.append(*result[1:])
            if insert_results is not None:
                insert_results[positions_t[i][valid]] = wave_results
            if score_out is not None:
                # A later wave can evict this key. Preserve its score at insertion.
                score_out.view(torch.int64)[positions_t[i][valid]] = wave_scores

        return self.slots_of(keys, table_ids)

    def _deterministic_insert_and_evict(
        self,
        keys: torch.Tensor,
        table_ids: torch.Tensor,
        score_value: Optional[torch.Tensor],
        policy: ScorePolicy,
    ) -> Tuple[
        torch.Tensor, int, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor
    ]:
        """Deterministic insert_and_evict: bucketize, insert-and-evict one wave
        at a time, accumulate evicted data, then lookup for final indices.
        Returns ``(indices, num_evicted, evicted_keys, evicted_indices,
        evicted_scores, evicted_table_ids)``."""
        n = keys.numel()
        device = keys.device
        if n == 0:
            e = torch.empty(0, dtype=torch.int64, device=device)
            return e, 0, torch.empty_like(keys[:0]), e.clone(), e.clone(), e.clone()

        evicted_keys_buf = torch.empty_like(keys)
        evicted_indices_buf = torch.zeros(n, dtype=torch.int64, device=device)
        evicted_scores_buf = torch.empty(n, dtype=torch.uint64, device=device)
        evicted_tids_buf = torch.empty(n, dtype=torch.int64, device=device)
        num_evicted_accum = 0

        keys_t, tids_t, scores_t, _ = self._bucketize_and_pad(keys, table_ids, score_value)
        for i in range(keys_t.size(0)):
            valid = keys_t[i] != -1
            if not valid.any():
                continue
            vk = keys_t[i][valid].contiguous()
            vt = tids_t[i][valid].contiguous()
            vs = (
                scores_t[i][valid].contiguous().to(torch.uint64)
                if scores_t is not None
                else None
            )
            (
                _wave_idx,
                num_ev,
                ev_keys,
                ev_indices,
                ev_scores,
                ev_tids,
            ) = table_insert_and_evict(
                self.table_storage_,
                self.table_bucket_offsets_,
                self.bucket_capacity_,
                self.bucket_sizes,
                vk,
                vt,
                vs,
                policy,
                self._ref_counter,
                table_global_capacities=self.table_global_capacities_,
            )
            h_num_ev = num_ev.cpu().item()
            if h_num_ev > 0:
                s = num_evicted_accum
                e = s + h_num_ev
                evicted_keys_buf[s:e].copy_(ev_keys[:h_num_ev], non_blocking=True)
                evicted_indices_buf[s:e].copy_(ev_indices[:h_num_ev], non_blocking=True)
                evicted_scores_buf[s:e].copy_(ev_scores[:h_num_ev], non_blocking=True)
                evicted_tids_buf[s:e].copy_(ev_tids[:h_num_ev], non_blocking=True)
                num_evicted_accum = e

        _, _, indices = table_lookup(
            self.table_storage_,
            self.table_bucket_offsets_,
            self.bucket_capacity_,
            keys,
            table_ids,
            None,
            ScorePolicy.CONST,
            table_global_capacities=self.table_global_capacities_,
        )
        return (
            indices,
            num_evicted_accum,
            evicted_keys_buf[:num_evicted_accum],
            evicted_indices_buf[:num_evicted_accum],
            evicted_scores_buf[:num_evicted_accum],
            evicted_tids_buf[:num_evicted_accum],
        )

    def _deterministic_insert_and_evict_with_overflow(
        self,
        keys: torch.Tensor,
        table_ids: torch.Tensor,
        score_value: Optional[torch.Tensor],
        policy: ScorePolicy,
        report_refused: bool = False,
    ) -> Tuple:
        """Protect the batch across waves and return slots in input order."""
        n = keys.numel()
        device = keys.device
        if n == 0:
            e = torch.empty(0, dtype=torch.int64, device=device)
            result = (e, 0, torch.empty_like(keys[:0]), e.clone(), e.clone(), e.clone())
            return (*result, 0) if report_refused else result
        refused = (
            torch.zeros(1, dtype=torch.int64, pin_memory=True)
            if report_refused
            else None
        )

        evicted_keys_buf = torch.empty_like(keys)
        evicted_indices_buf = torch.zeros(n, dtype=torch.int64, device=device)
        evicted_scores_buf = torch.empty(n, dtype=torch.uint64, device=device)
        evicted_tids_buf = torch.empty(n, dtype=torch.int64, device=device)
        num_evicted_accum = 0

        keys_t, tids_t, scores_t, positions_t = self._bucketize_and_pad(
            keys, table_ids, score_value, return_positions=True
        )
        # Each wave unlocks its slots before the next wave starts. Keep one
        # temporary reference per placement so later waves cannot evict it.
        # Refused and unprocessed inputs stay at -1, which both updates skip.
        slots = torch.full((n,), -1, dtype=torch.int64, device=device)
        try:
            for i in range(keys_t.size(0)):
                columns = torch.nonzero(positions_t[i] >= 0, as_tuple=True)[0]
                positions = positions_t[i][columns]
                wave_keys = keys_t[i].view(torch.int64)[columns].view(keys.dtype)
                wave_tids = tids_t[i][columns]
                wave_scores = (
                    scores_t[i][columns].view(torch.uint64)
                    if scores_t is not None
                    else None
                )
                (
                    wave_slots,
                    num_ev,
                    ev_keys,
                    ev_indices,
                    ev_scores,
                    ev_tids,
                ) = table_insert_and_evict(
                    self.table_storage_,
                    self.table_bucket_offsets_,
                    self.bucket_capacity_,
                    self.bucket_sizes,
                    wave_keys,
                    wave_tids,
                    wave_scores,
                    policy,
                    self._ref_counter,
                    ovf_storage=self.overflow_table_storage_,
                    ovf_bucket_capacity=self.overflow_bucket_capacity_,
                    ovf_bucket_sizes=self.overflow_bucket_sizes,
                    ovf_counter=self._ovf_counter,
                    ovf_output_offsets=self.overflow_output_offsets_,
                    refused=refused,
                    table_global_capacities=self.table_global_capacities_,
                )
                slots.index_copy_(0, positions, wave_slots)
                self.increment_counter(wave_slots, wave_tids)
                h_num_ev = num_ev.cpu().item()
                if h_num_ev > 0:
                    s = num_evicted_accum
                    e = s + h_num_ev
                    evicted_keys_buf[s:e].copy_(ev_keys[:h_num_ev], non_blocking=True)
                    evicted_indices_buf[s:e].copy_(ev_indices[:h_num_ev], non_blocking=True)
                    evicted_scores_buf[s:e].copy_(ev_scores[:h_num_ev], non_blocking=True)
                    evicted_tids_buf[s:e].copy_(ev_tids[:h_num_ev], non_blocking=True)
                    num_evicted_accum = e
        finally:
            self.decrement_counter(slots, table_ids)

        result = (
            slots,
            num_evicted_accum,
            evicted_keys_buf[:num_evicted_accum],
            evicted_indices_buf[:num_evicted_accum],
            evicted_scores_buf[:num_evicted_accum],
            evicted_tids_buf[:num_evicted_accum],
        )
        if not report_refused:
            return result
        h_refused = (
            int((evicted_indices_buf[:num_evicted_accum] < 0).sum())
            if refused.item()
            else 0
        )
        return (*result, h_refused)


def get_scored_table(
    capacity: List[int],
    bucket_capacity: Optional[int] = None,
    key_type: Optional[torch.dtype] = torch.int64,
    score_specs: List[ScoreSpec] = [
        ScoreSpec(name="timestamp", policy=ScorePolicy.GLOBAL_TIMER)
    ],
    device: torch.device = None,
    probing_type=ProbingType.LINEAR,
    reduction_type=ReductionType.LINEAR,
    bucket_load_factor=0.5,  # used when probing_type=ProbingType.CHAINED
    enable_overflow: bool = False,
    eviction_policy: Optional[EvictionPolicy] = None,
    use_rows: bool = False,
    global_capacities: Optional[List[Optional[int]]] = None,
    use_ref_counter: bool = True,
) -> ScoredHashTable:
    if probing_type == ProbingType.LINEAR and reduction_type == ReductionType.LINEAR:
        return LinearBucketTable(
            capacity,
            score_specs,
            key_type=key_type,
            bucket_capacity=bucket_capacity,
            device=device,
            enable_overflow=enable_overflow,
            eviction_policy=eviction_policy,
            use_rows=use_rows,
            global_capacities=global_capacities,
            use_ref_counter=use_ref_counter,
        )
    else:
        raise NotImplementedError
