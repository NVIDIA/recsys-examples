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

import json
import os
import warnings
from collections import deque
from copy import deepcopy
from dataclasses import dataclass
from itertools import accumulate
from typing import Any, Callable, Deque, Dict, List, Optional, Sequence, Tuple, Union

import torch  # usort:skip
import torch.distributed as dist
from dynamicemb.state.table_access import TableAccessGate
from dynamicemb.state.table_execution import (
    TableExecution, collective_phase, drain_tables, maintenance,
)
from dynamicemb.async_erase import (
    AsyncEraser,
    EraseHandle,
    check_erase_arguments,
    check_table_names,
)
from dynamicemb.batched_dynamicemb_function import (
    DynamicEmbeddingFunction,
    OutputAlloc,
    dynamicemb_eval_forward,
    release_batch_pins,
)
from dynamicemb.lookup.prefetch import dynamicemb_prefetch
from dynamicemb.lookup.prefetch_state import PrefetchState
from dynamicemb.checkpoint.files import (  # noqa: F401 - preserve checkpoint helper exports
    encode_checkpoint_file_path,
    encode_counter_checkpoint_file_path,
    encode_meta_json_file_path,
    find_files,
    get_loading_files,
    list_checkpoint_files,
)
from dynamicemb.dynamicemb_config import (
    DynamicEmbCheckMode,
    DynamicEmbEvictStrategy,
    DynamicEmbPoolingMode,
    DynamicEmbScoreStrategy,
    DynamicEmbTableOptions,
    EvictedItemMode,
    ReplayContent,
    _budget_capacity,
    get_eviction_score_strategy,
    get_physical_score_order,
    get_score_part,
    has_no_eviction,
    normalize_caching_against_hbm_budget,
    score_strategy_has_timestamp_column,
    warning_for_cstm_score,
)
from dynamicemb.embedding_admission import FrequencyAdmissionStrategy
from dynamicemb.initializer import MultiTableInitializer, fp8_out_of_range_risk
from dynamicemb.key_ownership import OwnershipRule
from dynamicemb.key_value_table import (
    ERASE_CHUNK_SLOTS,
    ERASE_MAX_CHUNKS_IN_FLIGHT,
    Cache,
    DynamicEmbCache,
    DynamicEmbStorage,
    HybridStorage,
    Storage,
    check_dist_type_migration,
    flush_cache,
    load_from_json,
    suppress_layout_warnings,
)
from dynamicemb.lookup.embedding_layout import EmbeddingLayout
from dynamicemb.optimizer import (
    AdaGradDynamicEmbeddingOptimizer,
    AdamDynamicEmbeddingOptimizer,
    BaseDynamicEmbeddingOptimizer,
    DynamicEmbOptimType,
    EmbOptimType,
    FTRLDynamicEmbeddingOptimizer,
    OptimizerArgs,
    OptimType,
    RowWiseAdaGradDynamicEmbeddingOptimizer,
    SGDDynamicEmbeddingOptimizer,
    get_optimizer_state_dim,
)
from dynamicemb.state.storage_layout import CachePolicy, StorageLayout, StorageTier
from dynamicemb.types import ReplayStats
from dynamicemb.utils import (
    DTYPE_NUM_BYTES,
    FP8_MAX_VALUE,
    FP8_STORAGE_DTYPE,
    checkpoint_dtype,
)
from dynamicemb_extensions import device_timestamp
from fbgemm_gpu.split_table_batched_embeddings_ops_training import (
    BoundsCheckMode,
    CounterBasedRegularizationDefinition,
    CowClipDefinition,
    WeightDecayMode,
)
from torch import Tensor, nn  # usort:skip


def _tier_bytes_from_state(state) -> List[Tuple[int, int, int, int, int, int]]:
    """Per-table value bytes for a built tier: (init total/emb/opt, peak total/emb/opt).

    ``init`` is the current ``ExtendableBuffer`` logical size (post bucket-align,
    pre-rehash). ``peak`` is ``max_capacity * value_dim * element_size`` — what
    the buffer grows to after rehashing fully.
    """
    rows = []
    for t in range(state.num_tables):
        opt = state.options_list[t]
        value_dim = state.buffers.value_dims_list[t]
        emb_dim = state.buffers.emb_dims_list[t]
        elem = DTYPE_NUM_BYTES[opt.embedding_dtype]
        init_total = state.buffers.num_bytes(t)
        init_emb = init_total * emb_dim // value_dim
        init_opt = init_total - init_emb
        peak_total = opt.max_capacity * value_dim * elem
        peak_emb = peak_total * emb_dim // value_dim
        peak_opt = peak_total - peak_emb
        rows.append((init_total, init_emb, init_opt, peak_total, peak_emb, peak_opt))
    return rows


def _tier_bytes_from_options(
    options_list: List[DynamicEmbTableOptions],
    optimizer: Optional["BaseDynamicEmbeddingOptimizer"],
    emb_optimizer_type: OptimType,
) -> List[Tuple[Optional[int], Optional[int], Optional[int], int, int, int]]:
    """Fallback for external-PS tiers where we can't peek into the storage.

    Init bytes are unknown (PS is opaque) — reported as ``None``. Peak uses the
    original options' ``max_capacity``.
    """
    rows = []
    for opt in options_list:
        emb_dim = opt.dim
        if optimizer is not None:
            optim_state_dim = optimizer.get_state_dim(emb_dim)
        else:
            optim_state_dim = get_optimizer_state_dim(
                emb_optimizer_type, emb_dim, opt.embedding_dtype
            )
        value_dim = emb_dim + optim_state_dim
        elem = DTYPE_NUM_BYTES[opt.embedding_dtype]
        peak_total = opt.max_capacity * value_dim * elem
        peak_emb = peak_total * emb_dim // value_dim
        peak_opt = peak_total - peak_emb
        rows.append((None, None, None, peak_total, peak_emb, peak_opt))
    return rows


def _build_tier_block(
    tier_label: str,
    tier_rows: List[Tuple],
    table_names: List[str],
    fmt,
) -> Tuple[List[List[str]], List[str]]:
    """Per-tier long-format rows + per-tier TOTAL row.

    ``tier_label`` is emitted only on the first row; later rows leave that cell
    blank so the tier column visually groups its tables. TOTAL aggregates
    init/peak/emb/opt; init becomes ``N/A`` if any contributing row's init is
    unknown (external PS).
    """
    rows: List[List[str]] = []
    init_known = True
    sum_init = sum_pt = sum_pe = sum_po = 0
    for ti, (it, _ie, _io, pt, pe, po) in enumerate(tier_rows):
        rows.append(
            [
                tier_label if ti == 0 else "",
                table_names[ti],
                fmt(it),
                fmt(pt),
                f"{fmt(pe)} / {fmt(po)}",
            ]
        )
        if it is None:
            init_known = False
        else:
            sum_init += it
        sum_pt += pt
        sum_pe += pe
        sum_po += po
    total = [
        "",
        "TOTAL",
        fmt(sum_init) if init_known else "N/A",
        fmt(sum_pt),
        f"{fmt(sum_pe)} / {fmt(sum_po)}",
    ]
    return rows, total


def _render_tier_table(
    header: List[str],
    tier_blocks: List[Tuple[List[List[str]], List[str]]],
) -> str:
    """Render the long-format table.

    Two kinds of horizontal rules:
      * ``sep_full`` — top border, under the header, between tier blocks, and
        the closing bottom border.
      * ``sep_blank_tier`` — frames each TOTAL row (tier column left blank so
        the rule reads as part of the TOTAL row, not as a tier boundary).
    """
    all_rows: List[List[str]] = [header]
    for table_rows, total_row in tier_blocks:
        all_rows.extend(table_rows)
        all_rows.append(total_row)
    widths = [max(len(row[i]) for row in all_rows) for i in range(len(header))]

    def fmt_row(cells: List[str], center: bool = False) -> str:
        return " | ".join(
            (c.center(w) if center else c.ljust(w)) for c, w in zip(cells, widths)
        )

    sep_full = "-+-".join("-" * w for w in widths)
    sep_blank_tier = " " * widths[0] + " | " + "-+-".join("-" * w for w in widths[1:])

    lines = [sep_full, fmt_row(header, center=True), sep_full]
    last = len(tier_blocks) - 1
    for i, (table_rows, total_row) in enumerate(tier_blocks):
        if i > 0:
            lines.append(sep_full)
        for r in table_rows:
            lines.append(fmt_row(r))
        lines.append(sep_blank_tier)
        lines.append(fmt_row(total_row))
        if i == last:
            lines.append(sep_full)
    return "\n".join(lines)


def _print_memory_consume(
    table_names: List[str],
    storage: "Storage",
    cache: Optional["Cache"],
    layout: StorageLayout,
    dynamicemb_options: List[DynamicEmbTableOptions],
    optimizer: Optional["BaseDynamicEmbeddingOptimizer"],
    device_id: int,
    emb_optimizer_type: OptimType,
) -> None:
    """Value-only memory accounting (embedding + optimizer state rows).

    The caller passes the ``StorageLayout`` set by ``_create_cache_storage`` so
    the report matches the code path that ran (no inference from buffer state).
    Per-tier bytes come from the constructed ``ExtendableBuffer`` (init) and
    ``options.max_capacity`` (peak), capturing bucket alignment, each table's
    HBM-budget share of its rows, and caching's HBM/backing duplication. Does
    *not* include hash-table metadata (keys/digests/scores/ref_counter), which
    always live on HBM regardless of value tier.
    """
    # Build (tier_label, per-table rows) list. Each row is the 6-tuple above.
    tiers: List[Tuple[str, List[Tuple]]] = []
    present = layout.tiers
    if layout.caching:
        tiers.append(
            (f"hbm cache/cuda:{device_id}", _tier_bytes_from_state(cache._state))
        )
        if StorageTier.DDR in present:
            label = (
                "host storage"
                if StorageTier.EXTERNAL in present
                else "host backing (full)"
            )
            tiers.append((label, _tier_bytes_from_state(storage._state)))
    elif present == StorageTier.HBM:
        tiers.append((f"hbm/cuda:{device_id}", _tier_bytes_from_state(storage._state)))
    elif present == StorageTier.DDR:
        tiers.append(("host (CPU)", _tier_bytes_from_state(storage._state)))
    elif present == StorageTier.HBM | StorageTier.DDR:
        tiers.append((f"hbm/cuda:{device_id}", _tier_bytes_from_state(storage._hbm)))
        tiers.append(("host (CPU)", _tier_bytes_from_state(storage._host)))
    if StorageTier.EXTERNAL in present:
        tiers.append(
            (
                "external PS",
                _tier_bytes_from_options(
                    dynamicemb_options, optimizer, emb_optimizer_type
                ),
            )
        )
    if not tiers:
        raise ValueError(f"Unhandled StorageLayout: {layout}")

    # Pick a single unit (MB if any value reaches 1 MB; else KB).
    max_byte = 0
    for _, rows in tiers:
        for row in rows:
            for v in row:
                if v is not None and v > max_byte:
                    max_byte = v
    use_mb = max_byte >= 1024 * 1024
    unit = "MB" if use_mb else "KB"
    divisor = 1024 * 1024 if use_mb else 1024

    def F(x):
        if x is None:
            return "N/A"
        # Up to 3 decimals; drop trailing zeros so whole values render as ints.
        s = f"{x / divisor:.3f}".rstrip("0").rstrip(".")
        return s or "0"

    header = [
        "tier",
        "table",
        f"init({unit})",
        f"peak({unit})",
        f"emb/opt peak({unit})",
    ]
    tier_blocks = [
        _build_tier_block(label, rows, table_names, F) for label, rows in tiers
    ]
    body = _render_tier_table(header, tier_blocks)
    output = f"\n\nStorage layout: {layout}\n" + body
    if layout.caching:
        output += (
            "\nNote: HBM cache rows duplicate backing rows; "
            "total memory ≈ HBM cache + Host/PS backing (no subtract)."
        )
    print(output)


@dataclass
class _ReplayJob:
    """One table's share of a delta, resolved and checked, ready to write.

    Produced by the planning pass and consumed by the applying one, so that "no
    table is written until every table has been checked" is a property of the
    control flow rather than something to be read out of a long loop.
    """

    table_id: int  # where this table sits among the module's own
    name: str
    keys: Tensor
    values: Tensor
    optimizer_states: Optional[Tensor]
    scores: Optional[Tensor]
    slot_index: Tensor
    # Only ``erased_keys`` is ever replayed as a removal. ``evicted_keys`` is
    # not one a replica has to perform -- the key that took the evicted one's
    # slot is in this very delta and overwrites it -- but the cache is a second
    # index that write does not reach, so it is carried for invalidation.
    erased_keys: Optional[Tensor]
    evicted_keys: Optional[Tensor]
    # The source's score bookkeeping, adopted before writing so a restored key
    # lands on the scale the replica will later threshold against.
    current_score: Optional[int]
    # How many value rows the source had handed out (its row counter), for a
    # table that stores a row per key; ``None`` for one whose row is its slot.
    num_rows: Optional[int] = None
    # Reclaimed slots since the last dump, with rows for row-indirected tables.
    erased_slot_index: Optional[Tensor] = None


class BatchedDynamicEmbeddingTablesV2(nn.Module):
    """
    Dynamic Embedding uses a GPU-optimized scored hash table backend.
    Looks up one or more dynamic embedding tables. The module is application for training.

    Its optional to fuse the optimizer with the backward operator by parameter *update_grads_explicitly*.
    """

    optimizer_args: OptimizerArgs

    def __init__(
        self,
        table_options: List[DynamicEmbTableOptions],
        table_names: Optional[List[str]] = None,
        feature_table_map: Optional[List[int]] = None,  # [T]
        use_index_dedup: bool = False,
        prefetch_pipeline: bool = False,  #  we set the arg name same as FBGEMM TBE to align with it
        pooling_mode: DynamicEmbPoolingMode = DynamicEmbPoolingMode.SUM,
        output_dtype: torch.dtype = torch.float32,
        device: torch.device = None,
        enforce_hbm: bool = False,  # place all weights/momentums in HBM when using cache
        bounds_check_mode: BoundsCheckMode = BoundsCheckMode.WARNING,
        optimizer: OptimType = EmbOptimType.SGD,
        # General Optimizer args
        stochastic_rounding: bool = True,
        gradient_clipping: bool = False,
        max_gradient: float = 1.0,
        max_norm: float = 0.0,
        learning_rate: float = 0.01,
        # used by EXACT_ADAGRAD, EXACT_ROWWISE_ADAGRAD, EXACT_ROWWISE_WEIGHTED_ADAGRAD, LAMB, and ADAM only
        # NOTE that default is different from nn.optim.Adagrad default of 1e-10
        eps: float = 1.0e-8,
        # used by EXACT_ADAGRAD, EXACT_ROWWISE_ADAGRAD, EXACT_ROWWISE_WEIGHTED_ADAGRAD
        # and FTRL only. For FTRL this seeds the squared-gradient accumulator;
        # prefer ftrl_beta to bound the first steps, see its note below.
        initial_accumulator_value: float = 0.0,
        # used by FTRL only; ftrl_beta / l1_reg / l2_reg are the beta, lambda1
        # and lambda2 of McMahan et al. 2013
        learning_rate_power: float = -0.5,
        ftrl_beta: float = 0.0,
        l1_reg: float = 0.0,
        l2_reg: float = 0.0,
        momentum: float = 0.9,  # used by LARS-SGD
        # EXACT_ADAGRAD, SGD, EXACT_SGD do not support weight decay
        # LAMB, ADAM, PARTIAL_ROWWISE_ADAM, PARTIAL_ROWWISE_LAMB, LARS_SGD support decoupled weight decay
        # EXACT_ROWWISE_WEIGHTED_ADAGRAD supports L2 weight decay
        # EXACT_ROWWISE_ADAGRAD support both L2 and decoupled weight decay (via weight_decay_mode)
        weight_decay: float = 0.0,
        weight_decay_mode: WeightDecayMode = WeightDecayMode.NONE,
        eta: float = 0.001,  # used by LARS-SGD,
        beta1: float = 0.9,  # used by LAMB and ADAM
        beta2: float = 0.999,  # used by LAMB and ADAM
        counter_based_regularization: Optional[
            CounterBasedRegularizationDefinition
        ] = None,  # used by Rowwise Adagrad
        cowclip_regularization: Optional[
            CowClipDefinition
        ] = None,  # used by Rowwise Adagrad
        shard_ranks: Optional[List[int]] = None,
        # FTRL only, G-FTRL (Ni et al., CIKM 2019): lambda, a row is a group.
        # Kept last so it cannot shift any positional argument;
        # group_lasso_reg = 0 is plain FTRL.
        group_lasso_reg: float = 0.0,
        # TO align with FBGEMM TBE
        *args,
        # Keyword only. Whether an admission strategy counts the frequency
        # counters the keys come with (every occurrence); False: a table that
        # does not evict by LFU counts each key once per call, as without
        # them. A sharded EmbeddingCollection sets it to the sharder's
        # use_index_dedup.
        admission_counts_occurrences: bool = True,
        **kwargs,
    ) -> None:
        super().__init__()
        assert len(table_options) >= 1
        # A cache is an HBM tier, so a table whose resolved HBM value budget
        # is zero cannot have one: the runtime would build it a single-bucket
        # cache whose overflow cannot absorb a batch. Caching comes off such
        # a table before the grouped-key check below -- the planner makes the
        # same change before it groups and costs tables
        # (``_prepare_dynemb_table_options``), so both see one answer.
        table_labels = (
            table_names
            if table_names is not None
            else [f"table {i}" for i in range(len(table_options))]
        )
        lost_caching = [
            label
            for label, option in zip(table_labels, table_options)
            if normalize_caching_against_hbm_budget(option, label=label)
        ]
        if lost_caching and len({option.caching for option in table_options}) > 1:
            # Only the normalization above can leave a group mixed in caching:
            # options that arrived mixed are refused by the check just below.
            raise ValueError(
                f"caching was disabled for {', '.join(lost_caching)} "
                "(local_hbm_for_values of zero) but kept for the other tables: "
                "the tables of one fused module must share one storage layout. "
                "Give every table a positive local_hbm_for_values, or pass "
                "caching=False for all of them."
            )
        table_option = table_options[0]
        for other_option in table_options:
            assert (
                table_option == other_option
            ), "All tables must match in grouped keys."
        self._dynamicemb_options = table_options
        # The ranks that hold these tables, in shard order: the world for a
        # row-wise table, one node for a table-row-wise one. Everything that
        # names a shard -- checkpoint files, the load-time key filter, the delta
        # meta -- derives from this rather than from the global process group.
        global_rank = dist.get_rank() if dist.is_initialized() else 0
        world_size = dist.get_world_size() if dist.is_initialized() else 1
        self._shard_ranks: List[int] = (
            list(shard_ranks) if shard_ranks is not None else list(range(world_size))
        )
        if global_rank not in self._shard_ranks:
            raise ValueError(
                f"Rank {global_rank} holds no shard of tables {table_names} "
                f"(shards on ranks {self._shard_ranks})."
            )
        self._num_shards = len(self._shard_ranks)
        self._shard_index = self._shard_ranks.index(global_rank)
        self._sharding_type = (
            "row_wise" if self._num_shards == world_size else "table_row_wise"
        )
        # Set through set_shard_pg by the table-row-wise sharding; a barrier
        # over the world would deadlock when nodes hold different table counts.
        self._shard_pg: Optional[dist.ProcessGroup] = None
        self._shard_world_size = self._num_shards
        self.initializer_args = table_option.initializer_args
        self.index_type = table_option.index_type
        self.embedding_dtype = table_option.embedding_dtype
        if output_dtype == FP8_STORAGE_DTYPE:
            # fp8 is a storage format here: the lookup kernels write that dtype
            # as its stored codes, 256x the weights, which no consumer expects.
            raise ValueError(
                "output_dtype=torch.float8_e4m3fn is not supported: fp8 is only "
                "a table storage dtype. Use torch.float32, torch.float16 or "
                "torch.bfloat16 for the output."
            )
        self.output_dtype = output_dtype
        self.pooling_mode = pooling_mode
        self.use_index_dedup = use_index_dedup
        self._enable_prefetch = prefetch_pipeline
        self.prefetch_stream = None
        # Who may touch the tables now: prefetch, and an erase running beside the
        # training. See async_erase.py.
        self._execution = TableExecution()
        self._table_gate = self._execution.gate
        self._eraser = AsyncEraser()
        self._table_names = table_names
        self.bounds_check_mode_int: int = bounds_check_mode.value
        self._create_score()
        # Every table of a module has the same eviction strategy: it is part of
        # what they were grouped on, and one physical table has one score
        # layout. The admission strategy is materialized further down, once the
        # device it allocates on is known.
        self._evict_strategy = self._dynamicemb_options[0].evict_strategy.value
        if device is not None:
            self.device_id = int(str(device)[-1])
        else:
            assert torch.cuda.is_available(), "No available CUDA device."
            self.device_id = torch.cuda.current_device()

        if table_option.device_id is None:
            for option in self._dynamicemb_options:
                option.device_id = self.device_id
        self.dims: List[int] = [option.dim for option in self._dynamicemb_options]
        # Sequence mode requires uniform embedding dim because the output is
        # [N, D].  Pooling mode supports mixed dims natively via D_offsets.
        if pooling_mode == DynamicEmbPoolingMode.NONE:
            assert all(d == self.dims[0] for d in self.dims), (
                f"Sequence mode requires uniform embedding dim, got {set(self.dims)}. "
                "Tables with different dims are automatically split into separate "
                "BatchedDynamicEmbeddingTablesV2 instances by the planner."
            )

        # physical table number.
        T_ = len(self._dynamicemb_options)
        assert T_ > 0
        self.feature_table_map: List[int] = (
            feature_table_map if feature_table_map is not None else list(range(T_))
        )
        # logical table number.
        T = len(self.feature_table_map)
        assert T_ <= T
        table_has_feature = [False] * T_
        for t in self.feature_table_map:
            table_has_feature[t] = True
        assert all(table_has_feature), "Each table must have at least one feature!"

        feature_dims = [self.dims[t] for t in self.feature_table_map]
        D_offsets = [0] + list(accumulate(feature_dims))
        self.total_D: int = D_offsets[-1]
        self.max_D: int = max(self.dims)
        # The shared dim, or None when the tables differ. Mirrors the condition
        # the D_offsets buffer below is registered on.
        self.common_D: Optional[int] = (
            self.dims[0] if self.max_D == min(self.dims) else None
        )
        # Whether the pooled kernels may use their vectorized path; see
        # EmbeddingLayout.feature_dims_vec4.  Every table has at least one
        # feature, so checking the table dims covers the feature dims.
        self.feature_dims_vec4: bool = all(d % 4 == 0 for d in self.dims)

        # Per-feature cumulative dimension offsets, registered on GPU for use
        # by multi-dim pooling kernels.  Only needed when tables have mixed
        # embedding dimensions; uniform-dim pooling uses a simpler path.
        if self.max_D > min(self.dims):
            self.register_buffer(
                "D_offsets_t",
                torch.tensor(
                    D_offsets,
                    device=torch.device(self.device_id),
                    dtype=torch.int32,
                ),
            )
        else:
            self.register_buffer("D_offsets_t", None)

        self.feature_num = len(self.feature_table_map)
        # TODO:deal with shuffeld feature_table_map
        self.table_offsets_in_feature: List[int] = []
        old_table_id = -1
        for idx, table_id in enumerate(self.feature_table_map):
            if table_id != old_table_id:
                self.table_offsets_in_feature.append(idx)
                old_table_id = table_id
        self.table_offsets_in_feature.append(self.feature_num)
        self.feature_offsets = torch.tensor(
            self.table_offsets_in_feature,
            device=torch.device(self.device_id),
            dtype=torch.int64,
        )

        for option in self._dynamicemb_options:
            if option.init_capacity is None:
                option.init_capacity = option.max_capacity

        self._optimizer: BaseDynamicEmbeddingOptimizer = self._create_optimizer(
            optimizer,
            stochastic_rounding,
            gradient_clipping,
            max_gradient,
            max_norm,
            learning_rate,
            eps,
            initial_accumulator_value,
            beta1,
            beta2,
            weight_decay,
            eta,
            momentum,
            weight_decay_mode,
            counter_based_regularization,
            cowclip_regularization,
            learning_rate_power,
            ftrl_beta,
            l1_reg,
            l2_reg,
            group_lasso_reg,
            table_option.optimizer_state_dtype,
        )
        self._storage_externel = table_option.external_storage is not None
        self._create_cache_storage()
        self._create_initializers()
        self._create_admitter()
        # The counters ride the KJT weights channel of a whole sharding, so a
        # group with no use for them -- CUSTOMIZED tables next to LFU ones --
        # is handed some all the same and must drop them, or they would be
        # misread as scores. Tables are grouped on score and admit strategy, so
        # one answer holds for the whole group and for the module's lifetime.
        # An admitting group that does not evict by LFU drops them too without
        # admission_counts_occurrences.
        evicts_by_lfu = any(
            option.score_strategy is not None
            and get_eviction_score_strategy(option.score_strategy)
            == DynamicEmbScoreStrategy.LFU
            for option in self._dynamicemb_options
        )
        self._consumes_frequency_counters = evicts_by_lfu or (
            self._admitter is not None and admission_counts_occurrences
        )
        # Tables are grouped on it too (see DynamicEmbTableOptions), so it holds
        # for the whole group: every table takes a score per key, or none does.
        self.per_key_score: bool = any(
            option.takes_score_per_key for option in self._dynamicemb_options
        )
        self._prefetch_states: Deque[PrefetchState] = deque()
        # Hook of the hierarchical dist (shard/hier_output_dist.py, set by
        # HierGroupedEmbeddingsLookup): where to put the sequence lookup
        # output, in training and in eval (OutputAlloc).
        self.output_alloc: Optional[OutputAlloc] = None

        # TODO:1->10
        self._empty_tensor = nn.Parameter(
            torch.empty(
                10,
                requires_grad=True,
                device=torch.device(self.device_id),
                dtype=checkpoint_dtype(self.embedding_dtype),
            )
        )

    def _create_cache_storage(self) -> None:
        self._cache: Optional[Cache] = None
        self._external_storage: Optional[Storage] = None
        self._caching = any(option.caching for option in self._dynamicemb_options)

        for option in self._dynamicemb_options:
            if option.training:
                assert (
                    self._optimizer_type != EmbOptimType.NONE
                ), "Optimizer type must be set for training mode."
            else:
                if self._optimizer_type != EmbOptimType.NONE:
                    self._optimizer_type = EmbOptimType.NONE
                    warnings.warn(
                        "Set optimizer type to NONE as not on training mode.",
                        UserWarning,
                    )

        value_dims = [
            option.dim + self._optimizer.get_state_dim(option.dim)
            for option in self._dynamicemb_options
        ]
        table_bytes = [
            option.max_capacity * DTYPE_NUM_BYTES[option.embedding_dtype] * value_dim
            for option, value_dim in zip(self._dynamicemb_options, value_dims)
        ]
        total_memory = sum(table_bytes)
        local_hbm = sum(
            option.local_hbm_for_values for option in self._dynamicemb_options
        )
        # The layout is chosen for the group (above, from the sums), but when it
        # splits rows between HBM and the next tier each table keeps the share
        # its own budget buys: a budget the planner gave one table is not
        # spread over its groupmates, nor is a spare one lent to them.
        hbm_fractions = [
            min(1.0, option.local_hbm_for_values / nbytes) if nbytes > 0 else 1.0
            for option, nbytes in zip(self._dynamicemb_options, table_bytes)
        ]

        if total_memory > local_hbm:
            # Data does not fit entirely in HBM.
            if self._caching:
                # Caching mode: HBM cache + host/PS storage
                if local_hbm <= 0:
                    raise ValueError(
                        "Can't use caching mode as the reserved HBM size is too small."
                    )

                PS = self._dynamicemb_options[0].external_storage
                if PS and any(
                    has_no_eviction(option.score_strategy)
                    for option in self._dynamicemb_options
                ):
                    # The cache rejects NO_EVICTION (it enables overflow, see
                    # create_table_state), and a NO_EVICTION storage never
                    # evicts, so nothing would ever reach a PS below it.
                    raise NotImplementedError(
                        "NO_EVICTION is not supported with external_storage."
                    )
                local_ddr = sum(
                    option.local_ddr_for_values for option in self._dynamicemb_options
                )
                # What a cache sits on, from the options (see CachePolicy): our own
                # storage whenever there is no PS, or the PS comes with a DDR
                # budget for it; else the PS alone.
                cache_policy = (
                    CachePolicy.NINE if PS and local_ddr <= 0 else CachePolicy.INCLUSIVE
                )
                if cache_policy == CachePolicy.NINE and any(
                    isinstance(option.score_strategy, tuple)
                    for option in self._dynamicemb_options
                ):
                    # The cache owns the scores here and the PS is handed one
                    # word per key; a compound strategy keeps two (LruLfu), which
                    # the cache's refused-key report and the write-back cannot carry.
                    raise NotImplementedError(
                        "A compound score_strategy (e.g. (TIMESTAMP, LFU)) is not "
                        "supported with an external_storage and no "
                        "global_ddr_for_values (the cache-over-PS NINE path). Give "
                        "the tables a global_ddr_for_values budget, or use a single "
                        "score_strategy."
                    )
                if not PS and any(
                    option.global_ddr_for_values > 0 or option.local_ddr_for_values > 0
                    for option in self._dynamicemb_options
                ):
                    warnings.warn(
                        "global_ddr_for_values is ignored without an "
                        "external_storage: the DynamicEmbStorage below the cache "
                        "then holds the whole table.",
                        UserWarning,
                    )

                cache_options = deepcopy(self._dynamicemb_options)
                for cache_option, frac in zip(cache_options, hbm_fractions):
                    cache_option.bucket_capacity = 1024
                    cap = _budget_capacity(
                        cache_option.max_capacity, frac, cache_option.bucket_capacity
                    )
                    cache_option.max_capacity = min(cache_option.max_capacity, cap)
                    cache_option.init_capacity = min(cache_option.max_capacity, cap)

                if cache_policy == CachePolicy.INCLUSIVE:
                    # The cache ranks by timestamp only; the storage below it is
                    # a superset and owns every key's score (and the no-eviction
                    # mode, which cache overflow rejects, see create_table_state).
                    for cache_option in cache_options:
                        cache_option.score_strategy = DynamicEmbScoreStrategy.TIMESTAMP
                        cache_option.evict_strategy = DynamicEmbEvictStrategy.LRU
                # Under NINE the cache keeps the table's own strategy: it owns
                # the scores, and the PS only stores what it is given.

                self._cache = DynamicEmbCache(
                    cache_options,
                    self._optimizer,
                    value_gate=TableAccessGate() if not PS else None,
                )

                storage_options = deepcopy(self._dynamicemb_options)
                for storage_option in storage_options:
                    storage_option.local_hbm_for_values = 0
                if cache_policy == CachePolicy.NINE:
                    # No storage of ours: the PS is the tier below the cache.
                    self._storage = PS(storage_options, self._optimizer)
                    self._storage_layout = StorageLayout(
                        StorageTier.HBM | StorageTier.EXTERNAL, cache_policy
                    )
                else:
                    # The PS (if any) is built on the whole table's options, as
                    # it owns whatever the storage cannot hold.
                    ps_options = deepcopy(storage_options)
                    if PS:
                        # Each table keeps the share its own DDR budget buys.
                        for storage_option, nbytes in zip(storage_options, table_bytes):
                            frac = (
                                min(1.0, storage_option.local_ddr_for_values / nbytes)
                                if nbytes > 0
                                else 1.0
                            )
                            cap = _budget_capacity(
                                storage_option.max_capacity,
                                frac,
                                storage_option.bucket_capacity,
                            )
                            storage_option.max_capacity = min(
                                storage_option.max_capacity, cap
                            )
                            storage_option.init_capacity = min(
                                storage_option.init_capacity or cap, cap
                            )
                    # Under a cache the cache pins the slots a batch uses, never
                    # the storage's, so its per-slot reference counter would only
                    # take (a lot of) memory.
                    self._storage = DynamicEmbStorage(
                        storage_options, self._optimizer, use_ref_counter=False
                    )
                    if PS:
                        # The PS sits below the storage: the storage owns scores
                        # and the freshest values, the PS only holds what it
                        # evicted.
                        self._external_storage = PS(ps_options, self._optimizer)
                    self._storage_layout = StorageLayout(
                        StorageTier.HBM
                        | StorageTier.DDR
                        | (StorageTier.EXTERNAL if PS else StorageTier(0)),
                        cache_policy,
                    )
            else:
                # No caching and no HBM budget for values: single-tier host/PS storage.
                if local_hbm <= 0:
                    storage_options = deepcopy(self._dynamicemb_options)
                    for storage_option in storage_options:
                        storage_option.local_hbm_for_values = 0
                    PS = storage_options[0].external_storage
                    if PS and any(o.takes_score_per_key for o in storage_options):
                        # The external store is the only tier and is asked
                        # directly; its find() has no score per key to take.
                        raise NotImplementedError(
                            "score_strategy PRECISE_CUSTOMIZED is not supported "
                            "with external_storage as the only storage tier "
                            "(caching=False and no HBM budget for values)."
                        )
                    self._storage = (
                        PS(storage_options, self._optimizer)
                        if PS
                        # Host-side values: the generic (DEFAULT) path, which
                        # pins no slot, so no per-slot reference counter.
                        else DynamicEmbStorage(
                            storage_options, self._optimizer, use_ref_counter=False
                        )
                    )
                    self._storage_layout = StorageLayout(
                        StorageTier.EXTERNAL if PS else StorageTier.DDR
                    )
                else:
                    # No caching: HybridStorage (HBM tier + host tier)
                    if any(
                        opt.external_storage is not None
                        for opt in self._dynamicemb_options
                    ):
                        warnings.warn(
                            "external_storage is ignored in HybridStorage mode. "
                            "Set caching=True to use external storage.",
                            UserWarning,
                        )
                    hbm_options = deepcopy(self._dynamicemb_options)
                    for hbm_option, frac in zip(hbm_options, hbm_fractions):
                        hbm_option.bucket_capacity = 1024
                        cap = max(1, int(hbm_option.max_capacity * frac))
                        hbm_option.max_capacity = min(hbm_option.max_capacity, cap)
                        hbm_option.init_capacity = hbm_option.max_capacity

                    host_options = deepcopy(self._dynamicemb_options)
                    for host_option, frac in zip(host_options, hbm_fractions):
                        host_option.local_hbm_for_values = 0
                        cap = max(1, int(host_option.max_capacity * (1.0 - frac)))
                        host_option.max_capacity = min(host_option.max_capacity, cap)
                        host_option.init_capacity = min(host_option.init_capacity, cap)

                    # Nor does it take a score per key: the scores of the input
                    # reach a storage, and this one has two tiers to place them in.
                    if any(
                        option.takes_score_per_key
                        for option in self._dynamicemb_options
                    ):
                        raise NotImplementedError(
                            "score_strategy PRECISE_CUSTOMIZED is not supported with "
                            "HybridStorage (non-caching partial-HBM storage). Use "
                            "caching=True or a single-tier configuration."
                        )

                    # HybridStorage does not support NO_EVICTION yet: its tiers
                    # still use the hash slot as the value row, and its
                    # slot_index packs only a tier bit and the key slot.
                    if has_no_eviction(self._dynamicemb_options[0].score_strategy):
                        raise ValueError(
                            "NO_EVICTION is not supported with HybridStorage "
                            "(non-caching partial-HBM storage). Use caching=True "
                            "(the backing store keeps NO_EVICTION) or a single-tier "
                            "configuration."
                        )

                    self._storage = HybridStorage(
                        hbm_options, host_options, self._optimizer
                    )
                    self._storage_layout = StorageLayout(
                        StorageTier.HBM | StorageTier.DDR
                    )
        else:
            # HBM-only: everything fits in GPU memory.
            if any(
                opt.external_storage is not None for opt in self._dynamicemb_options
            ):
                warnings.warn(
                    "external_storage is ignored in HBM-only mode "
                    "(total_memory <= local_hbm_for_values). "
                    "Reduce local_hbm_for_values to enable external storage.",
                    UserWarning,
                )
            self._storage = DynamicEmbStorage(self._dynamicemb_options, self._optimizer)
            self._storage_layout = StorageLayout(StorageTier.HBM)

        _print_memory_consume(
            self._table_names,
            self._storage,
            self._cache,
            self._storage_layout,
            self._dynamicemb_options,
            self._optimizer,
            self.device_id,
            self._optimizer_type,
        )

    def _create_initializers(self) -> None:
        """One initializer per module, not per table.

        The tables share a value buffer, so a row is addressed by its position
        in that buffer; a MultiTableInitializer turns that position into the
        owning table's parameters. Tables are only grouped by initializer mode,
        so their parameters really can differ -- and do by default, since an
        unbounded UNIFORM resolves against each table's num_embeddings.
        """
        device = torch.device(f"cuda:{self.device_id}")
        if self.embedding_dtype == FP8_STORAGE_DTYPE:
            for name, option in zip(self._table_names, self._dynamicemb_options):
                risk = fp8_out_of_range_risk(option.initializer_args)
                if risk is not None:
                    warnings.warn(
                        f"Table {name} stores fp8 weights, which hold values "
                        f"up to +-{FP8_MAX_VALUE:g} and saturate larger ones "
                        f"to it without notice, but it has a {risk}: some "
                        f"initial weights may be clipped."
                    )
        self._initializer = MultiTableInitializer.create(
            [option.initializer_args for option in self._dynamicemb_options], device
        )
        self._eval_initializer = MultiTableInitializer.create(
            [option.eval_initializer_args for option in self._dynamicemb_options],
            device,
        )

    def _create_admitter(self) -> None:
        """Turn the tables' admission configurations into the one this runs.

        The configurations the caller wrote are inert; this is where the
        admitter's device state -- a counter's hash table, an initializer's
        per-table parameters -- is allocated. Whatever of it has to be
        checkpointed and accounted for comes back through ``state()``.
        """
        table_strategies = [
            option.admit_strategy for option in self._dynamicemb_options
        ]
        if all(strategy is None for strategy in table_strategies):
            self._admitter = None
            self._admission_counter = None
            return
        if any(strategy is None for strategy in table_strategies):
            # Unreachable while admit_strategy is part of the grouping key;
            # say so rather than let a None reach the forward.
            raise ValueError(
                "Either every table of a module has an admission strategy or "
                "none does."
            )
        # The planner and physical table may have rounded the requested width.
        # Resolve only built-in frequency counters, once the storage exists.
        if isinstance(self._storage, (DynamicEmbStorage, HybridStorage)):
            storage_bucket_capacity = self._bucket_capacity_of(self._storage)
            table_strategies = [
                strategy.with_storage_bucket_capacity(storage_bucket_capacity)
                if type(strategy) is FrequencyAdmissionStrategy
                else strategy
                for strategy in table_strategies
            ]
        self._admitter = type(table_strategies[0]).create_admitter(
            table_strategies, torch.device(f"cuda:{self.device_id}")
        )
        self._admission_counter = self._admitter.state()

    def _create_optimizer(
        self,
        optimizer_type: OptimType,
        stochastic_rounding: bool,
        gradient_clipping: bool,
        max_gradient: float,
        max_norm: float,
        learning_rate: float,
        eps: float,
        initial_accumulator_value: float,
        beta1: float,
        beta2: float,
        weight_decay: float,
        eta: float,
        momentum: float,
        weight_decay_mode: WeightDecayMode,
        counter_based_regularization: Optional[CounterBasedRegularizationDefinition],
        cowclip_regularization: Optional[CowClipDefinition],
        learning_rate_power: float,
        ftrl_beta: float,
        l1_reg: float,
        l2_reg: float,
        group_lasso_reg: float,
        optimizer_state_dtype: Optional[torch.dtype],
    ) -> BaseDynamicEmbeddingOptimizer:
        self._optimizer_type = optimizer_type
        self.stochastic_rounding = stochastic_rounding

        self.weight_decay_mode = weight_decay_mode
        if (weight_decay_mode == WeightDecayMode.COUNTER) != (
            counter_based_regularization is not None
        ):
            raise AssertionError(
                "Need to set weight_decay_mode=WeightDecayMode.COUNTER together with valid counter_based_regularization"
            )
        if (weight_decay_mode == WeightDecayMode.COWCLIP) != (
            cowclip_regularization is not None
        ):
            raise AssertionError(
                "Need to set weight_decay_mode=WeightDecayMode.COWCLIP together with valid cowclip_regularization"
            )

        self._used_rowwise_adagrad_with_counter: bool = (
            optimizer_type == EmbOptimType.EXACT_ROWWISE_ADAGRAD
            and (
                weight_decay_mode in (WeightDecayMode.COUNTER, WeightDecayMode.COWCLIP)
            )
        )

        if counter_based_regularization is None:
            counter_based_regularization = CounterBasedRegularizationDefinition()
        if cowclip_regularization is None:
            cowclip_regularization = CowClipDefinition()
        self._max_counter_update_freq: int = -1
        # Extract parameters from CounterBasedRegularizationDefinition or CowClipDefinition
        # which are passed as entries for OptimizerArgs
        if self._used_rowwise_adagrad_with_counter:
            if self.weight_decay_mode == WeightDecayMode.COUNTER:
                self._max_counter_update_freq = (
                    counter_based_regularization.max_counter_update_freq
                )
                opt_arg_weight_decay_mode = (
                    counter_based_regularization.counter_weight_decay_mode
                )
                counter_halflife = counter_based_regularization.counter_halflife
            else:
                opt_arg_weight_decay_mode = (
                    cowclip_regularization.counter_weight_decay_mode
                )
                counter_halflife = cowclip_regularization.counter_halflife
        else:
            opt_arg_weight_decay_mode = weight_decay_mode
            # Default: -1, no decay applied, as a placeholder for OptimizerArgs
            # which should not be effective when CounterBasedRegularizationDefinition
            # and CowClipDefinition are not used
            counter_halflife = -1

        optimizer_args = OptimizerArgs(
            stochastic_rounding=stochastic_rounding,
            gradient_clipping=gradient_clipping,
            max_gradient=max_gradient,
            max_norm=max_norm,
            learning_rate=learning_rate,
            eps=eps,
            initial_accumulator_value=initial_accumulator_value,
            beta1=beta1,
            beta2=beta2,
            weight_decay=weight_decay,
            weight_decay_mode=opt_arg_weight_decay_mode.value,
            eta=eta,
            momentum=momentum,
            counter_halflife=counter_halflife,
            adjustment_iter=counter_based_regularization.adjustment_iter,
            adjustment_ub=counter_based_regularization.adjustment_ub,
            learning_rate_mode=counter_based_regularization.learning_rate_mode.value,
            grad_sum_decay=counter_based_regularization.grad_sum_decay.value,
            tail_id_threshold=counter_based_regularization.tail_id_threshold.val,
            is_tail_id_thresh_ratio=int(
                counter_based_regularization.tail_id_threshold.is_ratio
            ),
            total_hash_size=0,
            weight_norm_coefficient=cowclip_regularization.weight_norm_coefficient,
            lower_bound=cowclip_regularization.lower_bound,
            regularization_mode=weight_decay_mode.value,
            learning_rate_power=learning_rate_power,
            ftrl_beta=ftrl_beta,
            l1_reg=l1_reg,
            l2_reg=l2_reg,
            group_lasso_reg=group_lasso_reg,
            optimizer_state_dtype=optimizer_state_dtype,
        )
        self._optimizer_args = optimizer_args

        if optimizer_type in (EmbOptimType.NONE, EmbOptimType.SGD):
            optimizer = SGDDynamicEmbeddingOptimizer(
                optimizer_args,
            )
        elif optimizer_type == EmbOptimType.EXACT_SGD:
            optimizer = SGDDynamicEmbeddingOptimizer(
                optimizer_args,
            )
        elif optimizer_type == EmbOptimType.ADAM:
            optimizer = AdamDynamicEmbeddingOptimizer(
                optimizer_args,
            )
        elif optimizer_type == EmbOptimType.EXACT_ADAGRAD:
            optimizer = AdaGradDynamicEmbeddingOptimizer(
                optimizer_args,
            )
        elif optimizer_type == EmbOptimType.EXACT_ROWWISE_ADAGRAD:
            optimizer = RowWiseAdaGradDynamicEmbeddingOptimizer(
                optimizer_args,
                self.embedding_dtype,
            )
        elif optimizer_type == DynamicEmbOptimType.FTRL:
            optimizer = FTRLDynamicEmbeddingOptimizer(
                optimizer_args,
            )
        else:
            raise ValueError(
                f"Not supported optimizer type ,optimizer type = {optimizer_type} {type(optimizer_type)} {optimizer_type.value}."
            )
        optimizer.get_state_dtype(self.embedding_dtype)
        return optimizer

    def split_embedding_weights(self) -> List[Tensor]:
        """
        Returns a list of weights, split by table
        """
        splits = []
        for t, _ in enumerate(self._dynamicemb_options):
            splits.append(
                torch.empty(
                    (1, 1),
                    device=torch.device("cuda"),
                    dtype=checkpoint_dtype(self.embedding_dtype),
                )
            )
        return splits

    def _flush_cache(self) -> None:
        flush_cache(
            self._cache,
            self._storage,
            self._external_storage,
            cache_owns_scores=self._storage_layout.cache_policy == CachePolicy.NINE,
        )

    def _writeback_waits(self):
        if isinstance(self._storage, (DynamicEmbStorage, HybridStorage)):
            for tier in self._storage.tables:
                yield tier.buffers._await_writeback

    def drain(self) -> None:
        """Join submitted work. Finish queued forwards and backwards first."""
        drain_tables([self])

    def flush(self) -> None:
        self._execution.check()
        if self._caching and self._cache is not None:
            with self._execution.submission(), self._execution.values(self._cache):
                self._flush_cache()

    @maintenance
    def reset_cache_states(self) -> None:
        """Clear cache slots after outstanding batches have released their pins."""
        if self._caching and self._cache is not None:
            if (
                self._storage_layout.cache_policy == CachePolicy.INCLUSIVE
                and self._external_storage is None
            ):
                # Placement can leave the only valid value in the cache.
                with self._execution.values(self._cache):
                    self._flush_cache()
                    self._cache.reset()
            else:
                self._cache.reset()

    @property
    def table_names(self) -> List[str]:
        return self._table_names

    @property
    def dynamicemb_options(self) -> List[DynamicEmbTableOptions]:
        """Per table, the options it was built with -- the planner's, after
        sharding: ``bucket_capacity``, ``max_capacity`` and, for a ``hash_bucket``
        table, ``global_capacity`` are the values the table really uses."""
        return self._dynamicemb_options

    @property
    def shard_ranks(self) -> List[int]:
        """The global ranks that hold these tables, in shard order."""
        return self._shard_ranks

    @property
    def optimizer(
        self,
    ) -> BaseDynamicEmbeddingOptimizer:
        return self._optimizer

    @property
    def tables(self) -> Storage:
        """Physical storage. Flush before reading cache-resident values directly."""
        return self._storage

    @property
    def cache(self) -> Optional[Cache]:
        return self._cache

    def set_record_cache_metrics(self, record: bool) -> None:
        if self._cache is not None:
            self._cache.set_record_cache_metrics(record)

    def set_learning_rate(self, lr: float) -> None:
        self._optimizer.set_learning_rate(lr)

    @property
    def enable_prefetch(
        self,
    ) -> None:
        return self._enable_prefetch

    @enable_prefetch.setter
    def enable_prefetch(self, value: bool):
        self._enable_prefetch = value

    def forward(
        self,
        indices: Tensor,
        offsets: Tensor,
        frequency_counters: Optional[Tensor] = None,
        pooling_weights: Optional[Tensor] = None,
        feature_requires_grad: Optional[Tensor] = None,
        # 2D tensor of batch size for each rank and feature.
        # Shape (number of features, number of ranks)
        batch_size_per_feature_per_rank: Optional[List[List[int]]] = None,
        total_unique_indices: Optional[int] = None,
        scores: Optional[Tensor] = None,
        unpooled: bool = False,
    ) -> List[Tensor]:
        self._check_scores(scores, indices)
        if indices.dtype != self.index_type:
            indices = indices.to(self.index_type)
        if offsets.dtype != torch.int64:
            offsets = offsets.long()

        for table_name in self._table_names:
            if table_name not in self._scores.keys():
                raise RuntimeError(
                    f"Must set score for table '{table_name}' whose score_strategy is customized."
                )

        feature_batch_size = offsets.numel() - 1
        assert feature_batch_size > 0, "feature_batch_size must be greater than 0"
        assert (
            feature_batch_size % self.feature_num == 0
        ), "feature_batch_size must be divisible by feature_num"
        batch_size = (
            feature_batch_size // self.feature_num if self.feature_num > 0 else 0
        )
        # Built per call because batch_size comes from the input; see
        # dynamicemb/lookup/embedding_layout.py for what the fields mean.
        layout = EmbeddingLayout(
            pooling_mode=DynamicEmbPoolingMode.NONE if unpooled else self.pooling_mode,
            batch_size=batch_size,
            feature_num=self.feature_num,
            num_keys=indices.numel(),
            total_D=self.total_D,
            max_D=self.max_D,
            common_D=self.common_D,
            D_offsets=self.D_offsets_t,
            feature_dims_vec4=self.feature_dims_vec4,
        )
        if unpooled:
            # The requester applies any per-sample weights when it pools the rows.
            pooling_weights = None
        if pooling_weights is not None:
            if frequency_counters is not None:
                # Both are fed from the single KJT weights channel: the
                # sequence path reads it as LFU frequency counters, the
                # weighted-pooling path as per-sample weights. One KJT cannot
                # mean both, so receiving both signals a misrouted caller.
                raise ValueError(
                    "pooling_weights and frequency_counters are mutually "
                    "exclusive (both are derived from KeyedJaggedTensor "
                    "weights); got both."
                )
            if layout.pooling_mode != DynamicEmbPoolingMode.SUM:
                raise ValueError(
                    "pooling_weights requires pooling_mode=SUM (weighted pooling "
                    f"is only supported for SUM, got {layout.pooling_mode})."
                )
            if pooling_weights.dtype != torch.float32:
                raise ValueError(
                    f"pooling_weights must be float32, got {pooling_weights.dtype}."
                )
            if pooling_weights.numel() != indices.numel():
                raise ValueError(
                    "pooling_weights.numel() "
                    f"({pooling_weights.numel()}) must equal indices.numel() "
                    f"({indices.numel()})."
                )
            # The backward returns no gradient for the weights, so autograd
            # would treat theirs as zero and a module producing learned weights
            # would train as if it were detached -- silently, since a None
            # gradient is not an error. Reject that outright rather than let it
            # look like it works. Guarded on grad mode so eval under no_grad()
            # accepts weights that merely happen to carry requires_grad.
            if torch.is_grad_enabled() and pooling_weights.requires_grad:
                raise ValueError(
                    "pooling_weights with requires_grad=True is not supported: "
                    "no gradient is computed for them, so learned per-position "
                    "weights cannot train. Pass detached weights, or compute "
                    "the weight gradient outside this module."
                )

        self._execution.check()
        if not self.training:
            # Evaluation reads the cache and the one storage below it. A PS that
            # is that storage (NINE, or EXTERNAL only) is read; a PS behind our
            # own storage (HBM|DDR|EXTERNAL) is not, so a key spilled to it
            # would be treated as missing.
            tiers = self._storage_layout.tiers
            if StorageTier.EXTERNAL in tiers and StorageTier.DDR in tiers:
                raise RuntimeError(
                    "Evaluation does not read external_storage: a key spilled to "
                    "it would be treated as missing. Train with external_storage "
                    "unset, or do not call eval() on this module."
                )
            frequency_counters = self._counters_for_group(frequency_counters)
            table_scores = [self._scores[name] for name in self._table_names]
            fused_score = self._reduce_table_scores(table_scores)
            if isinstance(self._cache, DynamicEmbCache):
                self._cache.training = False
                self._cache.set_score(fused_score)
            if isinstance(self._storage, (DynamicEmbStorage, HybridStorage)):
                self._storage.training = False
                self._storage.set_score(fused_score)
            with self._execution.values(self._cache):
                return dynamicemb_eval_forward(
                    indices,
                    offsets,
                    self._cache,
                    self._storage,
                    self.feature_offsets,
                    self.output_dtype,
                    self._eval_initializer,
                    layout,
                    self._evict_strategy,
                    frequency_counters,
                    pooling_weights,
                    self.output_alloc,
                )

        if any([not o.training for o in self._dynamicemb_options]):
            raise RuntimeError(
                "BatchedDynamicEmbeddingTables does not support training when some tables are in eval mode."
            )

        self._execution.check_forward(self._storage_layout)
        if not self._prefetch_states:
            # A forward that prefetches for itself has the output of a sequence
            # lookup filled, for the keys the cache already has, by the prefetch.
            sequence_output = None
            if (
                not layout.is_pooling
                and self.output_alloc is None
                and self._admitter is None
                and isinstance(self._cache, DynamicEmbCache)
                and self.output_dtype == self._cache._state.buffers.dtype
            ):
                sequence_output = torch.empty(
                    *layout.sequence_shape(),
                    dtype=self.output_dtype,
                    device=indices.device,
                )
            self._prefetch(
                indices,
                offsets,
                forward_stream=None,
                prefill_sequence=True,
                frequency_counters=frequency_counters,
                scores=scores,
                sequence_output=sequence_output,
            )
        if (
            self.output_alloc is not None
            and self._prefetch_states[0].sequence_output is not None
        ):
            raise ValueError("sequence_output and output_alloc are mutually exclusive")
        with self._execution.submission():
            prefetch_state = self._prefetch_states.popleft()
            self._execution.num_active_batches += 1
            stream = torch.cuda.current_stream(indices.device)
            prefetch_state.wait_on(stream)
            prefetch_state.record_stream(stream)

            res = DynamicEmbeddingFunction.apply(
                prefetch_state,
                offsets,
                self._cache,
                self._storage,
                self.output_dtype,
                self._initializer,
                self._optimizer,
                layout,
                self._admitter,
                self._evict_strategy,
                pooling_weights,
                self._empty_tensor,
                self.output_alloc,
            )
            # Grad-mode forwards keep their slot pins until backward. Without an
            # autograd graph, release on this stream after the gather consumed them.
            if not res.requires_grad:
                if prefetch_state.placement is not None:
                    release_batch_pins(prefetch_state.placement, prefetch_state.table_gate)
                self._execution.num_active_batches -= 1
        if isinstance(self._cache, DynamicEmbCache):
            self._cache.training = False
        if isinstance(self._storage, (DynamicEmbStorage, HybridStorage)):
            self._storage.training = False

        return res

    def _check_scores(self, scores: Optional[Tensor], indices: Tensor) -> None:
        """The scores must come exactly when the tables take a score per key.

        Evaluation reads no score, so it may go without them.
        """
        if scores is None:
            if self.per_key_score and self.training:
                raise ValueError(
                    "These tables take a score per key (PRECISE_CUSTOMIZED), "
                    "but no scores were given."
                )
            return
        if not self.per_key_score:
            raise ValueError(
                "Scores were given to tables that do not take a score per key."
            )
        if scores.dtype != torch.int64 or scores.numel() != indices.numel():
            raise ValueError(
                "scores must be int64, one per index; got "
                f"{scores.dtype} x {scores.numel()} for {indices.numel()} indices."
            )
        # Reading the values to look for a negative one waits for the device, so
        # it is done only for a table that asked to be checked: an error stops
        # on it, a warning says so.
        modes = {option.safe_check_mode for option in self._dynamicemb_options}
        if modes == {DynamicEmbCheckMode.IGNORE} or not bool((scores < 0).any()):
            return
        if DynamicEmbCheckMode.ERROR in modes:
            raise ValueError("scores must be non-negative.")
        warnings.warn(
            "scores must be non-negative; a negative one is read as a very large "
            "score by the table."
        )

    def _counters_for_group(
        self, frequency_counters: Optional[Tensor]
    ) -> Optional[Tensor]:
        """Return ``frequency_counters`` only if this group consumes them."""
        return frequency_counters if self._consumes_frequency_counters else None

    def prefetch(
        self,
        indices: Tensor,
        offsets: Tensor,
        forward_stream: Optional[torch.cuda.Stream] = None,
        batch_size_per_feature_per_rank: Optional[List[List[int]]] = None,
        frequency_counters: Optional[Tensor] = None,
        scores: Optional[Tensor] = None,
        sequence_output: Optional[Tensor] = None,
    ) -> None:
        """Queue placements for forward. A supplied sequence buffer is filled by forward."""
        self._execution.check()
        if sequence_output is not None:
            if self.output_alloc is not None:
                raise ValueError("sequence_output and output_alloc are mutually exclusive")
            if not self.training or self.pooling_mode != DynamicEmbPoolingMode.NONE:
                raise ValueError("sequence_output requires a training sequence lookup")
            if (
                sequence_output.device != indices.device
                or sequence_output.dtype != self.output_dtype
                or sequence_output.shape != (indices.numel(), self.common_D)
                or sequence_output.stride(1) != 1
                or (indices.numel() > 1 and sequence_output.stride(0) < self.common_D)
                or sequence_output.requires_grad
            ):
                raise ValueError(
                    "sequence_output must be a detached row-major buffer with the output dtype and "
                    "one embedding row per input on the indices device"
                )
        self._prefetch(
            indices, offsets, forward_stream, frequency_counters, scores, sequence_output,
            prefill_sequence=False,
        )

    def _prefetch(
        self,
        indices: Tensor,
        offsets: Tensor,
        forward_stream: Optional[torch.cuda.Stream],
        frequency_counters: Optional[Tensor],
        scores: Optional[Tensor],
        sequence_output: Optional[Tensor],
        *,
        prefill_sequence: bool,
    ) -> None:
        """Prefetch keys into the cache/storage on the current CUDA stream.

        Args:
            indices: 1-D key tensor, normalized to ``self.index_type``.
            offsets: 1-D jagged offsets tensor, normalized to ``torch.int64``.
            forward_stream: Stream on which ``forward`` will consume the
                prefetched state, or ``None`` for synchronous prefetch.
            frequency_counters: Optional per-key occurrence counts for LFU or
                frequency admission.
            scores: Optional per-key int64 scores for ``PRECISE_CUSTOMIZED``
                tables.
        """
        self._check_scores(scores, indices)
        if not self.training:
            return
        current_stream = torch.cuda.current_stream(indices.device)
        if forward_stream is not None:
            assert current_stream != forward_stream, (
                "prefetch_stream and forward_stream should not be the same stream"
            )
            self.prefetch_stream = current_stream
            indices.record_stream(current_stream)
            offsets.record_stream(current_stream)
        if indices.dtype != self.index_type:
            indices = indices.to(self.index_type)
        if offsets.dtype != torch.int64:
            offsets = offsets.long()

        if scores is not None:
            # The kernels below read the scores on this stream, possibly after the
            # caller has let go of them; a caller that made them on another stream
            # would otherwise see their memory reused underneath those kernels.
            scores.record_stream(current_stream)

        frequency_counters = self._counters_for_group(frequency_counters)
        if frequency_counters is not None and frequency_counters.is_cuda:
            frequency_counters.record_stream(current_stream)

        table_scores = [self._scores[name] for name in self._table_names]
        fused_score = self._reduce_table_scores(table_scores)
        if isinstance(self._cache, DynamicEmbCache):
            self._cache.training = True
            self._cache.set_score(fused_score)
        if isinstance(self._storage, (DynamicEmbStorage, HybridStorage)):
            self._storage.training = True
            self._storage.set_score(fused_score)

        state = dynamicemb_prefetch(
            indices,
            offsets,
            self._cache,
            self._storage,
            self._storage_layout,
            self.feature_offsets,
            self._initializer,
            forward_stream,
            self._evict_strategy,
            frequency_counters,
            self._admitter,
            optimizer=self._optimizer,
            external_storage=self._external_storage,
            scores=scores,
            table_gate=self._table_gate,
            sequence_output=sequence_output,
            prefill_sequence=prefill_sequence,
            execution=self._execution,
            pending_prefetches=len(self._prefetch_states),
        )
        with self._execution.submission():
            self._prefetch_states.append(state)
            self._update_score()

    def set_score(
        self,
        named_score: Dict[str, int],
    ) -> None:
        table_names: List[str] = named_score.keys()
        table_scores: List[int] = named_score.values()
        for table_name, table_score in zip(table_names, table_scores):
            if not isinstance(table_score, int):
                raise ValueError(
                    f"Table's score is expect to int but got {type(table_score)}"
                )
            if table_score == 0:
                raise ValueError(f"Can't set table's score to 0.")
            index = self._table_names.index(table_name)
            if self._dynamicemb_options[index].takes_score_per_key:
                raise ValueError(
                    f"Table '{table_name}' takes a score per key "
                    "(PRECISE_CUSTOMIZED); its scores come with the input, "
                    "not from set_score."
                )
            # The score part, so that (NO_EVICTION, CUSTOMIZED) -- in either order --
            # takes a user score like CUSTOMIZED does.
            assert (
                get_score_part(self._dynamicemb_options[index].score_strategy)
                == DynamicEmbScoreStrategy.CUSTOMIZED
            ), "Can only set score for table whose score_strategy is DynamicEmbScoreStrategy.CUSTOMIZED (alone, or with NO_EVICTION)."

            if table_name in self._scores and self._scores[table_name] > table_score:
                if warning_for_cstm_score():
                    warnings.warn(
                        f"New set score is less than the old one for table '{table_name}': {table_score} < {self._scores[table_name]}",
                        UserWarning,
                    )
            self._scores[table_name] = table_score

    def get_score(self) -> Dict[str, int]:
        """Return current score per table. For any table whose score strategy
        carries a device-timestamp column (single TIMESTAMP, or a compound strategy
        that includes TIMESTAMP, whose incremental dump thresholds on that column),
        returns device_timestamp(); otherwise returns the stored score."""
        result: Dict[str, int] = {}
        ts: Optional[int] = None
        for table_name, option in zip(self._table_names, self._dynamicemb_options):
            if score_strategy_has_timestamp_column(option.score_strategy):
                if ts is None:
                    ts = device_timestamp()
                result[table_name] = ts
            else:
                result[table_name] = self._scores[table_name]
        return result

    def erasable_table_ids(self, score_strategy: DynamicEmbScoreStrategy) -> List[int]:
        """The tables an erase by ``score_strategy`` would scan, after checking that it can.

        A table is scanned when its score strategy has ``score_strategy`` as a member
        (``(NO_EVICTION, CUSTOMIZED)`` has ``CUSTOMIZED``, and ``(TIMESTAMP, LFU)`` has
        both ``TIMESTAMP`` and ``LFU``); one with no score, which is ``NO_EVICTION``
        alone, is not. Raises if a table that would be scanned cannot be: its storage
        cannot be scanned. Nothing to scan is an empty list, not an error.
        """
        table_ids = []
        for table_id, option in enumerate(self._dynamicemb_options):
            part = get_score_part(option.score_strategy)
            if part is None:
                continue
            if part == score_strategy or (
                isinstance(part, tuple) and score_strategy in part
            ):
                table_ids.append(table_id)
        if table_ids and not self._storage_layout.erasable:
            raise NotImplementedError(
                "erase by score needs a single-tier storage (HBM-only or host-only) "
                "or a cache over host storage, with no external storage. This module "
                f"is {self._storage_layout}."
            )
        return table_ids

    def get_erase_table_ids(
        self,
        score_strategy: DynamicEmbScoreStrategy,
        table_names: Optional[Sequence[str]] = None,
    ) -> List[int]:
        """The tables an erase by ``score_strategy`` scans: :meth:`erasable_table_ids`,
        narrowed to ``table_names`` when they are given, in table order. Raises if a name
        is not a table of this module, or names a table that ``score_strategy`` does not
        erase."""
        check_table_names(table_names)
        table_ids = self.erasable_table_ids(score_strategy)
        if table_names is None:
            return table_ids
        unknown = [name for name in table_names if name not in self._table_names]
        if unknown:
            raise ValueError(
                f"table_names {unknown} are not tables of this module, whose tables "
                f"are {self._table_names}."
            )
        erasable = {self._table_names[table_id] for table_id in table_ids}
        refused = [name for name in table_names if name not in erasable]
        if refused:
            raise ValueError(
                f"Tables {refused} are not erased by {score_strategy}: their score "
                f"strategy does not have it as a member."
            )
        wanted = set(table_names)
        return [
            table_id for table_id in table_ids if self._table_names[table_id] in wanted
        ]

    def erase_score_word(
        self, score_strategy: DynamicEmbScoreStrategy, table_ids: Sequence[int]
    ) -> Optional[int]:
        """The score word an erase by ``score_strategy`` compares in ``table_ids``:
        ``None`` for tables that keep one, else the place of ``score_strategy`` in their
        physical layout, whatever the tuple order (``TIMESTAMP`` is word 0 and ``LFU``
        word 1 of a ``(TIMESTAMP, LFU)`` table)."""
        # The tables of a module share one key map, so one score layout.
        part = get_score_part(self._dynamicemb_options[table_ids[0]].score_strategy)
        if not isinstance(part, tuple):
            return None
        return get_physical_score_order(part).index(score_strategy)

    def erase_by_score_async(
        self,
        score_strategy: DynamicEmbScoreStrategy,
        threshold: int,
        stream: Optional[torch.cuda.Stream] = None,
        chunk_slots: int = ERASE_CHUNK_SLOTS,
        max_in_flight: int = ERASE_MAX_CHUNKS_IN_FLIGHT,
        table_names: Optional[Sequence[str]] = None,
    ) -> EraseHandle:
        """Erase, in the background, the keys whose score is below ``threshold``.

        Only tables whose score strategy has ``score_strategy`` as a member are
        scanned (see :meth:`erasable_table_ids`); with none, the handle is done at
        once and says ``(0, 0)``. ``table_names`` narrows them to the tables named, each
        of which must be one of them (see :meth:`get_erase_table_ids`); ``None`` is all
        of them. Tables that need different thresholds take one call each: the calls on a
        module run one after another, in the order they were made. In a ``(TIMESTAMP,
        LFU)`` table the word compared is the one ``score_strategy`` names
        (:meth:`erase_score_word`). The scan runs on a thread of its own and launches on
        ``stream``, a stream of the tables' device; the call returns at once. Without a
        ``stream`` this one uses a stream of its own, made on first use and kept, and the
        scan overlaps the training. On the stream the training runs on, or the prefetch
        stream, it is queued among the training's kernels and runs correctly, only
        without overlap, which is warned about. Work the training already queued is not
        waited for.

        The scan goes a chunk at a time of at most ``chunk_slots`` slots, with at most
        ``max_in_flight`` chunks launched and not yet finished on the device: smaller
        chunks and fewer in flight disturb the training less and make the scan take
        longer (see ``ERASE_CHUNK_SLOTS``).

        Best effort: a key a prefetched batch is still using is spared, not erased.
        With a cache only the storage behind it is erased, and the cache is neither
        read nor changed. Host-only storage pins no key: one a batch is using is erased
        if its score is below ``threshold``, and that batch's update to it is dropped.

        The scan can overlap training. Maintenance joins it through drain.
        Wait for the handle before evaluation or standalone ``pop_*`` calls.

        Returns an :class:`EraseHandle`; ``result()`` is ``(erased, spared)``.
        """
        self._execution.check()
        check_erase_arguments(
            score_strategy, threshold, stream, chunk_slots, max_in_flight, table_names
        )
        table_ids = self.get_erase_table_ids(score_strategy, table_names)
        if not table_ids:
            return EraseHandle.completed()
        if stream is None:
            stream = self._eraser.own_stream(self.device_id)
        else:
            if stream.device != torch.device("cuda", self.device_id):
                raise ValueError(
                    f"stream is on {stream.device}, the tables are on cuda:{self.device_id}."
                )
            if stream in (
                torch.cuda.current_stream(self.device_id),
                torch.cuda.default_stream(self.device_id),
                self.prefetch_stream,
            ):
                warnings.warn(
                    "The erase runs on a stream the training uses (the current, the "
                    "default or the prefetch stream): it is queued among the training's "
                    "kernels and will not overlap them. Leave stream out, or pass a "
                    "stream of its own, to overlap.",
                    UserWarning,
                    stacklevel=2,
                )
        score_word = self.erase_score_word(score_strategy, table_ids)
        storage, gate = self._storage, self._table_gate
        handle = self._eraser.submit(
            lambda counts: storage.erase_by_score(
                threshold,
                table_ids,
                counts,
                score_word=score_word,
                chunk_slots=chunk_slots,
                chunk_guard=gate,
                max_in_flight=max_in_flight,
            ),
            stream,
        )

        return self._execution.track_erase(handle)

    def fill_tables(
        self,
        load_factor: float = 0.95,
        tolerance: float = 1e-5,
    ) -> None:
        """
        Raise ``key_index_map`` occupancy toward the given load factor using random keys.

        Default ``load_factor`` is ``0.95``; values above ``0.95`` are clamped (see
        :meth:`DynamicEmbStorage.fill_tables`).

        Only supported when backend storage is :class:`DynamicEmbStorage` (not
        ``HybridStorage`` or external PS). Keys are sampled uniformly from
        ``[0, 2**63 - 2]`` (``torch.randint`` cannot use ``high = 2**63``). Only
        the hash map is updated; embedding / optimizer
        slots are not written (typically still zeros from allocation).

        See :meth:`DynamicEmbStorage.fill_tables` for ``tolerance``.
        """
        if not isinstance(self._storage, DynamicEmbStorage):
            raise TypeError(
                "fill_tables requires DynamicEmbStorage; "
                f"got {type(self._storage).__name__}"
            )
        fused_score = max(self.get_score().values())
        self._storage.set_score(fused_score)
        self._storage.fill_tables(load_factor, tolerance)

    def _create_score(self):
        self._scores: Dict[str, int] = {}
        for table_name, option in zip(self._table_names, self._dynamicemb_options):
            # Compound strategies (e.g. (TIMESTAMP, LFU)) are driven by their
            # eviction element: the score value fed to the table and the eviction
            # strategy follow that element (the timestamp column is maintained
            # automatically by the LruLfu policy). Single strategies map to
            # themselves.
            eviction_strategy = get_eviction_score_strategy(option.score_strategy)
            if eviction_strategy == DynamicEmbScoreStrategy.TIMESTAMP:
                option.evict_strategy = DynamicEmbEvictStrategy.LRU
                self._scores[table_name] = 0
            elif eviction_strategy == DynamicEmbScoreStrategy.STEP:
                option.evict_strategy = DynamicEmbEvictStrategy.CUSTOMIZED
                self._scores[table_name] = 1
            elif eviction_strategy in (
                DynamicEmbScoreStrategy.CUSTOMIZED,
                DynamicEmbScoreStrategy.PRECISE_CUSTOMIZED,
            ):
                option.evict_strategy = DynamicEmbEvictStrategy.CUSTOMIZED
                self._scores[table_name] = 0
            elif eviction_strategy == DynamicEmbScoreStrategy.LFU:
                option.evict_strategy = DynamicEmbEvictStrategy.LFU
                self._scores[table_name] = 1
            elif eviction_strategy == DynamicEmbScoreStrategy.NO_EVICTION:
                option.evict_strategy = DynamicEmbEvictStrategy.CUSTOMIZED
                self._scores[table_name] = 0

    def _update_score(self):
        """Only STEP mode updates score; TIMESTAMP/LFU are not used by the underlying table or are constant."""
        for table_name, option in zip(self._table_names, self._dynamicemb_options):
            if option.score_strategy != DynamicEmbScoreStrategy.STEP:
                continue
            old_score = self._scores[table_name]
            max_uint64 = (2**64) - 1
            new_score = old_score + 1
            if new_score > max_uint64:
                warnings.warn(
                    f"Table '{table_name}' 's score({new_score}) is out of range, reset to 0.",
                    UserWarning,
                )
                self._scores[table_name] = 0
            else:
                self._scores[table_name] = new_score

    def _reduce_table_scores(self, scores: List[int]) -> int:
        if len(scores) == 0:
            return 1
        if len(set(scores)) > 1:
            warnings.warn(
                "Found different table scores in fused mode; using the max score.",
                UserWarning,
            )
        return max(scores)

    def set_shard_pg(self, pg: dist.ProcessGroup) -> None:
        """Name the group of ranks that hold this kernel's tables.

        Collectives over the kernel -- the checkpoint barrier, the incremental
        dump's gather -- run over the shards of a table, not over the world. By
        default that is the world, which is right for row-wise; table-row-wise
        calls this with the intra-node group, because the other node is busy
        with its own tables and may have a different count of them.

        The group must be the one the plan described: ``shard_ranks`` decides
        who owns which key and how the checkpoint is named, and this group
        decides who waits for whom. They are built by different code -- the
        planner and the sharding -- and this is the one place they meet, so the
        sizes are checked against each other here.
        """
        size = dist.get_world_size(group=pg)
        if size != self._shard_world_size:
            raise ValueError(
                f"Shard group of {size} ranks does not match the "
                f"{self._shard_world_size} shards the plan gave tables "
                f"{self._table_names} (shards on ranks {self._shard_ranks})."
            )
        self._shard_pg = pg

    def _shard_barrier(self, pg: Optional[dist.ProcessGroup] = None) -> None:
        """Wait for the ranks that hold this kernel's tables.

        The group the sharding named through ``set_shard_pg`` wins over the
        one the caller offered, because a caller holds a single group for a
        whole model while each kernel's tables may sit on a different node --
        under table-row-wise no one group is right for all of them. ``pg`` is
        what is left to go on when the sharding named nothing: row-wise, where
        a table is on every rank and the caller's group is the right one.
        """
        if not dist.is_initialized():
            return
        dist.barrier(group=self._shard_pg if self._shard_pg is not None else pg)

    def _write_shard_meta(self, meta_file_path: str, table_id: int) -> None:
        with open(meta_file_path) as meta_file:
            meta_data = json.load(meta_file)
        meta_data["sharding_type"] = self._sharding_type
        meta_data["num_shards"] = self._num_shards
        meta_data["shard_ranks"] = self._shard_ranks
        # The bucket layout the keys were partitioned by, from the module's
        # option (a tier's copy may have rescaled it). A loader whose layout
        # matches reads only its own shard file; one that differs reads every
        # file and re-partitions.
        option = self._dynamicemb_options[table_id]
        meta_data["global_capacity"] = option.global_capacity
        meta_data["bucket_capacity"] = option.bucket_capacity
        with open(meta_file_path, "w") as meta_file:
            json.dump(meta_data, meta_file, indent=4)

    def _checkpoint_layout_matches(
        self, meta_json_file: str, table_id: int, table_name: str
    ) -> bool:
        """Whether the checkpoint's keys were partitioned the way this table's are.

        When true and the shard counts agree, every rank's own shard file holds
        exactly its keys. Otherwise every rank must read every file and keep
        what the table's rule gives it -- a lossy step for full buckets, said
        once per table by shard 0.
        """
        if not os.path.exists(meta_json_file):
            return True
        meta = load_from_json(meta_json_file)
        option = self._dynamicemb_options[table_id]
        ckpt_dist_type = meta.get("dist_type", "roundrobin")
        why = None
        if ckpt_dist_type != option.dist_type:
            # A continuous table's keys are shard-local ids: no rule can
            # re-partition them, so that migration is refused outright.
            check_dist_type_migration(ckpt_dist_type, option.dist_type, meta_json_file)
            why = (
                f"checkpoint dist_type {ckpt_dist_type!r} differs from the "
                f"table's {option.dist_type!r}"
            )
        elif option.dist_type == "hash_bucket" and (
            meta.get("global_capacity") != option.global_capacity
            or meta.get("bucket_capacity") != option.bucket_capacity
        ):
            why = (
                "checkpoint global bucket layout (global_capacity="
                f"{meta.get('global_capacity')}, bucket_capacity="
                f"{meta.get('bucket_capacity')}) differs from the table's "
                f"({option.global_capacity}, {option.bucket_capacity})"
            )
        if why is None:
            return True
        if self._shard_index == 0:
            warnings.warn(
                f"{table_name}: {why}. Every rank reads every shard file and "
                "re-partitions the keys by the table's rule; rows may be lost "
                "where a bucket overflows.",
                UserWarning,
            )
        return False

    @maintenance(shard_collective=True)
    def dump(
        self,
        save_dir: str,
        optim: bool = False,
        counter: bool = False,
        table_names: Optional[List[str]] = None,
        pg: Optional[dist.ProcessGroup] = None,
    ) -> None:
        # Model-level dumps vote once for all local shards, including on
        # ranks with no tables. Only standalone dumps vote in the shard group.
        group = None
        if not self._execution.precheck_depth and dist.is_initialized():
            group = self._shard_pg if self._shard_pg is not None else pg
            if group is None:
                group = dist.group.WORLD
        with collective_phase(group, "table dump"):
            self._dump_local(save_dir, optim, counter, table_names)

    def _dump_local(self, save_dir, optim, counter, table_names):
        if table_names is None:
            table_names = self._table_names

        # Files are named by the table's own shard, not by the caller's rank in
        # pg: a table-row-wise table has local_world_size shards on one node.
        rank = self._shard_index
        world_size = self._num_shards

        self.flush()

        counter_table = self._admission_counter
        for table_id, table_name in enumerate(self._table_names):
            if table_name not in set(table_names):
                continue

            meta_file_path = encode_meta_json_file_path(save_dir, table_name)
            # A table named "<scope>/<name>" dumps into a subdirectory of save_dir.
            os.makedirs(os.path.dirname(meta_file_path), exist_ok=True)
            current_score = (
                self._scores.get(table_name, None) if hasattr(self, "_scores") else None
            )

            emb_key_path = encode_checkpoint_file_path(
                save_dir, table_name, rank, world_size, "keys"
            )
            emb_value_path = encode_checkpoint_file_path(
                save_dir, table_name, rank, world_size, "values"
            )
            emb_score_path = encode_checkpoint_file_path(
                save_dir, table_name, rank, world_size, "scores"
            )
            opt_value_path = encode_checkpoint_file_path(
                save_dir, table_name, rank, world_size, "opt_values"
            )

            storage = self._storage
            ts = device_timestamp()
            storage.dump(
                table_id,
                meta_file_path,
                emb_key_path,
                emb_value_path,
                emb_score_path,
                opt_value_path,
                include_optim=optim,
                include_meta=(rank == 0),
                current_score=current_score,
                timestamp=ts,
            )
            if rank == 0:
                self._write_shard_meta(meta_file_path, table_id)

            # No counter means no counter-based admission (e.g. probabilistic
            # admission), so there is nothing to dump.
            if not counter or counter_table is None:
                continue

            counter_key_path = encode_counter_checkpoint_file_path(
                save_dir, table_name, rank, world_size, "keys"
            )
            counter_frequency_path = encode_counter_checkpoint_file_path(
                save_dir, table_name, rank, world_size, "frequencies"
            )
            counter_table.dump(counter_key_path, counter_frequency_path, table_id)

    @maintenance(shard_collective=True)
    def load(
        self,
        save_dir: str,
        optim: bool = False,
        counter: bool = False,
        table_names: Optional[List[str]] = None,
        pg: Optional[dist.ProcessGroup] = None,
    ):
        if table_names is None:
            table_names = self._table_names

        # Files are looked up by the table's own shard, as dump named them:
        # not by the caller's rank in pg, which pg does not decide either way.
        rank = self._shard_index
        world_size = self._num_shards

        storage = self._storage
        cache = self._cache if isinstance(self._cache, DynamicEmbCache) else None
        counter_table = self._admission_counter
        # get_loading_files raises the missing-directory error itself.
        sorted_file_names = (
            list_checkpoint_files(
                save_dir, [name for name in self._table_names if name in table_names]
            )
            if os.path.isdir(save_dir)
            else None
        )
        missing_table_names = []
        for table_id, table_name in enumerate(self._table_names):
            if table_name not in set(table_names):
                continue

            meta_json_file = encode_meta_json_file_path(save_dir, table_name)

            (
                emb_key_files,
                emb_value_files,
                emb_score_files,
                opt_value_files,
                counter_key_files,
                counter_frequency_files,
            ) = get_loading_files(
                save_dir,
                table_name,
                rank=rank,
                world_size=world_size,
                sorted_file_names=sorted_file_names,
                read_all=not self._checkpoint_layout_matches(
                    meta_json_file, table_id, table_name
                ),
            )
            if len(emb_key_files) == 0:
                missing_table_names.append(table_name)
                continue

            num_key_files = len(emb_key_files)
            self._shard_barrier(pg)
            ts = device_timestamp()
            # _checkpoint_layout_matches has already said once, on shard 0, when
            # the layout differs; the storage would otherwise repeat it per file.
            with self._execution.submission(), suppress_layout_warnings():
                load_options = {}
                if (
                    isinstance(storage, DynamicEmbStorage)
                    and cache is not None
                    and self._external_storage is None
                    and cache.key_index_map.size(table_id)
                ):
                    load_options["resident_cache"] = cache
                for i in range(num_key_files):
                    loaded_score = storage.load(
                        table_id,
                        meta_json_file,
                        emb_key_files[i],
                        emb_value_files[i],
                        emb_score_files[i] if len(emb_score_files) > 0 else None,
                        opt_value_files[i] if len(opt_value_files) > 0 else None,
                        include_optim=optim,
                        timestamp=ts,
                        shard_index=rank,
                        num_shards=world_size,
                        **load_options,
                    )
                    if loaded_score is not None and table_name in self._scores:
                        self._scores[table_name] = loaded_score

            if not counter:
                continue
            if counter_table is None:
                # Only worth a warning when the checkpoint has counter state to drop.
                if counter_key_files:
                    warnings.warn(
                        f"Counter table is none and will not load for table: {table_name}"
                    )
                continue
            num_counter_key_files = len(counter_key_files)
            option = self._dynamicemb_options[table_id]
            for i in range(num_counter_key_files):
                counter_table.load(
                    counter_key_files[i],
                    counter_frequency_files[i],
                    table_id,
                    option.dist_type,
                    shard_index=rank,
                    num_shards=world_size,
                    global_capacity=option.global_capacity,
                    bucket_capacity=option.bucket_capacity,
                )

        # A requested table the checkpoint lacks loads nothing, which is easy
        # to miss. Every shard sees the same files, so shard 0 speaks for all.
        if missing_table_names and rank == 0:
            warnings.warn(
                f"No checkpoint files under {save_dir} for tables "
                f"{missing_table_names}; they keep their current contents. Check "
                "that their names match the dumped tables."
            )

    @maintenance
    def export_keys_values(
        self, table_name: str, device: torch.device, batch_size: int = 65536
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return this rank's (keys, embeddings) for one table.

        Embeddings come back at the table's own precision, the same as they are
        checkpointed and the same as ``incremental_dump`` reports them.
        """
        self.flush()

        table_id = self._table_names.index(table_name)
        keys_list = []
        values_list = []

        for keys, embeddings, _, _ in self._storage.export_keys_values(
            device, batch_size, table_id
        ):
            keys_list.append(keys)
            values_list.append(embeddings)

        if len(keys_list) == 0:
            return torch.empty(0, dtype=torch.int64, device=device), torch.empty(
                0,
                0,
                dtype=checkpoint_dtype(self._storage.embedding_dtype()),
                device=device,
            )
        return torch.cat(keys_list), torch.cat(values_list, dim=0)

    def pop_evicted_keys(
        self, table_names: Optional[List[str]] = None
    ) -> Dict[str, Tensor]:
        """Return + clear this rank's retained evicted keys, per table.

        Only tables configured with ``evicted_item_mode=RETAIN_KEY`` are
        included; others are omitted. Returns
        ``{table_name: 1-D unique keys}`` on host. The keys are this rank's local
        shard only (row-wise sharded, so disjoint across ranks); cross-rank
        aggregation is the model-level ``pop_evicted_keys``'s job via ``pg``.
        Clearing affects only this rank.

        Keys removed by an explicit erase are **not** here -- see
        :meth:`pop_erased_keys`.
        """
        return self._pop_retained(
            "pop_evicted_keys",
            lambda mode: EvictedItemMode.RETAIN_KEY in mode,
            table_names,
        )

    def pop_erased_keys(
        self, table_names: Optional[List[str]] = None
    ) -> Dict[str, Tensor]:
        """Return + clear the keys an explicit erase removed, per table.

        The counterpart of :meth:`pop_evicted_keys`, kept apart from it because
        the two mean different things to a consumer: an eviction is reproduced by
        whoever takes over the slot, while an erase leaves the slot to nobody and
        has to be replayed as a removal.

        Every table is included, unlike :meth:`pop_evicted_keys`: whether an
        erase was recorded is that ``erase`` call's decision, not the table's, so
        there is no configuration to filter on -- a table nobody asked to record
        simply returns an empty tensor.
        """
        return self._pop_retained("pop_erased_keys", lambda mode: True, table_names)

    def _pop_retained(
        self,
        method: str,
        wanted: Callable[[EvictedItemMode], bool],
        table_names: Optional[List[str]],
    ) -> Dict[str, Tensor]:
        """Drain one of the storage's retained-key buffers, per table."""
        self._execution.check()
        with self._execution.gate():
            return self._pop_under_gate(method, wanted, table_names)

    def _pop_under_gate(self, method, wanted, table_names):
        storage = self._storage
        if not hasattr(storage, method):
            return {}
        pop = getattr(storage, method)
        result: Dict[str, Tensor] = {}
        for i, name in enumerate(self._table_names):
            if not wanted(self._dynamicemb_options[i].evicted_item_mode):
                continue
            if table_names is not None and name not in table_names:
                continue
            result[name] = pop(i).cpu()  # host tensor
        return result

    @maintenance
    def incremental_dump(
        self,
        named_thresholds: Dict[str, int],
        pg: Optional[dist.ProcessGroup] = None,
    ) -> "DeltaDumpResult":
        """Dump keys/values (+ evicted keys + meta) whose score crosses the threshold.

        Returns a :class:`DeltaDumpResult` for this module (column-aligned lists by
        table). ``values[i]`` is embeddings only, with the rest of each stored
        row in ``optimizer_states[i]`` and every score word in ``scores[i]``;
        ``meta[i]`` carries current_score / slot_index / current_capacity /
        row_capacity / num_rows / bucket_capacity / num_scores / world_size /
        table_options; ``evicted_keys[i]`` is the keys this table
        retained since the last dump -- evictions and explicit erases under
        ``RETAIN_KEY`` -- and ``erased_keys[i]`` the keys an explicit erase
        asked to have recorded. Both are drained here.

        The meaning of the threshold depends on the table's score strategy:

        - Strategies that carry a device-timestamp column (single ``TIMESTAMP``, or a
          compound strategy that includes ``TIMESTAMP`` such as ``(TIMESTAMP, LFU)``)
          produce a *time-based* incremental dump: only items whose last-access
          timestamp crosses the threshold (i.e. touched/changed since the reference
          time) are dumped. Use the value returned by :meth:`get_score` as the
          reference threshold.
        - Strategies without a timestamp column (e.g. ``STEP``, single ``LFU``)
          instead threshold on the absolute score value: items whose
          score is not less than the threshold are dumped. This is not a time-based
          increment.
        - Tables whose strategy contains ``NO_EVICTION`` are skipped with a
          ``UserWarning``: they have no timestamp to take a delta by, and their
          erased keys are the user's to manage. They are absent from the result.
        """
        from dynamicemb.incremental_dump import (  # lazy: avoid import cycle
            DeltaDumpResult,
            _all_gather_by_rank,
        )

        # A table-row-wise kernel exists only on its shard group's ranks, so a
        # gather over a wider group would wait on ranks that never call it.
        if pg is not None and self._shard_pg is not None:
            pg = self._shard_pg

        storage = self._storage
        if not isinstance(storage, (DynamicEmbStorage, HybridStorage)):
            raise TypeError(
                f"incremental_dump requires DynamicEmbStorage or HybridStorage, "
                f"got {type(storage).__name__}"
            )
        if self._cache is not None and isinstance(storage, DynamicEmbStorage):
            self.flush()
        res = DeltaDumpResult()
        # One reference timestamp for the whole call: the age baseline for the
        # dumped timestamp score columns, and the returned current_score.
        # Sampled BEFORE the dump so a key touched *during* the dump falls into
        # the next window (at-least-once) instead of being missed.
        ts = device_timestamp()
        for table_name, threshold in named_thresholds.items():
            if table_name not in self._table_names:
                warnings.warn(
                    f"incremental_dump: table_name '{table_name}' is not in this "
                    f"module (available: {self._table_names}); skipping.",
                    UserWarning,
                    stacklevel=2,
                )
                continue
            table_id = self._table_names.index(table_name)
            option = self._dynamicemb_options[table_id]
            if has_no_eviction(option.score_strategy):
                # Nothing is dumped, so nothing is drained either: the retained
                # key buffers of the tables that are dumped are untouched by it.
                warnings.warn(
                    f"incremental_dump: table '{table_name}' is skipped. Its "
                    f"score_strategy {option.score_strategy} never evicts, and "
                    "incremental dump does not cover such tables.",
                    UserWarning,
                    stacklevel=2,
                )
                continue
            (
                keys_cat,
                values_cat,
                slot_index,
                opt_states,
                scores,
            ) = storage.incremental_dump(table_id, threshold, pg, timestamp=ts)
            if score_strategy_has_timestamp_column(option.score_strategy):
                current_score = ts
            else:
                current_score = self._scores[table_name]
            # Drain both retained-key buffers, each gated by what its table
            # actually retains, and aggregate within the SAME pg as keys/values.
            ev = self._drain_retained(
                storage,
                "pop_evicted_keys",
                EvictedItemMode.RETAIN_KEY in option.evicted_item_mode,
                table_id,
                pg,
            )
            # Always drained: recording an erase is the erase call's decision,
            # so there is no table setting to gate on here.
            er = self._drain_retained(storage, "pop_erased_keys", True, table_id, pg)
            # What a rank hands out and erases belongs to its own table, while the
            # per-key columns are gathered across ranks and handed to every
            # receiver. So these go out by source rank, and a receiver picks its
            # own entry (see ``_for_this_rank``).
            local_num_rows = self._num_rows_of(storage, table_id)
            num_rows = None
            if local_num_rows is not None:
                num_rows = [
                    int(t.item())
                    for t in _all_gather_by_rank(
                        torch.tensor([local_num_rows], dtype=torch.int64), pg
                    )
                ]
            erased_slot_index = None
            erase_untracked = False
            if isinstance(storage, DynamicEmbStorage):
                erased_slot_index = _all_gather_by_rank(
                    storage.pop_erased_slot_index(table_id), pg
                )
                # One rank's untracked erase spoils the delta for every receiver,
                # whichever rank's copy of it gets shipped: the flag is the group's,
                # not this rank's.
                erase_untracked = any(
                    bool(t.item())
                    for t in _all_gather_by_rank(
                        torch.tensor(
                            [storage.erase_untracked(table_id)],
                            dtype=torch.int64,
                        ),
                        pg,
                    )
                )
            res.table_names.append(table_name)
            res.keys.append(keys_cat)
            res.values.append(values_cat)
            res.optimizer_states.append(opt_states)
            res.scores.append(scores)
            res.evicted_keys.append(ev)
            res.erased_keys.append(er)
            res.meta.append(
                {
                    "current_score": current_score,
                    "slot_index": slot_index,
                    "current_capacity": self._capacity_of(storage, table_id),
                    "row_capacity": self._row_capacity_of(storage, table_id),
                    "num_rows": num_rows,
                    "erased_slot_index": erased_slot_index,
                    "erase_untracked": erase_untracked,
                    "bucket_capacity": self._bucket_capacity_of(storage),
                    "num_scores": self._num_scores_of(storage),
                    "world_size": self._shard_world_size,
                    "shard_index": self._shard_index,
                    "shard_ranks": list(self._shard_ranks),
                    "table_options": option,
                }
            )
        return res

    def _replay_compatibility(
        self, table_id: int, meta: Dict[str, Any]
    ) -> Optional[str]:
        """Why this table cannot take a slot-for-slot replay, or ``None``.

        A key is only ever probed inside its own home bucket, and that bucket is
        ``hash(key) % table_capacity / bucket_capacity`` -- so a source slot is
        only meaningful when the target's capacity and bucket layout match the
        source's. Everything compared here comes from the delta's ``meta``.

        ``score_strategy`` is compared **as configured**, tuple order included.
        A compound strategy's physical layout is fixed -- ``(TIMESTAMP, LFU)``
        and ``(LFU, TIMESTAMP)`` both store the timestamp at word 0 -- so the two
        agree on where a slot write lands. They do not agree on the delta: the
        configured order is the column order of the score block a dump emits,
        and replay reads that block with the *target's* order, deciding which
        columns are ages to rebase (:func:`_timestamp_score_columns`) and how to
        permute them (:func:`score_load_permutation`) by logical position. Two
        tables matching physically and differing logically would rebase the
        frequency as though it were a timestamp and write each word into the
        other's slot, with nothing to signal it. Requiring the configured order
        to match is what keeps that from being expressible.
        """
        storage = self._storage
        option = self._dynamicemb_options[table_id]
        src_options = meta.get("table_options")
        if src_options is None:
            return "delta carries no 'table_options' (dumped by an older version)"
        # The global bucket layout decides a key's home bucket as much as the
        # capacity does; a delta from an older version carries none, which
        # matches a target without one.
        src_global_capacity = getattr(src_options, "global_capacity", None)
        if src_global_capacity != option.global_capacity:
            return (
                f"global_capacity mismatch (source {src_global_capacity} vs "
                f"target {option.global_capacity})"
            )

        checks = [
            (
                "capacity",
                meta.get("current_capacity"),
                self._capacity_of(storage, table_id),
            ),
            (
                "row_capacity",
                meta.get("row_capacity"),
                self._row_capacity_of(storage, table_id),
            ),
            (
                "bucket_capacity",
                meta.get("bucket_capacity"),
                self._bucket_capacity_of(storage),
            ),
            ("num_scores", meta.get("num_scores"), self._num_scores_of(storage)),
            # Whether a key's row is stored apart from its slot decides how a
            # ``slot_index`` is ``[n, 2]`` for such a table, so the two sides must
            # agree on it.
            (
                "stores_rows",
                meta.get("num_rows") is not None,
                self._num_rows_of(storage, table_id) is not None,
            ),
            ("world_size", meta.get("world_size"), self._shard_world_size),
            # Configured order, not physical layout -- see the note above.
            (
                "score_strategy",
                src_options.score_strategy,
                option.score_strategy,
            ),
            ("dim", src_options.dim, option.dim),
            ("dist_type", src_options.dist_type, option.dist_type),
        ]
        for name, src, dst in checks:
            if src is None:
                return f"delta carries no '{name}' (dumped by an older version)"
            if src != dst:
                return f"{name} mismatch (source {src} vs target {dst})"
        return None

    @maintenance
    def replay_increment(
        self,
        delta: "DeltaDumpResult",
        content: ReplayContent = ReplayContent.ALL,
    ) -> Dict[str, ReplayStats]:
        """Write an ``incremental_dump`` delta back into this module's tables.

        Replay is exact in *layout*: every key is written at the slot and value
        row it held in the source table, so the target ends up layout-identical
        to it. Only a table that matches the delta's metadata is replayed; one
        that does not is rejected with a ``ValueError`` rather than written some
        other way -- see :meth:`_replay_compatibility`. Capacity is part of that
        match and a target's never changes by itself, so once the source expands
        (rehash) its deltas are rejected until the target is rebuilt from a full
        checkpoint.

        The key and its embedding always travel; *content* selects what comes
        along, and defaults to both, i.e. the replica ends up holding what the
        source held. Dropping ``SCORE`` leaves restored keys scored as if freshly
        inserted here, so the replica orders its own future evictions by when it
        received each key rather than by how the source ranked it; dropping
        ``OPTIMIZER_STATE`` keeps the state of a key already on its target row
        and initialises any other. See :class:`ReplayContent`.

        ``delta.erased_keys`` is applied whenever it holds anything: those keys
        were explicitly removed at the source and nothing else will remove them
        here. ``delta.evicted_keys`` is never applied -- writing the delta's
        slots already reproduces an eviction, because the key that took the
        evicted one's slot is in the delta. A table retaining evictions for some
        other consumer therefore costs a replay nothing.

        The target must be sharded across the same number of ranks as the
        source; a differing ``world_size`` is rejected, because a slot names a
        position inside one rank's table and two source ranks folded onto one
        target rank would collide on it. Within that fixed world, only the keys
        this rank owns are replayed, with ownership recomputed from the key. A
        delta gathered over a process group therefore fans out correctly when
        handed to every rank; a per-rank delta (``incremental_dump`` with
        ``pg=None``) should be replayed on the rank that produced it, or the
        filter drops all of it -- visible as ``ReplayStats.skipped``.

        Args:
            delta: one collection's :class:`DeltaDumpResult`. Tables not present
                in this module are skipped with a warning.

        Returns:
            ``{table_name: ReplayStats}`` -- keys written / removed / skipped
            per table.

        Raises:
            ValueError: a table's metadata does not match the source's, or the
                delta is missing the per-key data replay needs. Raised before
                this module writes anything.
            TypeError: this module's storage is neither ``DynamicEmbStorage`` nor
                ``HybridStorage``.
            NotImplementedError: a table is sharded with
                ``dist_type="continuous"`` across more than one rank.
            RuntimeError: a key could not be written at its source slot even
                though the metadata matched. Unlike the checks above this fires
                mid-write, so the table may hold a partial replay.
        """
        storage = self._storage
        if not isinstance(storage, (DynamicEmbStorage, HybridStorage)):
            raise TypeError(
                f"replay_increment requires DynamicEmbStorage or HybridStorage, "
                f"got {type(storage).__name__}"
            )
        # Two passes on purpose. A delta usually spans a whole collection, so
        # anything checked only when its table's turn came would raise after the
        # earlier tables had been erased from and written to -- a partly applied
        # delta, worse to recover from than a rejected one, and not what this
        # promises. Planning touches nothing; applying validates nothing.
        plan = self._plan_replay(delta, content, storage)

        if self._cache is not None and isinstance(storage, DynamicEmbStorage):
            # After planning, so a rejected delta leaves the model exactly as it
            # was. Pushing dirty cache entries down first makes the storage copy
            # this replay is about to overwrite the authoritative one.
            self.flush()
            # Flushing writes values only, but revalidate the source slots anyway
            # before any replay writes use the original plan.
            plan = self._plan_replay(delta, content, storage)

        ts = device_timestamp()
        with self._execution.submission():
            return {job.name: self._apply_replay(job, content, storage, ts) for job in plan}

    @staticmethod
    def _refuse_no_eviction(
        option: DynamicEmbTableOptions, table_name: str, what: str
    ) -> None:
        """Replay is not offered for a table that never evicts (incremental dump
        skips it). Alone it has no timestamp column to take increments by, and
        such a table is small; with CUSTOMIZED its score is the user's, who
        erases keys by it on their own, so there is nothing for a delta to
        follow."""
        if has_no_eviction(option.score_strategy):
            raise NotImplementedError(
                f"{what} is not supported for table '{table_name}': its "
                f"score_strategy {option.score_strategy} never evicts, and "
                "incremental dump and replay do not cover such tables."
            )

    def _for_this_rank(self, entries: Optional[List], table_name: str):
        """This rank's entry of a field a delta carries by source rank.

        The dump gathers the per-key columns across the group, so every receiver
        holds all of them, while a field such as the row counter belongs to one
        source rank's table. A gathered delta has one entry per rank, and this
        rank takes its own, the one that dumped the keys it owns; one that was
        not gathered has a single entry, this rank's.
        """
        if entries is None:
            return None
        if len(entries) == self._shard_world_size:
            return entries[self._shard_index]
        if len(entries) == 1:
            return entries[0]
        raise ValueError(
            f"replay_increment: delta for table '{table_name}' carries "
            f"{len(entries)} per-rank entries, but this module has "
            f"{self._shard_world_size} ranks."
        )

    def _plan_replay(
        self,
        delta: "DeltaDumpResult",
        content: ReplayContent,
        storage: Union[DynamicEmbStorage, HybridStorage],
    ) -> List["_ReplayJob"]:
        """Resolve and check every table in *delta*, writing nothing.

        Raises on the first table that cannot be replayed, so a caller that sees
        an exception knows *this module* is untouched. Not the collection: a
        collection whose tables do not all group together is several modules, and
        ``dynamicemb.replay_increment`` applies them one at a time.
        """
        plan: List[_ReplayJob] = []
        for i, table_name in enumerate(delta.table_names):
            if table_name not in self._table_names:
                warnings.warn(
                    f"replay_increment: table_name '{table_name}' is not in this "
                    f"module (available: {self._table_names}); skipping.",
                    UserWarning,
                    stacklevel=3,
                )
                continue
            table_id = self._table_names.index(table_name)
            self._refuse_no_eviction(
                self._dynamicemb_options[table_id], table_name, "replay_increment"
            )
            meta = delta.meta[i]

            if meta.get("erase_untracked"):
                raise ValueError(
                    f"replay_increment: the source of table '{table_name}' erased "
                    "keys without retaining them (erase_keys without "
                    "EvictedItemMode.RETAIN_KEY, or erase_by_score_async, which "
                    "retains nothing). This delta cannot reproduce the source's "
                    "reclaimed slots. Retain the erases from "
                    "the start and rebuild the replica from deltas."
                )

            slot_index = meta.get("slot_index")
            if slot_index is None:
                raise ValueError(
                    f"replay_increment: delta for table '{table_name}' carries no "
                    "slot_index; it was produced by an incompatible version of "
                    "incremental_dump."
                )
            job = _ReplayJob(
                table_id=table_id,
                name=table_name,
                keys=delta.keys[i],
                values=delta.values[i],
                optimizer_states=(
                    delta.optimizer_states[i]
                    if ReplayContent.OPTIMIZER_STATE in content
                    else None
                ),
                scores=delta.scores[i] if ReplayContent.SCORE in content else None,
                slot_index=slot_index,
                erased_keys=delta.erased_keys[i],
                evicted_keys=delta.evicted_keys[i],
                current_score=meta.get("current_score"),
                num_rows=self._for_this_rank(meta.get("num_rows"), table_name),
                erased_slot_index=self._for_this_rank(
                    meta.get("erased_slot_index"), table_name
                ),
            )
            self._check_delta_shapes(job, content, storage)

            mismatch = self._replay_compatibility(table_id, meta)
            if mismatch is not None:
                raise ValueError(
                    f"replay_increment: cannot replay table '{table_name}' -- "
                    f"{mismatch}. Replay writes every key back at the slot it "
                    "held in the source table, which is only meaningful when the "
                    "two tables share a layout; configure the target to match the "
                    "source, or rebuild it from a full checkpoint instead."
                )
            plan.append(job)
        return plan

    def _check_delta_shapes(
        self,
        job: "_ReplayJob",
        content: ReplayContent,
        storage: Union[DynamicEmbStorage, HybridStorage],
    ) -> None:
        """Every shape the write path depends on, checked before it runs.

        The storage layer checks the widths again -- it is callable on its own,
        without this module's planning pass -- but by then a table's predecessors
        have been written, so a malformed column on the last table of a
        collection would leave the rest of it advanced.
        """
        option = self._dynamicemb_options[job.table_id]
        n = job.keys.numel()

        # Validate the source encoding before applying deletions or slot writes.
        slot_tail = (2,) if job.num_rows is not None else ()
        for name, indices in (
            ("slot_index", job.slot_index),
            ("erased_slot_index", job.erased_slot_index),
        ):
            if indices is not None and (
                indices.ndim == 0 or tuple(indices.shape[1:]) != slot_tail
            ):
                raise ValueError(
                    f"replay_increment: invalid {name} shape {tuple(indices.shape)} "
                    f"for the source row layout of table '{job.name}'"
                )

        rows = {"values": job.values.size(0), "slot_index": job.slot_index.size(0)}
        if job.optimizer_states is not None:
            rows["optimizer_states"] = job.optimizer_states.size(0)
        if job.scores is not None:
            rows["scores"] = job.scores.size(0)
        if any(r != n for r in rows.values()):
            raise ValueError(
                f"replay_increment: delta columns for table '{job.name}' are not "
                f"row-aligned (keys={n}, "
                + ", ".join(f"{k}={v}" for k, v in rows.items())
                + ")."
            )

        if job.values.dim() != 2 or job.values.size(1) != option.dim:
            raise ValueError(
                f"replay_increment: table '{job.name}' has dim {option.dim}, but "
                f"the delta's embeddings have shape {tuple(job.values.shape)}."
            )

        if job.scores is not None:
            num_scores = self._num_scores_of(storage)
            # A single-word block may arrive 1-D; the storage layer reshapes it,
            # so accept the same two spellings here.
            width = job.scores.size(1) if job.scores.dim() == 2 else 1
            if job.scores.dim() > 2 or width != num_scores:
                raise ValueError(
                    f"replay_increment: table '{job.name}' has {num_scores} score "
                    f"word(s) per key, but the delta carries a score block of "
                    f"shape {tuple(job.scores.shape)}."
                )

        if ReplayContent.OPTIMIZER_STATE in content:
            optimizer = storage.tables[0].optimizer
            # Only meaningful where the table keeps per-row state at all; one
            # without it ignores the column rather than rejecting it.
            if optimizer.get_state_dim(option.dim) > 0:
                ckpt_dim = optimizer.get_ckpt_state_dim(option.dim)
                if job.optimizer_states is None:
                    # A delta dumped from a table whose optimizer keeps no state
                    # -- SGD into rowwise Adagrad, say. Nothing in the layout
                    # check catches it, and the write path raises, so without
                    # this the collection's earlier tables would already be in.
                    raise ValueError(
                        f"replay_increment: table '{job.name}' keeps optimizer "
                        "state per row, but the delta carries none. Drop "
                        "ReplayContent.OPTIMIZER_STATE, or replay a delta "
                        "dumped from a table with the same optimizer."
                    )
                if (
                    job.optimizer_states.dim() != 2
                    or job.optimizer_states.size(1) != ckpt_dim
                ):
                    raise ValueError(
                        f"replay_increment: table '{job.name}' dumps {ckpt_dim} "
                        f"optimizer-state column(s) per row, but the delta "
                        f"carries a block of shape "
                        f"{tuple(job.optimizer_states.shape)}."
                    )

    def _apply_replay(
        self,
        job: "_ReplayJob",
        content: ReplayContent,
        storage: Union[DynamicEmbStorage, HybridStorage],
        ts: int,
    ) -> ReplayStats:
        """Write one planned table. Everything here has already been checked."""
        option = self._dynamicemb_options[job.table_id]
        stats = ReplayStats()
        keys, values = job.keys, job.values
        opt_states, scores, slot_index = (
            job.optimizer_states,
            job.scores,
            job.slot_index,
        )

        # An empty or absent list is normal -- nothing was erased, or rank
        # filtering left this rank none of them.
        erased, evicted = job.erased_keys, job.evicted_keys

        # Ownership follows how the table was sharded: this rank's index inside
        # the table's shard group, modulo the group's size -- the whole world
        # for row-wise, one node for table-row-wise. ``meta["world_size"]`` is
        # checked against that size. There is deliberately no process-group
        # argument: replay is local (filter by ownership, then write), so a
        # group could only narrow the modulus and mis-route every key, leaving
        # each claimed by several ranks and the one that owns it claiming nothing.
        rank = self._shard_index
        rule = OwnershipRule.of(option, self._shard_world_size)
        mask = rule.mask(keys, rank)
        if mask is not None:
            stats.skipped = int(keys.numel() - mask.sum().item())
            keys, values = keys[mask], values[mask]
            if opt_states is not None:
                opt_states = opt_states[mask]
            if scores is not None:
                scores = scores[mask]
            slot_index = slot_index[mask]
            erased = rule.keep(erased, rank)
            evicted = rule.keep(evicted, rank)

        # Erase first: a key erased and then re-inserted inside the same window
        # appears in BOTH lists, and must survive the replay.
        if erased is not None and erased.numel() > 0:
            # Not recorded into this model's own erased buffer: these removals
            # came from upstream, and re-reporting them would make a chained
            # replica replay what it already received. A model that is itself a
            # dump source for someone further down would want the opposite --
            # say so when that case turns up.
            stats.erased = storage.erase_keys(job.table_id, erased, from_replay=True)

        # After the removals and before the upserts. A slot an erased key left
        # and a later key took (add A, erase A, add B) is overwritten by B's
        # upsert below; one nobody took stays reclaimed with its row, which is
        # what keeps this replica's rows the same as the source's.
        if job.erased_slot_index is not None and job.erased_slot_index.numel() > 0:
            storage.restore_reclaimed_slots(job.table_id, job.erased_slot_index)

        # Before writing, so a restored key lands on the same scale the replica
        # will later threshold its own incremental_dump against. Timestamp-based
        # tables read their score off the device clock, so there is nothing to
        # carry -- their restored keys are stamped with ``ts``.
        if (
            job.current_score is not None
            and not score_strategy_has_timestamp_column(option.score_strategy)
            and job.name in self._scores
        ):
            self._scores[job.name] = job.current_score

        stats.merge(
            storage.replay_increment(
                job.table_id,
                keys,
                values,
                opt_states,
                scores,
                slot_index,
                self._scores.get(job.name, 0),
                content=content,
                timestamp=ts,
            )
        )
        if job.num_rows is not None:
            # Rows are restored verbatim, so the counter has to cover every row
            # the source had handed out, not just the ones this delta names.
            storage.key_index_map.reserve_rows(job.table_id, job.num_rows)
        self._invalidate_cache(job.table_id, keys, erased, evicted)
        return stats

    def _invalidate_cache(
        self,
        table_id: int,
        keys: Tensor,
        erased: Optional[Tensor],
        evicted: Optional[Tensor],
    ) -> None:
        """Drop from the cache everything the storage just stopped holding.

        The cache is a second index that writing a slot does not reach, so three
        groups have to go explicitly:

        - upserted keys, so the next lookup sees the value just written into the
          storage rather than the cached one;
        - erased keys, whose cached copy would resurrect them;
        - evicted keys, which lost their slot to a delta key. Replay ignores
          those as removals precisely because the write reproduces the eviction
          *in the storage* -- but a cached copy survives that, and
          ``flush_cache`` would write it back down on the next dump, undoing the
          eviction.

        A source table that does not retain evictions (``DISCARD``) cannot report
        that last group, so a caching replica that has to converge exactly wants
        ``evicted_item_mode=RETAIN_KEY``.
        """
        if self._cache is None:
            return
        parts = [keys]
        for extra in (erased, evicted):
            if extra is not None and extra.numel() > 0:
                parts.append(extra.to(keys.dtype))
        stale = torch.cat(parts) if len(parts) > 1 else keys
        if stale.numel() == 0:
            return
        device = torch.device(f"cuda:{torch.cuda.current_device()}")
        self._cache.key_index_map.erase(
            stale.to(device=device),
            torch.full((stale.numel(),), table_id, dtype=torch.int64, device=device),
        )

    @staticmethod
    def _drain_retained(
        storage: Union[DynamicEmbStorage, HybridStorage],
        method: str,
        wanted: bool,
        table_id: int,
        pg: Optional[dist.ProcessGroup],
    ) -> Optional[Tensor]:
        """Drain one retained-key buffer for one table, gathered and on host.

        ``None`` -- rather than an empty tensor -- when the table does not retain
        this kind of key at all, so a consumer can tell "nothing was removed"
        from "this table does not record removals".
        """
        from dynamicemb.incremental_dump import (  # lazy: avoid import cycle
            _all_gather_evicted_keys,
        )

        if not wanted or not hasattr(storage, method):
            return None
        out = getattr(storage, method)(table_id)
        if pg is not None:
            out = _all_gather_evicted_keys(out, pg)
        return out.cpu()

    @staticmethod
    def _num_rows_of(
        storage: Union[DynamicEmbStorage, HybridStorage], table_id: int
    ) -> Optional[int]:
        """Rows handed out so far for one logical table, for a storage that
        stores a row per key; ``None`` where the row is the hash slot.

        Replay needs it as metadata: the delta only carries the keys that
        changed, so the rows it names say nothing about how many rows the source
        had allocated, and a replica whose counter fell short would hand a later
        insert a row that is already in use.
        """
        if isinstance(storage, DynamicEmbStorage) and storage.key_index_map.use_rows_:
            return storage.key_index_map.num_rows(table_id)
        return None

    @staticmethod
    def _row_capacity_of(
        storage: Union[DynamicEmbStorage, HybridStorage], table_id: int
    ) -> Tuple[int, ...]:
        """Value-buffer rows per tier for one logical table.

        A second bound, distinct from :meth:`_capacity_of`. That one is the key
        map's capacity, which is the modulus for choosing a home bucket and so
        decides whether a *slot* means the same thing in two tables. This one is
        how many rows the value buffer actually has, which is what a *row* write
        is bounded by.

        The two coincide everywhere except NO_EVICTION, where the key map is
        deliberately twice the value buffer: the buffer is exactly half the
        bucket-rounded map. Still a different number from the map's capacity,
        and the one a row write is bounded by. Per tier rather
        than summed, since ``slot_index`` routes each key to one tier and a
        matching total would say nothing about either.

        Note the two meanings of ``tables`` in play: a storage's tiers, each of
        which has its own ``tables`` of value buffers indexed by logical table.
        """
        return tuple(s.buffers.num_rows(table_id) for s in storage.tables)

    @staticmethod
    def _capacity_of(
        storage: Union[DynamicEmbStorage, HybridStorage], table_id: int
    ) -> int:
        """Slots one logical table has across the whole storage.

        Summed over the tiers, because capacity is the one property here that a
        second tier adds to rather than duplicates -- the others below read a
        single tier.
        """
        return sum(s.key_index_map.capacity(table_id) for s in storage.tables)

    @staticmethod
    def _bucket_capacity_of(storage: Union[DynamicEmbStorage, HybridStorage]) -> int:
        """The storage's hash-bucket capacity (HBM tier for a hybrid storage)."""
        return storage.tables[0].key_index_map.bucket_capacity_

    @staticmethod
    def _num_scores_of(storage: Union[DynamicEmbStorage, HybridStorage]) -> int:
        """Score words per key (HBM tier for a hybrid storage)."""
        return storage.tables[0].key_index_map.num_scores_
