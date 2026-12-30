# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0

"""Prepare admission decisions and frequency inputs for storage placement."""

from dataclasses import dataclass
from typing import Optional

import torch
from dynamicemb.embedding_admission import (
    FrequencyAdmission,
    MultiTableFrequencyAdmitter,
    MultiTableProbabilisticAdmitter,
)
from dynamicemb.lookup.embedding_batch import EmbeddingBatch
from dynamicemb.state.key_index_ops import _find_keys
from dynamicemb.state.table_state import DynamicEmbTableState
from dynamicemb.types import MultiTableAdmitter
from dynamicemb_extensions import EvictStrategy, flagged_compact


@dataclass(frozen=True)
class AdmissionPlan:
    """Use either a fused counter or a precomputed mask. With neither, admit all.

    Effective frequencies are batch increments except where a custom counter
    has already computed the initial LFU score for a storage miss.
    """

    frequency_admission: Optional[FrequencyAdmission] = None
    mask: Optional[torch.Tensor] = None
    effective_frequencies: Optional[torch.Tensor] = None


def prepare_admission(
    storage: DynamicEmbTableState,
    unique_batch: EmbeddingBatch,
    admitter: Optional[MultiTableAdmitter],
) -> AdmissionPlan:
    """Preserve custom admit() and counter hooks on subclasses of built-in strategies."""
    frequencies = unique_batch.frequencies
    if admitter is None:
        return AdmissionPlan(effective_frequencies=frequencies)
    if type(admitter) is MultiTableFrequencyAdmitter:
        frequency_admission = admitter.placement_counter()
        if frequency_admission is not None:
            return AdmissionPlan(
                frequency_admission=frequency_admission, effective_frequencies=frequencies
            )
    if type(admitter) is MultiTableProbabilisticAdmitter:
        mask = admitter.admit(unique_batch.keys, unique_batch.tids, frequencies)
        return AdmissionPlan(mask=mask, effective_frequencies=frequencies)

    return _custom_admission(storage, unique_batch, admitter)


def _custom_admission(
    storage: DynamicEmbTableState,
    unique_batch: EmbeddingBatch,
    admitter: MultiTableAdmitter,
) -> AdmissionPlan:
    """Run the public admitter once on exactly the storage misses, including cache hits."""
    frequencies = unique_batch.frequencies
    # Only placement updates hit scores. The same gate covers both probes.
    storage_hits = _find_keys(
        storage,
        unique_batch.keys,
        unique_batch.tids,
        update_scores=False,
        compact_missing=False,
    )[5]
    uses_lfu = storage.evict_strategy == EvictStrategy.KLfu
    if uses_lfu and frequencies is None:
        frequencies = torch.ones_like(unique_batch.tids)
    # A const lookup has no score input to compact. Collect the batch counts
    # alongside the missing keys so the admitter can overwrite its private copy.
    (
        num_misses,
        miss_positions,
        (miss_keys, miss_tids, miss_frequencies),
    ) = flagged_compact(
        ~storage_hits, [unique_batch.keys, unique_batch.tids, frequencies]
    )
    if not num_misses:
        return AdmissionPlan(effective_frequencies=frequencies)

    miss_decisions = admitter.admit(miss_keys, miss_tids, miss_frequencies)
    if num_misses == unique_batch.keys.numel():
        # Stable compaction kept the original order.
        return AdmissionPlan(
            mask=miss_decisions.contiguous(),
            effective_frequencies=miss_frequencies if uses_lfu else frequencies,
        )
    # Reuse the hit mask. Hits bypass admission and keep their true bits.
    admission_mask = storage_hits
    admission_mask[miss_positions] = miss_decisions
    if uses_lfu:
        assert frequencies is not None
        frequencies = frequencies.index_copy(0, miss_positions, miss_frequencies)
    return AdmissionPlan(mask=admission_mask, effective_frequencies=frequencies)
