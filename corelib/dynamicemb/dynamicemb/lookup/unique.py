# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0
"""Per-table deduplication and score reduction shared by training, eval and sharding."""

from typing import Optional, Tuple

import torch
from dynamicemb.lookup.batch import EmbeddingBatch
from dynamicemb_extensions import (
    EvictStrategy,
    expand_table_ids_cuda,
    segmented_unique_cuda,
)


def _copy_cuda_tensor_to_pinned_cpu(tensor: torch.Tensor) -> torch.Tensor:
    if not tensor.is_cuda:
        return tensor.detach().cpu()
    cpu = torch.empty(
        tuple(tensor.shape),
        dtype=tensor.dtype,
        device=torch.device("cpu"),
        pin_memory=True,
    )
    cpu.copy_(tensor.detach(), non_blocking=True)
    torch.cuda.current_stream(tensor.device).synchronize()
    return cpu


def _scalar_item(tensor: torch.Tensor):
    if not isinstance(tensor, torch.Tensor):
        return tensor
    if tensor.numel() != 1:
        raise ValueError(f"expected scalar tensor, got shape {tuple(tensor.shape)}")
    return _copy_cuda_tensor_to_pinned_cpu(tensor.reshape(1))[0].item()


def _bool_item(tensor: torch.Tensor) -> bool:
    return bool(_scalar_item(tensor))


def segmented_unique(
    keys: torch.Tensor,
    segment_range: torch.Tensor,
    evict_strategy: Optional[EvictStrategy] = None,
    frequency_counts: Optional[torch.Tensor] = None,
    *,
    keep_num_valid: bool = False,
) -> Tuple[
    torch.Tensor, torch.Tensor, torch.Tensor, Optional[torch.Tensor], torch.Tensor
]:
    """
    Perform segmented unique operation on keys with segment_range.

    This function deduplicates keys within each table segment, using the
    GPU-accelerated segmented_unique_cuda kernel. When DEMB_DETERMINISM_MODE
    is set, unique keys follow first occurrence within each table.

    Args:
        keys: Input key tensor (int64 or uint64)
        segment_range: Table boundary offsets where segment_range[i] is the
                       start index for table i (int64)
        evict_strategy: Optional eviction strategy (for LFU mode)
        frequency_counts: Optional input frequency counts per key
        keep_num_valid: Keep counts on device and return capacity-sized vectors.
            Only the prefix ending at unique_keys_table_range[-1] is valid.

    Returns:
        Tuple of (unique_keys, reverse_indices, unique_keys_table_range,
                  unique_frequencies, unique_size_per_table).
        The per-table counts are on CPU by default for the expansion check.
        With keep_num_valid they stay on the input device.
    """
    with torch.cuda.nvtx.range("op:segmented_unique"):
        num_keys = keys.size(0)
        num_tables = segment_range.size(0) - 1
        device = keys.device

        if num_keys == 0:
            empty_keys = torch.empty(0, dtype=keys.dtype, device=device)
            empty_reverse_indices = torch.empty(0, dtype=torch.int64, device=device)
            d_table_range = torch.zeros(
                num_tables + 1, dtype=torch.int64, device=device
            )
            unique_size_per_table = torch.zeros(
                num_tables,
                dtype=torch.int64,
                device=device if keep_num_valid else "cpu",
            )
            return (
                empty_keys,
                empty_reverse_indices,
                d_table_range,
                None,
                unique_size_per_table,
            )

        is_lfu_enabled = (
            evict_strategy == EvictStrategy.KLfu if evict_strategy else False
        )
        need_frequency_output = is_lfu_enabled or frequency_counts is not None

        input_frequencies = None
        if frequency_counts is not None:
            input_frequencies = frequency_counts
        elif need_frequency_output:
            input_frequencies = torch.empty(0, dtype=torch.int64, device=device)

        (
            _num_uniques,
            unique_keys,
            reverse_indices,
            table_offsets,
            freq_counters,
        ) = segmented_unique_cuda(keys, segment_range, num_tables, input_frequencies)

        counts = freq_counters if need_frequency_output else None
        if keep_num_valid:
            return (
                unique_keys,
                reverse_indices,
                table_offsets,
                counts,
                table_offsets.diff(),
            )

        offsets_cpu = _copy_cuda_tensor_to_pinned_cpu(table_offsets)
        total = offsets_cpu[-1].item()
        return (
            unique_keys[:total],
            reverse_indices,
            table_offsets,
            counts[:total] if counts is not None and total else None,
            offsets_cpu.diff(),
        )


def largest_score_per_unique_key(
    scores: torch.Tensor, reverse_indices: torch.Tensor, num_unique: int
) -> torch.Tensor:
    """The score of each unique key: the largest of those its occurrences had.

    ``reverse_indices[i]`` is the unique key that input key ``i`` was merged
    into; a key that was not repeated keeps its own score.
    """
    unique_scores = torch.zeros(num_unique, dtype=torch.int64, device=scores.device)
    return unique_scores.scatter_reduce_(
        0, reverse_indices, scores, reduce="amax", include_self=False
    )


def deduplicate_batch(
    batch: EmbeddingBatch,
    table_offsets: torch.Tensor,
    evict_strategy: Optional[EvictStrategy] = None,
    *,
    keep_num_valid: bool = False,
) -> Tuple[EmbeddingBatch, torch.Tensor, torch.Tensor]:
    """Return table-local uniques, the reverse map and per-table sizes.

    keep_num_valid leaves the length and sizes on the GPU. Consumers must
    respect the prefix in unique_batch.num_valid, including when indexing by tid.
    """
    if batch.num_valid is not None or batch.embs is not None:
        raise ValueError(
            "deduplicate_batch expects exact-sized input keys without embeddings"
        )
    frequencies = batch.frequencies
    (
        unique_keys,
        reverse_indices,
        unique_offsets,
        unique_frequencies,
        num_unique_per_table,
    ) = segmented_unique(
        batch.keys,
        table_offsets,
        evict_strategy,
        frequencies.long() if frequencies is not None else None,
        keep_num_valid=keep_num_valid,
    )
    scores = batch.customized_scores
    unique_batch = EmbeddingBatch(
        keys=unique_keys,
        tids=expand_table_ids_cuda(unique_offsets, unique_keys.numel()),
        frequencies=unique_frequencies,
        num_valid=unique_offsets[-1:] if keep_num_valid else None,
        customized_scores=(
            largest_score_per_unique_key(scores, reverse_indices, unique_keys.numel())
            if scores is not None
            else None
        ),
    )
    return unique_batch, reverse_indices, num_unique_per_table
