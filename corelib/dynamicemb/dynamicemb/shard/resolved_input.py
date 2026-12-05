# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Local value rows and the batch metadata that keeps those rows usable.

This is an internal input_dist -> grouped lookup boundary. Keys used for output
indices remain in SequenceShardingContext.features_before_input_dist. The
original local keys, hash slots and row-lifetime metadata remain in PrefetchState;
only the KJT consumed by lookup carries value rows instead of keys.
"""

from typing import List, Optional, cast

import torch
from torchrec.sparse.jagged_tensor import KeyedJaggedTensor

from ..batched_dynamicemb_function import PrefetchState
from ..score.kjt import _shallow_copy_as, get_scores


class ResolvedEmbeddingInput(KeyedJaggedTensor):
    """A grouped lookup's KJT, with resolved groups retained across its split.

    The only split after input_dist is TorchRec's split by kernel group. Keeping
    those pieces also keeps their explicit PrefetchStates, including for groups
    that share a feature across tables. Unresolved groups are ordinary KJTs.
    """

    @classmethod
    def from_rows(
        cls, features: KeyedJaggedTensor, state: PrefetchState
    ) -> "ResolvedEmbeddingInput":
        assert state.value_row_indices is not None
        rows = state.occurrence_rows
        if rows is None:
            rows = state.value_row_indices[state.reverse_indices]
        state.occurrence_rows = rows
        return _shallow_copy_as(
            cls,
            features,
            _values=rows,
            # A cached JaggedTensor dictionary still refers to the old keys.
            _jt_dict=None,
            prefetch_state=state,
            _original_dtype=features.values().dtype,
            _original_scores=get_scores(features),
            _feature_splits=[len(features.keys())],
            _groups=None,
        )

    @classmethod
    def from_groups(
        cls,
        features: KeyedJaggedTensor,
        groups: List[KeyedJaggedTensor],
        feature_splits: List[int],
        recompute_lengths: bool = False,
    ) -> "ResolvedEmbeddingInput":
        fields = {}
        if recompute_lengths:
            fields = dict(
                _lengths=torch.cat([group.lengths() for group in groups]),
                _offsets=None,
                _length_per_key=None,
                _offset_per_key=None,
            )
        return _shallow_copy_as(
            cls,
            features,
            _values=(
                groups[0].values()
                if len(groups) == 1
                else torch.cat([group.values() for group in groups])
            ),
            _jt_dict=None,
            prefetch_state=None,
            _original_dtype=features.values().dtype,
            _original_scores=get_scores(features),
            _feature_splits=feature_splits,
            _groups=groups,
            **fields,
        )

    prefetch_state: Optional[PrefetchState]
    _original_scores: Optional[torch.Tensor] = None
    _feature_splits: List[int]
    _groups: Optional[List[KeyedJaggedTensor]]

    def original_features(self) -> KeyedJaggedTensor:
        """Key-ordered input for observers such as TorchRec's model tracker."""
        state = self.prefetch_state
        values = (
            state.unique_keys[state.reverse_indices].to(self._original_dtype)
            if state is not None
            else torch.cat(
                [
                    group.original_features().values()
                    if isinstance(group, ResolvedEmbeddingInput)
                    else group.values()
                    for group in cast(List[KeyedJaggedTensor], self._groups)
                ]
            )
        )
        features = _shallow_copy_as(
            KeyedJaggedTensor,
            self,
            _values=values,
            _jt_dict=None,
        )
        if self._original_scores is not None and (
            self._original_scores.numel() == values.numel()
        ):
            from ..score.kjt import ScoredKeyedJaggedTensor

            return ScoredKeyedJaggedTensor.from_kjt(features, self._original_scores)
        if state is not None and state.unique_scores is not None:
            from ..score.kjt import ScoredKeyedJaggedTensor

            features = ScoredKeyedJaggedTensor.from_kjt(
                features, state.unique_scores[state.reverse_indices]
            )
        elif state is None and self._groups is not None:
            from ..score.kjt import ScoredKeyedJaggedTensor, get_scores

            group_originals = [
                group.original_features()
                if isinstance(group, ResolvedEmbeddingInput)
                else group
                for group in cast(List[KeyedJaggedTensor], self._groups)
            ]
            group_scores = [get_scores(g) for g in group_originals]
            if any(s is not None for s in group_scores) and all(
                s is not None for s in group_scores
            ):
                features = ScoredKeyedJaggedTensor.from_kjt(
                    features, torch.cat(cast(List[torch.Tensor], group_scores))
                )
        return features

    def split(self, segments: List[int]) -> List[KeyedJaggedTensor]:
        if segments != self._feature_splits:
            raise ValueError(
                "Resolved embedding input must be split by its kernel groups"
            )
        return self._groups if self._groups is not None else [self]

    def record_stream(self, stream: torch.cuda.Stream) -> None:
        super().record_stream(stream)
        if self.prefetch_state is not None:
            self.prefetch_state.record_stream(stream)
        if self._original_scores is not None:
            self._original_scores.record_stream(stream)
        if self._groups is not None:
            for group in self._groups:
                group.record_stream(stream)
