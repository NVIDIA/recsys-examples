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

import threading
import weakref
from collections import deque
from typing import Callable, List, Optional, Tuple

import torch
from dynamicemb.dynamicemb_config import DIST_TYPE_CODES
from dynamicemb.key_ownership import hashed_shard_capacity
from dynamicemb_extensions import (
    block_bucketize_sparse_features,
    compute_dedup_lengths_cuda,
    get_table_range,
    segmented_unique_cuda,
)
from torch import distributed as dist
from torchrec.distributed.dist_data import KJTAllToAll, KJTAllToAllTensorsAwaitable
from torchrec.distributed.embedding_sharding import (
    KJTSplitsAllToAllMeta,
    _fx_wrap_batch_size_per_feature,
    _fx_wrap_gen_list_n_times,
    _fx_wrap_max_B,
    _fx_wrap_stride,
    _fx_wrap_stride_per_key_per_rank,
    _fx_wrap_tensor_to_device_dtype,
)
from torchrec.distributed.sharding.rw_sharding import (
    RwSparseFeaturesDist as _RwSparseFeaturesDist,
)
from torchrec.distributed.types import Awaitable
from torchrec.fx.utils import assert_fx_safe
from torchrec.sparse.jagged_tensor import KeyedJaggedTensor

from ..score.kjt import ScoredKeyedJaggedTensor, _shallow_copy_as
from .hier_output_dist import (
    DynamicEmbSequenceShardingContext,
    HierDist,
    PooledHierShardingContext,
    PooledSequenceShardingContext,
)

torch.fx.wrap("len")


def deduplicate_features(features, table_offsets, needs_counters, device_sized):
    """Deduplicate within each table, retaining the original-to-unique row map."""
    values = features.values().contiguous()
    offsets = features.offsets().long()
    total_bags = offsets.numel() - 1
    if values.numel() == 0:
        empty = offsets.new_empty(0)
        return values, empty, empty, features.lengths().long(), offsets
    table_range = get_table_range(offsets, table_offsets)
    count, keys, reverse, ends, counts = segmented_unique_cuda(
        values.long() if values.dtype == torch.int32 else values,
        table_range,
        table_offsets.numel() - 1,
        offsets.new_empty(0) if needs_counters else None,
    )
    lengths, dedup_offsets = compute_dedup_lengths_cuda(
        ends,
        table_offsets,
        table_offsets.numel() - 1,
        total_bags // len(features.keys()),
        total_bags,
    )
    if not device_sized:
        n = count.item()
        keys, counts = keys[:n], counts[:n]
    return keys.to(values.dtype), reverse, counts, lengths, dedup_offsets


def dist_type_codes(
    dist_types: List[str], device: Optional[torch.device] = None
) -> torch.Tensor:
    """The per-feature ``dist_type`` as the int32 codes the kernel switches on.

    Built once, when the distributor is, rather than per forward: the features
    a distributor serves are fixed at construction, and so is their order.

    There is no default: the caller holds the sharding's feature order, and a
    rule guessed here would be applied to every key without a word.
    """
    if dist_types is None:
        raise ValueError(
            "dist_types is required, one entry per feature in the same order as "
            "feature_hash_sizes."
        )
    try:
        codes = [DIST_TYPE_CODES[dist_type] for dist_type in dist_types]
    except KeyError as missing:
        raise ValueError(
            f"Not support dist type of {missing.args[0]!r}, "
            f"expected one of {sorted(DIST_TYPE_CODES)}"
        ) from None
    return torch.tensor(codes, dtype=torch.int32, device=device)


def routing_param_tensors(
    dist_types: List[str],
    routing_params: Optional[List[Tuple[int, int, int]]],
    num_shards: int,
    device: Optional[torch.device] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """The per-feature ``(global_capacity, shard_capacity)`` as two int64 tensors:
    :func:`routing_param_lists` on the device."""
    global_caps, shard_caps = routing_param_lists(
        dist_types, routing_params, num_shards
    )
    return (
        torch.tensor(global_caps, dtype=torch.int64, device=device),
        torch.tensor(shard_caps, dtype=torch.int64, device=device),
    )


def routing_param_lists(
    dist_types: List[str],
    routing_params: Optional[List[Tuple[int, int, int]]],
    num_shards: int,
) -> Tuple[List[int], List[int]]:
    """The per-feature ``(global_capacity, shard_capacity)`` as two lists of ints.

    The parameters of the ``hash_bucket`` rule, in the same feature order as
    :func:`dist_type_codes`; the kernel indexes all three with the same ``t``.
    ``routing_params`` carries, per feature, ``(global_capacity, bucket_capacity,
    max_capacity)`` from the table's options; the shard capacity is **derived**
    here, ``hashed_shard_capacity(global_capacity, bucket_capacity, num_shards)``,
    the way the host rule (:func:`~dynamicemb.key_ownership.owning_shard`) derives
    it, so the two cannot disagree. ``max_capacity`` is the capacity the table
    was sized to at plan time; it has to equal the derived value, or the plan was
    made for another number of shards than this distributor has, and the kernel
    would route keys by one rule while a checkpoint load filters them by another.

    Built once, when the distributor is, and validated here on the host so the
    per-batch kernel call stays free of checks and syncs. A ``hash_bucket``
    feature needs all three numbers positive and ``global_capacity`` a multiple
    of ``bucket_capacity``; the derived shard capacity then satisfies
    ``ceil(global / shard) <= num_shards``, so the kernel never names a shard that
    does not exist. Features under another rule carry ``(0, 0)``, which the kernel
    does not read.
    """
    if routing_params is None:
        routing_params = [(0, 0, 0)] * len(dist_types)
    if len(routing_params) != len(dist_types):
        raise ValueError(
            f"routing_params has {len(routing_params)} entries for "
            f"{len(dist_types)} features"
        )
    global_caps: List[int] = []
    shard_caps: List[int] = []
    for t, (dist_type, (global_capacity, bucket_capacity, max_capacity)) in enumerate(
        zip(dist_types, routing_params)
    ):
        shard_capacity = 0
        if dist_type != "hash_bucket":
            global_capacity = 0
        else:
            global_capacity = int(global_capacity)
            bucket_capacity, max_capacity = int(bucket_capacity), int(max_capacity)
            if global_capacity <= 0 or bucket_capacity <= 0 or max_capacity <= 0:
                raise ValueError(
                    f"feature {t} uses dist_type 'hash_bucket' and needs a "
                    "positive global_capacity, bucket_capacity and max_capacity, "
                    f"got ({global_capacity}, {bucket_capacity}, {max_capacity})"
                )
            shard_capacity = hashed_shard_capacity(
                global_capacity, bucket_capacity, num_shards
            )
            if shard_capacity != max_capacity:
                raise ValueError(
                    f"feature {t}: a hash_bucket table of global_capacity "
                    f"{global_capacity} and bucket_capacity {bucket_capacity} holds "
                    f"{shard_capacity} rows per shard over {num_shards} shards, but "
                    f"its max_capacity is {max_capacity}: the plan was made for "
                    "another number of shards than this distributor has"
                )
        global_caps.append(global_capacity)
        shard_caps.append(shard_capacity)
    return global_caps, shard_caps


def bucketize_kjt_before_all2all(
    kjt: KeyedJaggedTensor,
    num_buckets: int,
    block_sizes: torch.Tensor,
    output_permute: bool = False,
    bucketize_pos: bool = False,
    block_bucketize_row_pos: Optional[List[torch.Tensor]] = None,
    dist_type_per_feature: Optional[torch.Tensor] = None,
    global_capacity_per_feature: Optional[torch.Tensor] = None,
    shard_capacity_per_feature: Optional[torch.Tensor] = None,
) -> Tuple[KeyedJaggedTensor, Optional[torch.Tensor]]:
    """
    Bucketizes the `values` in KeyedJaggedTensor into `num_buckets` buckets,
    `lengths` are readjusted based on the bucketization results.

    Note: This function should be used only for row-wise sharding before calling
    `KJTAllToAll`.

    Args:
        num_buckets (int): number of buckets to bucketize the values into.
        block_sizes: (torch.Tensor): bucket sizes for the keyed dimension.
        output_permute (bool): output the memory location mapping from the unbucketized
            values to bucketized values or not.
        bucketize_pos (bool): output the changed position of the bucketized values or
            not.
        block_bucketize_row_pos (Optional[List[torch.Tensor]]): The offsets of shard size for each feature.
            Only for features whose dist_type is ``continuous``: the kernel places keys by
            these row ranges and ignores ``dist_type_per_feature``, so any other dist_type
            raises ``ValueError`` instead of being routed by a rule it does not follow.
        dist_type_per_feature (Optional[torch.Tensor]): int32 key -> rank rule per
            feature, from :func:`dist_type_codes`, in the same feature order as
            ``block_sizes`` -- the kernel indexes both with the same ``t``.
        global_capacity_per_feature / shard_capacity_per_feature (Optional[torch.Tensor]):
            int64 parameters of the ``hash_bucket`` rule per feature, from
            :func:`routing_param_tensors`. Required when any feature uses that
            rule; left ``None`` otherwise, the kernel gets zeros it never reads.

    Returns:
        Tuple[KeyedJaggedTensor, Optional[torch.Tensor]]: the bucketized `KeyedJaggedTensor` and the optional permute mapping from the unbucketized values to bucketized value.
    """

    num_features = len(kjt.keys())
    assert_fx_safe(
        block_sizes.numel() == num_features,
        f"Expecting block sizes for {num_features} features, but {block_sizes.numel()} received.",
    )
    assert_fx_safe(
        dist_type_per_feature.numel() == num_features,
        f"Expecting dist types for {num_features} features, but {dist_type_per_feature.numel()} received.",
    )
    block_sizes_new_type = _fx_wrap_tensor_to_device_dtype(block_sizes, kjt.values())
    dist_type_t = dist_type_per_feature.to(device=kjt.values().device)
    if block_bucketize_row_pos is not None:
        # The positions are the starts of uneven row ranges, one per rank, and
        # the kernel then places every key by binary search in them without
        # reading the feature's dist_type -- which is right for 'continuous'
        # and for nothing else: a roundrobin, hash_roundrobin or hash_bucket
        # key would be sent by its row range and stored by a rank whose rule
        # never looks there, with nothing raising. This path is not on the
        # distributors' call (they pass no positions), so the host sync is
        # paid only by a caller that asked for it.
        not_continuous = dist_type_t != DIST_TYPE_CODES["continuous"]
        if bool(not_continuous.any().item()):
            names = [
                key
                for key, bad in zip(kjt.keys(), not_continuous.tolist())
                if bad
            ]
            raise ValueError(
                "block_bucketize_row_pos places keys by row range, which only "
                "dist_type 'continuous' means; features "
                f"{names} use another dist_type. Pass no positions, or give "
                "every feature dist_type 'continuous'."
            )
    if global_capacity_per_feature is None or shard_capacity_per_feature is None:
        # Only a caller outside the distributors gets here (they always pass
        # both). A hash_bucket feature cannot be routed without them, and
        # the kernel would divide by zero rather than say so -- check on the
        # host instead, at the price of one sync on this path.
        if bool((dist_type_t == DIST_TYPE_CODES["hash_bucket"]).any().item()):
            raise ValueError(
                "a feature uses dist_type 'hash_bucket', which needs "
                "global_capacity_per_feature and shard_capacity_per_feature "
                "(see routing_param_tensors)"
            )
        zeros = torch.zeros(num_features, dtype=torch.int64, device=kjt.values().device)
        global_capacity_per_feature = zeros
        shard_capacity_per_feature = zeros
    assert_fx_safe(
        global_capacity_per_feature.numel() == num_features
        and shard_capacity_per_feature.numel() == num_features,
        f"Expecting routing parameters for {num_features} features, but "
        f"{global_capacity_per_feature.numel()}/{shard_capacity_per_feature.numel()} received.",
    )
    global_capacity_t = global_capacity_per_feature.to(device=kjt.values().device)
    shard_capacity_t = shard_capacity_per_feature.to(device=kjt.values().device)

    (
        bucketized_lengths,
        bucketized_indices,
        bucketized_weights,
        pos,
        unbucketize_permute,
    ) = block_bucketize_sparse_features(
        kjt.lengths().view(-1),
        kjt.values(),
        bucketize_pos=bucketize_pos,
        sequence=output_permute,
        block_sizes=block_sizes_new_type,
        my_size=num_buckets,
        weights=kjt.weights_or_none(),
        batch_size_per_feature=_fx_wrap_batch_size_per_feature(kjt),
        max_B=_fx_wrap_max_B(kjt),
        block_bucketize_pos=block_bucketize_row_pos,  # each tensor should have the same dtype as kjt.lengths()
        dist_type_per_feature=dist_type_t,
        global_capacity_per_feature=global_capacity_t,
        shard_capacity_per_feature=shard_capacity_t,
    )

    return (
        KeyedJaggedTensor(
            # duplicate keys will be resolved by AllToAll
            keys=_fx_wrap_gen_list_n_times(kjt.keys(), num_buckets),
            values=bucketized_indices,
            weights=_determine_output_weights(
                kjt, pos, bucketize_pos, bucketized_weights
            ),
            lengths=bucketized_lengths.view(-1),
            offsets=None,
            stride=_fx_wrap_stride(kjt),
            stride_per_key_per_rank=_fx_wrap_stride_per_key_per_rank(kjt, num_buckets),
            length_per_key=None,
            offset_per_key=None,
            index_per_key=None,
        ),
        unbucketize_permute,
    )


def permute_scores_like_keys(
    scores: torch.Tensor, unbucketize_permute: torch.Tensor
) -> torch.Tensor:
    """``scores`` in the order :func:`bucketize_kjt_before_all2all` put its keys.

    ``unbucketize_permute[i]`` is where the bucketize moved the ``i``-th input
    key, so the score of that key goes there too. It is a permutation, so the
    scatter writes each place once and gives the same result every time.
    """
    return torch.empty_like(scores).index_copy_(0, unbucketize_permute.long(), scores)


class _ScoredTensorsAwaitable(KJTAllToAllTensorsAwaitable):
    """The keys' tensors all2all, waiting for the scores' too.

    It is a ``KJTAllToAllTensorsAwaitable`` on purpose: TorchRec reads the
    ``input_splits``, ``output_splits`` and recat the output distribution needs
    off the instances of that class, and skips anything else. It takes over the
    state of the keys' awaitable instead of issuing the all2all again.
    """

    def __init__(
        self,
        keys_awaitable: KJTAllToAllTensorsAwaitable,
        scores_awaitable: KJTAllToAllTensorsAwaitable,
    ) -> None:
        self.__dict__.update(keys_awaitable.__dict__)
        self._scores_awaitable = scores_awaitable

    def clear_inputs(self) -> int:
        return super().clear_inputs() + self._scores_awaitable.clear_inputs()

    def _wait_impl(self) -> ScoredKeyedJaggedTensor:
        keys = super()._wait_impl()
        scores = self._scores_awaitable.wait()
        # Same lengths, same recat: the scores come out in the keys' order.
        return ScoredKeyedJaggedTensor.from_kjt(keys, scores.values())


class _ScoredSplitsAwaitable(Awaitable[KJTAllToAllTensorsAwaitable]):
    """The first level of the keys' all2all and of the scores'.

    The keys' tensors are waited for before the scores', on every rank, so the
    two all2alls are issued in the same order everywhere.
    """

    def __init__(self, keys_awaitable, scores_awaitable) -> None:
        super().__init__()
        self._keys_awaitable = keys_awaitable
        self._scores_awaitable = scores_awaitable

    def _wait_impl(self) -> KJTAllToAllTensorsAwaitable:
        keys = self._keys_awaitable.wait()
        return _ScoredTensorsAwaitable(keys, self._scores_awaitable.wait())


class _ResolveOnce:
    def __init__(self, postprocessor):
        self._postprocessor = postprocessor
        self._resolved = None

    def __call__(self, features):
        if self._resolved is None:
            self._resolved = self._postprocessor(features)
        return self._resolved


class _ReceiverInputMeta(type(KeyedJaggedTensor)):  # type: ignore[misc]
    def __init__(cls, name, bases, attrs):
        type.__init__(cls, name, bases, attrs)


def _new_receiver_type():
    resolver_slot = [None]

    class ReceiverInput(KeyedJaggedTensor, metaclass=_ReceiverInputMeta):
        @staticmethod
        def dist_init(*args, **kwargs):
            ref = resolver_slot[0]
            resolve = None if ref is None else ref()
            assert resolve is not None, "Receiver input must own its resolver"
            if resolve._resolved is None:
                return resolve(KeyedJaggedTensor.dist_init(*args, **kwargs))
            return resolve._resolved

    return ReceiverInput, resolver_slot


class _ReceiverTypePool:
    def __init__(self):
        self._free = deque(maxlen=8)
        self._lock = threading.Lock()

    def take(self):
        with self._lock:
            try:
                return self._free.pop()
            except IndexError:
                pass
        return _new_receiver_type()

    def put(self, entry, expected_ref):
        receiver_type, resolver_slot = entry
        with self._lock:
            if resolver_slot[0] is expected_ref:
                resolver_slot[0] = None
                self._free.append(entry)

    def __reduce__(self):
        return (_ReceiverTypePool, ())


def resolve_at_receive(features, postprocessor, type_pool=None):
    resolver = _ResolveOnce(postprocessor)
    receiver_type, resolver_slot = (
        type_pool.take() if type_pool is not None else _new_receiver_type()
    )
    if type_pool is None:
        resolver_slot[0] = weakref.ref(resolver)
    else:
        entry = (receiver_type, resolver_slot)
        resolver_slot[0] = weakref.ref(
            resolver, lambda ref: type_pool.put(entry, ref)
        )
    return _shallow_copy_as(receiver_type, features, _receiver_resolver=resolver)


class _PostprocessedSplitsAwaitable(Awaitable[KJTAllToAllTensorsAwaitable]):
    def __init__(self, awaitable, postprocessor) -> None:
        super().__init__()
        self._awaitable = awaitable
        self._resolve_once = _ResolveOnce(postprocessor)
        self._tensors: Optional[KJTAllToAllTensorsAwaitable] = None

    def _wait_impl(self) -> KJTAllToAllTensorsAwaitable:
        if self._tensors is None:
            tensors = self._awaitable.wait()
            tensors.callbacks.append(self._resolve_once)
            self._tensors = tensors
        return self._tensors


def _determine_output_weights(kjt, pos, bucketize_pos, bucketized_weights):
    """
    Determine which weights to return: pos or bucketized_weights.

    If the input weights appear to be frequency counters (float values that were
    converted from uint64), preserve them instead of overriding with pos.
    """

    if not bucketize_pos:
        return bucketized_weights

    if kjt.weights_or_none() is not None and bucketized_weights is not None:
        # weights_as_int = bucketized_weights.long()
        # weights_back_to_float = weights_as_int.float()

        # if torch.allclose(
        #     bucketized_weights, weights_back_to_float, atol=1e-6
        # ) and torch.all(bucketized_weights >= 0):
        return bucketized_weights

    result = pos if bucketize_pos else bucketized_weights

    return result


class RwSparseFeaturesDist(_RwSparseFeaturesDist):
    """TorchRec's row-wise distributor, bucketizing by DynamicEmb's rule.

    Apart from :meth:`hier_forward`, the distribution is TorchRec's: the
    per-feature block sizes, the KJTAllToAll and its splits, the sequence
    permute, all come from ``super().__init__``. One call differs. TorchRec
    places a key by the block of rows it falls in and rewrites it to its
    offset inside that block; DynamicEmb has three rules
    (``dyn_emb::DistType``), two of which leave the key global, because a hash
    table has no row index to rewrite it into.

    Args:
        dist_types: the rule per feature, in the same order as
            ``feature_hash_sizes`` -- the kernel indexes both with the same
            ``t``, and building them together here is what keeps them aligned.
        per_key_score: the sparse features carry a score per key
            (:class:`~dynamicemb.score.kjt.ScoredKeyedJaggedTensor`), sent by
            an all2all of their own beside the keys', and handed on with the
            received keys.
        hier: the sharding's hierarchical dist (``shard/hier_output_dist.py``),
            whose input dist :meth:`hier_forward` runs, or None. ``forward``
            stays TorchRec's distribution, for the calls that do not take it.
            None where ``per_key_score``: :meth:`hier_forward` carries no
            scores.
    """

    def __init__(
        self,
        pg: dist.ProcessGroup,
        num_features: int,
        feature_hash_sizes: List[int],
        device: Optional[torch.device] = None,
        is_sequence: bool = False,
        has_feature_processor: bool = False,
        need_pos: bool = False,
        dist_types: Optional[List[str]] = None,
        per_key_score: bool = False,
        hier: Optional[HierDist] = None,
        routing_params: Optional[List[Tuple[int, int, int]]] = None,
        input_postprocessor: Optional[
            Callable[[KeyedJaggedTensor], KeyedJaggedTensor]
        ] = None,
    ) -> None:
        super().__init__(
            pg=pg,
            num_features=num_features,
            feature_hash_sizes=feature_hash_sizes,
            device=device,
            is_sequence=is_sequence,
            has_feature_processor=has_feature_processor,
            need_pos=need_pos,
        )
        self.register_buffer(
            "_dist_type_tensor",
            dist_type_codes(dist_types, device=device),
            persistent=False,
        )
        # The hash_bucket parameters per feature (see routing_param_tensors),
        # validated against this distributor's fan-out, the world.
        # The same on the host, which the hierarchical dist takes (a host sync
        # to read them back from the device would come with every call).
        self._global_capacity_list, self._shard_capacity_list = routing_param_lists(
            dist_types, routing_params, self._world_size
        )
        self.register_buffer(
            "_global_capacity_tensor",
            torch.tensor(
                self._global_capacity_list, dtype=torch.int64, device=device
            ),
            persistent=False,
        )
        self.register_buffer(
            "_shard_capacity_tensor",
            torch.tensor(self._shard_capacity_list, dtype=torch.int64, device=device),
            persistent=False,
        )
        self._score_dist: Optional[KJTAllToAll] = (
            KJTAllToAll(pg=pg, splits=[num_features] * pg.size())
            if per_key_score
            else None
        )
        # the same codes on the host, which the hierarchical dist takes
        # (dist_type_codes checked them)
        self._dist_type_codes: List[int] = [DIST_TYPE_CODES[t] for t in dist_types]
        self.hier = hier
        self._input_postprocessor = input_postprocessor
        self._receiver_types = _ReceiverTypePool()
        self._resolve_via_dist_init = (
            input_postprocessor is not None and not per_key_score and pg.size() > 1
        )
        if input_postprocessor is not None and not self._resolve_via_dist_init:
            self._key_dist = self._dist
            del self._dist

    def forward(
        self,
        sparse_features: KeyedJaggedTensor,
    ) -> Awaitable[Awaitable[KeyedJaggedTensor]]:
        """Bucketize by ``dist_type``, then TorchRec's AlltoAll unchanged."""
        # A collection that takes a score per key refuses a plain input while it
        # trains (see ``require_scores``) and, in evaluation, drops the scores of
        # an input that has them (``without_scores``), so what arrives here is
        # scored exactly when training: the same on every rank, which the
        # all2all of the scores, a collective, needs.
        takes_scores = self._score_dist is not None and isinstance(
            sparse_features, ScoredKeyedJaggedTensor
        )
        bucketized_features, unbucketize_permute = self._bucketize(
            sparse_features, takes_scores
        )
        self.unbucketize_permute_tensor = (
            unbucketize_permute if self._is_sequence else None
        )

        if self._resolve_via_dist_init:
            bucketized_features = resolve_at_receive(
                bucketized_features, self._input_postprocessor, self._receiver_types
            )
        key_dist = (
            self._dist
            if self._resolve_via_dist_init or self._input_postprocessor is None
            else self._key_dist
        )
        keys_dist = key_dist(bucketized_features)
        if not takes_scores:
            return self._postprocess(keys_dist)

        # TrainPipelineSparseDist swaps ``_dist.forward`` for one that returns
        # the metadata of a splits all2all it fuses across modules, not an
        # awaitable. The fused path rebuilds the keys' tensors awaitable itself
        # and has nowhere to carry the scores, so it is refused for now.
        if isinstance(keys_dist, KJTSplitsAllToAllMeta):
            raise NotImplementedError(
                "A table with score_strategy PRECISE_CUSTOMIZED cannot be "
                "trained with a TorchRec train pipeline "
                "(TrainPipelineSparseDist and its variants) yet: the pipeline "
                "fuses the splits all2all of the keys and has no channel for "
                "per-key scores. Run the model without the pipeline."
            )

        scores = permute_scores_like_keys(sparse_features.scores(), unbucketize_permute)
        # The scores are sent as the values of a KJT of the keys' shape. Its
        # lengths are a copy: ``clear_inputs`` frees what an all2all was given
        # once that all2all is done, and must not take the other's lengths away.
        scores_kjt = KeyedJaggedTensor(
            keys=bucketized_features.keys(),
            values=scores,
            lengths=bucketized_features.lengths().clone(),
            stride=bucketized_features.stride(),
        )
        return self._postprocess(
            _ScoredSplitsAwaitable(keys_dist, self._score_dist(scores_kjt))
        )

    def _postprocess(self, awaitable):
        if self._input_postprocessor is None or self._resolve_via_dist_init:
            return awaitable
        return _PostprocessedSplitsAwaitable(awaitable, self._input_postprocessor)

    def _bucketize(
        self, sparse_features: KeyedJaggedTensor, takes_scores: bool = False
    ) -> Tuple[KeyedJaggedTensor, Optional[torch.Tensor]]:
        return bucketize_kjt_before_all2all(
            sparse_features,
            num_buckets=self._world_size,
            block_sizes=self._feature_block_sizes_tensor,
            # The scores are moved by it too, though only a sequence embedding
            # needs it afterwards.
            output_permute=self._is_sequence or takes_scores,
            bucketize_pos=(
                self._has_feature_processor
                if sparse_features.weights_or_none() is None
                else self._need_pos
            ),
            dist_type_per_feature=self._dist_type_tensor,
            global_capacity_per_feature=self._global_capacity_tensor,
            shard_capacity_per_feature=self._shard_capacity_tensor,
        )

    def hier_setup(self, weighted: bool, index_dedup: bool) -> bool:
        """Whether the sharding takes its hierarchical dist; the first call
        builds it, collectively (``HierDist.setup``), with this input
        dist's rule of each feature. ``weighted``: the keys carry weights
        (index dedup's frequency counters); ``index_dedup``: the sharder's
        ``use_index_dedup``. A call on that dist deduplicates the sharding's
        keys either way; tables that clip gradients need the flag."""
        # hash_bucket's two parameters of each feature (0 for the other rules), on the host
        return self.hier.setup(
            self._dist_type_codes,
            weighted,
            index_dedup,
            global_capacities=self._global_capacity_list,
            shard_capacities=self._shard_capacity_list,
        )

    def hier_forward(
        self,
        features: KeyedJaggedTensor,
        input_features: KeyedJaggedTensor,
        reverse_indices: torch.Tensor,
        sharding_ctx: DynamicEmbSequenceShardingContext,
    ) -> "HierStartAwaitable":
        """The hierarchical input dist of a call: the sharding's operator
        queues all of it on the current stream at once (``op.input_dist``),
        and reads nothing on the host. The second wait copies the call's
        status to the host and raises if the call does not fit the
        capacities. See docs/hier_output_dist.md, sections 7.3 and 10.

        Args:
            features: the keys to send, ``int32`` or ``int64``,
                index-deduplicated: only the first keys are valid, and only
                the device knows how many. The op gets ``int32`` keys as
                ``int64`` (docs/hier_output_dist.md, section 10.1).
            input_features: the KJT ``construct_jagged_tensors`` reads (the
                input before index dedup).
            reverse_indices: index dedup's map from the input's rows to the
                rows of ``features``.
            sharding_ctx: the call's sharding context, which gets what the
                output dist takes (``hier_result``).
        """
        if features.stride() == 0:
            raise ValueError(
                "RwSparseFeaturesDist: an empty local batch (stride 0) is not "
                "supported: DynamicEmb's bucketize and TorchRec's "
                "construct_jagged_tensors take no such batch"
            )
        offsets = features.offsets_or_none()
        weights = features.weights_or_none()
        # The op reads a key in its own width. DynamicEmb's bucketize and
        # key_ownership read an int32 key as the int64 key of its value, the
        # key a table stores and a checkpoint holds: so the op gets int32 keys
        # as int64, and gives each key the owner they give it.
        keys = features.values()
        if keys.dtype == torch.int32:
            keys = keys.long()
        in_dist = self.hier.op.input_dist(
            keys.contiguous(),
            offsets,
            features.lengths() if offsets is None else None,
            features.stride(),
            None if weights is None else weights.contiguous(),
            input_features.offsets(),
            reverse_indices,
        )
        return HierStartAwaitable(
            HierKJTAwaitable(
                self.hier,
                in_dist,
                (features, keys, input_features, reverse_indices),
                features.keys(),
                input_features,
                sharding_ctx,
                self._input_postprocessor,
            )
        )


class RwRequesterPooledInputDist(RwSparseFeaturesDist):
    """Keep the bags on the requester and send table-unique keys to the owners."""

    def __init__(
        self,
        *args,
        table_offsets,
        frequency_counters,
        is_weighted,
        lookup_by_features,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.register_buffer("_table_offsets", table_offsets, persistent=False)
        self._frequency_counters = frequency_counters
        self._is_weighted = is_weighted
        self._lookup_by_features = lookup_by_features

    def forward(self, features):
        if not self.training or features.variable_stride_per_key():
            return super().forward(features)
        hierarchical = self.hier is not None and self.hier_setup(
            self._frequency_counters, True
        )
        keys, reverse, counts, lengths, offsets = deduplicate_features(
            features, self._table_offsets, self._frequency_counters, hierarchical
        )
        unique = KeyedJaggedTensor(
            keys=features.keys(),
            values=keys,
            lengths=lengths,
            offsets=offsets,
            weights=counts.float() if self._frequency_counters else None,
            stride=features.stride(),
        )
        weights = features.weights_or_none() if self._is_weighted else None
        if hierarchical:
            context = PooledHierShardingContext(
                features, reverse, weights, self._lookup_by_features, self.hier
            )
            return self.hier_forward(unique, features, reverse, context)
        # Keep the actual TorchRec awaitable (or fused-pipeline splits
        # metadata) so TorchRec fills in the sequence splits and recat.
        request = super().forward(unique)
        context = PooledSequenceShardingContext(
            features, reverse, weights, self._lookup_by_features
        )
        context.unbucketize_permute_tensor = self.unbucketize_permute_tensor
        request.local_pool_context = context
        return request


class HierStartAwaitable(Awaitable[Awaitable[KeyedJaggedTensor]]):
    """The first wait of a call on the hierarchical dist: its input dist is
    queued already, so the wait returns the second at once."""

    def __init__(self, second: "HierKJTAwaitable") -> None:
        super().__init__()
        self._second = second

    @property
    def sharding_context(self):
        return self._second._sharding_ctx

    def _wait_impl(self) -> "HierKJTAwaitable":
        return self._second


class HierKJTAwaitable(Awaitable[KeyedJaggedTensor]):
    """The second wait of a call on the hierarchical dist: the call's status
    on the host, its one host sync; then the owner's KJT (the same KJT on a
    later wait), and the sharding context gets what the output dist takes. A
    call that does not fit the capacities raises RuntimeError, on every rank
    alike. Until then it holds the call's inputs, which the input dist reads
    on its stream."""

    def __init__(
        self,
        hier: HierDist,
        in_dist: Tuple,
        inputs: Tuple,
        keys: List[str],
        input_features: KeyedJaggedTensor,
        sharding_ctx: DynamicEmbSequenceShardingContext,
        postprocessor: Optional[
            Callable[[KeyedJaggedTensor], KeyedJaggedTensor]
        ] = None,
    ) -> None:
        super().__init__()
        self._hier = hier
        self._in_dist = in_dist
        self._inputs = inputs
        self._keys = keys
        self._input_features = input_features
        self._sharding_ctx = sharding_ctx
        self._kjt: Optional[KeyedJaggedTensor] = None
        self._postprocessor = postprocessor

    def _wait_impl(self) -> KeyedJaggedTensor:
        if self._kjt is None:
            kjt = self._hier.finish(
                self._in_dist, self._keys, self._input_features, self._sharding_ctx
            )
            if self._postprocessor is not None:
                resolved = self._postprocessor(kjt)
                self._hier.rebind_input(kjt, resolved)
                kjt = resolved
            self._kjt = kjt
            # What only this wait needed goes: a pipeline keeps this awaitable
            # until after the backward.
            self._in_dist = self._inputs = self._input_features = None
            self._sharding_ctx = None
        return self._kjt
