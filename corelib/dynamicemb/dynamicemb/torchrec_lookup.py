# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""TorchRec lookup over the rows resolved by DynamicEmb.

TorchRec's dense kernels own aligned uniform gather/pooling, with EC/EBC for
other layouts; DynamicEmb keeps admission, storage and its fused optimizer.
Weights address resolved persistent or compact rows, including initialized
rejected rows. No hash table is accessed here. Keeping this adapter outside the
nn.Module tree also keeps these temporary weight views out of checkpoints and
external optimizers.
"""

from itertools import accumulate
from threading import RLock
from weakref import ref

import torch
from torchrec import (
    EmbeddingBagCollection,
    EmbeddingBagConfig,
    EmbeddingCollection,
    EmbeddingConfig,
    KeyedJaggedTensor,
    PoolingType,
)
from torchrec.sparse.jagged_tensor import JaggedTensor

from .dense_lookup import OUTPUT_TYPES, DenseLookup
from .dynamicemb_config import DynamicEmbPoolingMode


class TorchRecLookup:
    def __init__(self, dims, feature_table_map, pooling_mode, device):
        self._feature_num = len(feature_table_map)
        self._uniform = len(set(dims)) == 1
        if not self._uniform and pooling_mode == DynamicEmbPoolingMode.NONE:
            raise ValueError(
                f"Sequence lookup requires a uniform embedding dim, got {dims}"
            )
        # A uniform-D workspace is one row-addressable matrix, even when its
        # rows belong to different persistent tables. One synthetic feature
        # lets TorchRec gather all rows / pool all bags in one call. The real
        # table ids and feature layout remain with DynamicEmb's backward.
        self._dims = [dims[0]] if self._uniform else dims
        self._feature_table_map = [0] if self._uniform else feature_table_map
        self._pooling_mode = pooling_mode
        self._device = device
        self._feature_names = [
            f"feature_{i}" for i in range(len(self._feature_table_map))
        ]
        self._modules = {}
        self._dense_modules = {}
        self._persistent = None
        self._fallback_lock = RLock()

    def __getstate__(self):
        with self._fallback_lock:
            return {
                name: value
                for name, value in vars(self).items()
                if name != "_fallback_lock"
            }

    def __setstate__(self, state):
        vars(self).update(state)
        self._fallback_lock = RLock()

    def persistent_weights(self, buffer, table_id: int = 0):
        """Borrow one stable value matrix without rebuilding its Tensor wrapper.

        Accepts either a single ExtendableBuffer or MixedDimBuffers with table_id.
        VMM growth preserves addresses but changes the logical shape. The
        lookup owns only view metadata; the storage/pin lease owns the buffer.
        A replacement buffer, even of the same shape, must get its own view.
        """
        shape_key = (
            (table_id, buffer.num_rows(table_id))
            if hasattr(buffer, "num_rows")
            else buffer.shape
        )
        entry = self._persistent
        if entry is None or entry[0]() is not buffer or entry[1] != shape_key:
            weights = (
                buffer.tensor(table_id)
                if hasattr(buffer, "num_rows")
                else buffer.tensor()
            )
            if weights.size(1) != self._dims[0]:
                weights = weights[:, : self._dims[0]]
            entry = (ref(buffer), shape_key, weights)
            self._persistent = entry
        return entry[2]

    def _dense_module(self, weighted):
        if weighted not in self._dense_modules:
            self._dense_modules[weighted] = DenseLookup(
                self._dims[0], self._pooling_mode, weighted, self._device
            )
        return self._dense_modules[weighted]

    def _module(self, weighted):
        if weighted not in self._modules:
            pooled = self._pooling_mode != DynamicEmbPoolingMode.NONE
            config_type = EmbeddingBagConfig if pooled else EmbeddingConfig
            configs = [
                config_type(
                    name=f"table_{t}",
                    embedding_dim=dim,
                    num_embeddings=1,
                    feature_names=[
                        self._feature_names[f]
                        for f, table in enumerate(self._feature_table_map)
                        if table == t
                    ],
                    init_fn=torch.nn.init.zeros_,
                    **(
                        {
                            "pooling": (
                                PoolingType.MEAN
                                if self._pooling_mode == DynamicEmbPoolingMode.MEAN
                                else PoolingType.SUM
                            )
                        }
                        if pooled
                        else {}
                    ),
                )
                for t, dim in enumerate(self._dims)
            ]
            # nn.Embedding/EmbeddingBag initialize their weights before TorchRec
            # applies init_fn. Build on meta so a cold lookup (including after
            # checkpoint restore) does not advance the caller's CUDA/CPU RNG.
            module = (
                EmbeddingBagCollection(
                    configs, is_weighted=weighted, device=torch.device("meta")
                )
                if pooled
                else EmbeddingCollection(configs, device=torch.device("meta"))
            )
            module.to_empty(device=self._device)
            with torch.no_grad():
                for weight in module.parameters():
                    weight.zero_()
                    weight.requires_grad_(False)
            self._modules[weighted] = module
        return self._modules[weighted]

    def __call__(
        self,
        unique_embs,
        batch,
        offsets,
        output_dtype,
        pooling_weights=None,
        *,
        indices=None,
    ):
        # Normally indices address the compact unique workspace. A single HBM
        # table/cache can instead bind its persistent buffer and physical rows.
        if (
            pooling_weights is not None
            and self._pooling_mode != DynamicEmbPoolingMode.SUM
        ):
            raise ValueError("Weighted lookup is only supported with SUM pooling")
        indices = batch.reverse_indices if indices is None else indices
        pooled = self._pooling_mode != DynamicEmbPoolingMode.NONE
        if (
            pooled
            and offsets.dim() == 1
            and offsets.numel() >= 1
            and offsets.dtype in (torch.int32, torch.int64)
            and (offsets.numel() - 1) % self._feature_num != 0
        ):
            raise ValueError(
                f"Pooled offsets length {offsets.numel()} is incompatible with "
                f"{self._feature_num} features"
            )
        if (
            self._uniform
            and self._dims[0] % 4 == 0
            and (not pooled or self._dims[0] <= 2048)
            and unique_embs.is_cuda
            and unique_embs.dtype in (torch.float32, torch.float16)
            and output_dtype in OUTPUT_TYPES
            and unique_embs.stride(1) == 1
            # A column slice can retain aligned strides but start partway
            # through the four-element vector loaded by the Dense kernels.
            and unique_embs.data_ptr() % (4 * unique_embs.element_size()) == 0
            and unique_embs.stride(0) % self._dims[0] == 0
        ):
            # TorchRec's dense forward kernels support aligned FP32/FP16
            # weights (pooled kernels also require D <= 2048). Other widths,
            # BF16 storage and fractional row strides retain EC/EBC below;
            # never pack an entire persistent matrix.
            values = self._dense_module(pooling_weights is not None).forward(
                unique_embs, indices, offsets, output_dtype, pooling_weights
            )
            if pooled:
                batch_size = (offsets.numel() - 1) // self._feature_num
                values = (
                    values.view(self._feature_num, batch_size, self._dims[0])
                    .transpose(0, 1)
                    .reshape(batch_size, self._feature_num * self._dims[0])
                )
            return values
        # EC/EBC receive rows via borrowed parameters. Keep the binding
        # private to this call, including on exceptions, without serializing
        # the Dense path or waiting for CUDA work to complete.
        with self._fallback_lock:
            return self._fallback(
                unique_embs, batch, indices, offsets, output_dtype, pooling_weights
            )

    def _fallback(
        self, unique_embs, batch, indices, offsets, output_dtype, pooling_weights
    ):
        pooled = self._pooling_mode != DynamicEmbPoolingMode.NONE
        module = self._module(pooling_weights is not None)
        # DynamicEmb accumulates pooling in fp32, independently of the stored
        # embedding and output dtypes. Native EmbeddingBag returns its weight
        # dtype and requires sample weights to have that same dtype. Promote
        # only this temporary embedding workspace; optimizer rows stay intact.
        if pooled:
            if pooling_weights is not None and pooling_weights.dtype != torch.float32:
                pooling_weights = pooling_weights.float()
            if unique_embs.dtype != torch.float32:
                if self._uniform and indices.numel() < unique_embs.size(0):
                    # Gather only requested rows before promoting to fp32 so
                    # large borrowed bf16/fp16 tables are never copied whole.
                    if indices.numel() == 0:
                        unique_embs = unique_embs.new_empty(
                            (0, self._dims[0]), dtype=torch.float32
                        )
                    else:
                        idx = (
                            indices
                            if indices.dtype == torch.int64
                            else indices.long()
                        )
                        unique_embs = (
                            unique_embs[:, : self._dims[0]]
                            .index_select(0, idx)
                            .float()
                        )
                        indices = torch.arange(
                            indices.numel(),
                            device=indices.device,
                            dtype=indices.dtype,
                        )
                else:
                    unique_embs = (
                        unique_embs[:, : self._dims[0]].float()
                        if self._uniform
                        else unique_embs.float()
                    )
        embeddings = module.embedding_bags if pooled else module.embeddings
        table_offsets = (
            [0, unique_embs.size(0)]
            if self._uniform
            else [0] + list(accumulate(batch.unique_sizes))
        )
        if self._uniform:
            count = indices.numel()
            lengths = offsets[1:] - offsets[:-1] if pooled else offsets[-1:]
            # This synthetic feature already has its JT representation. Pass
            # the public cache so native lookup does not split it or reconstruct
            # offsets with another GPU scan/cat (pooling uses our input offsets).
            jt = JaggedTensor(
                values=indices,
                lengths=lengths,
                offsets=offsets if pooled else None,
                weights=pooling_weights,
            )
            # These lengths are known on the host; supplying KJT metadata
            # avoids a device-to-host length reduction in native to_dict().
            features = KeyedJaggedTensor(
                keys=self._feature_names,
                values=indices,
                offsets=offsets if pooled else None,
                lengths=lengths,
                weights=pooling_weights,
                stride=offsets.numel() - 1 if pooled else 1,
                length_per_key=[count],
                offset_per_key=[0, count],
                jt_dict={self._feature_names[0]: jt},
            )
        else:
            starts = torch.tensor(table_offsets[:-1], device=unique_embs.device)
            indices = indices - starts[batch.unique_table_ids[indices]]
            features = KeyedJaggedTensor(
                keys=self._feature_names,
                values=indices,
                offsets=offsets,
                weights=pooling_weights,
            )
        placeholders = [
            (embedding.weight.data, embedding.num_embeddings)
            for embedding in embeddings.values()
        ]
        try:
            for t, (embedding, dim) in enumerate(zip(embeddings.values(), self._dims)):
                # Native embedding/embedding_bag accept strided weights. In mixed-D
                # groups each row occupies max_D elements, with padding after dim.
                weight = unique_embs[table_offsets[t] : table_offsets[t + 1], :dim]
                # The cached parameters are frozen and outside the model tree.
                # Rebind their data rather than allocating/registering a Parameter
                # for every batch; DynamicEmb's custom backward owns all updates.
                embedding.weight.data = weight
                embedding.num_embeddings = weight.size(0)
            result = module(features)
            if pooled:
                values = result.values()
                if self._uniform:
                    batch_size = (offsets.numel() - 1) // self._feature_num
                    values = (
                        values.view(self._feature_num, batch_size, self._dims[0])
                        .transpose(0, 1)
                        .reshape(batch_size, self._feature_num * self._dims[0])
                    )
                return values.to(output_dtype)
            return result[self._feature_names[0]].values().to(output_dtype)
        finally:
            # The table owns persistent weights. Do not retain a whole batch
            # workspace in the cached TorchRec module after lookup.
            for embedding, (weight, size) in zip(embeddings.values(), placeholders):
                embedding.weight.data = weight
                embedding.num_embeddings = size
