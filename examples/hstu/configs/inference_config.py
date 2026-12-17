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
import os
from dataclasses import dataclass
from enum import Enum, unique
from typing import List, Optional

import torch

from .hstu_config import (
    HOPPER_ATTENTION_QUANT_MODES,
    HSTUPreprocessingConfig,
    HSTUProjectionPrecision,
    PositionEncodingConfig,
)


@unique
class EmbeddingBackend(Enum):
    """
    Enum class representing different embedding backends (for inference).

    Attributes:
      TORCHREC: Represents the TorchRec backend.
      DYNAMICEMB: Represents the DynamicEmb backend.
      NVEMB: Represents the NV-Embeddings backend.
    """

    TORCHREC = "TorchRec"
    DYNAMICEMB = "DynamicEmb"
    NVEMB = "NVEmb"


@dataclass
class InferenceEmbeddingConfig:
    """
    Configuration for inference embeddings with dynamic option.
    Args:
        feature_names (List[str]): The name of the features in this embedding.
        table_name (str): The name of the table.
        vocab_size (int): The size of the vocabulary.
        dim (int): The dimension size of the embeddings.
        use_dynamicemb (bool): The option for dynamic embedding.
    """

    feature_names: List[str]
    table_name: str
    vocab_size: int
    dim: int
    use_dynamicemb: bool


@dataclass
class InferenceHSTUConfig:
    """
    InferenceHSTUConfig is a configuration data class for the inference HSTU model.

    Args:
        hidden_size (int): The hidden states dimension size.
        num_layers (int): Number of attention layers.
        num_heads (int): Number of attention heads.
        head_dim (int): Number of key-value channels (per attention head).
        max_batch_size (int): The maximum batch size for the inference input.
        max_seq_len (int): The upper bound of sequence length for each sequence in the inference batch.
        layernorm_epsilon (float): Epsilon value for normalization.
        bf16 (bool): Whether to inference in bfloat16.
        fp16 (bool): Whether to inference in float16.

        learnable_input_layernorm (bool): Whether to have input layernorm weights.
        residual (bool): Whether to add residual connection.
        is_causal (bool):Whether the attention is causal.
        target_group_size (int):  The size of the sub-candidate group where causal attention is applied only within a sub-group (usually in the case of ranking).
        position_encoding_config (PositionEncodingConfig, optional): Position embedding config.
        hstu_preprocessing_config (HSTUPreprocessingConfig, optional): HSTU preprocessing config.
        contextual_max_seqlen (int): The (maximum) length of contextual features.
        embedding_backend (EmbeddingBackend, optional): Embedding backend to use.
        backbone (str): Dense inference backbone, either hstu or transformer.
        up_projection_precision (str, optional): Use "fp8" for the HSTU UVQK projection or None for the model dtype.
        down_projection_precision (str, optional): Use "fp8" for the HSTU output projection or None for the model dtype.
        projection_scaling (str): Named scaling recipe for enabled HSTU projections.
        attention_quant_mode (int): Native Hopper FBGEMM mode for uncached HSTU attention, or -1.
        transformer_ffn_dim (int, optional): Transformer feed-forward width; defaults to four times hidden_size.
        transformer_fp8_linear (bool): Run the Transformer projections as FP8 DeepGEMM GEMMs; needs bf16 and cannot be exported.
        transformer_attention (str): Transformer attention, sdpa (padded reference) or fa4 (FlashAttention 4; needs bf16 or fp16 and cannot be exported).
    """

    hidden_size: int
    num_layers: int
    num_heads: int
    head_dim: int
    max_batch_size: int
    max_seq_len: int
    layernorm_epsilon: float = 1e-5
    bf16: bool = True
    fp16: bool = False

    learnable_input_layernorm: bool = True
    residual: bool = True
    is_causal: bool = True
    target_group_size: int = 1
    position_encoding_config: Optional[PositionEncodingConfig] = None
    hstu_preprocessing_config: Optional[HSTUPreprocessingConfig] = None
    contextual_max_seqlen: int = 0
    scaling_seqlen: int = -1
    embedding_backend: Optional[EmbeddingBackend] = None
    export_mode: bool = False
    # The dense backbone. The class keeps its HSTU name for existing callers.
    backbone: str = "hstu"
    transformer_ffn_dim: Optional[int] = None
    transformer_fp8_linear: bool = False
    transformer_attention: str = "sdpa"
    up_projection_precision: HSTUProjectionPrecision = None
    down_projection_precision: HSTUProjectionPrecision = None
    projection_scaling: str = "per-tensor"
    attention_quant_mode: int = -1

    def __post_init__(self):
        assert self.is_causal
        assert self.target_group_size == 1
        if self.backbone not in ("hstu", "transformer"):
            raise ValueError(f"Unknown inference backbone: {self.backbone}")
        # FBGEMM checks the ID only after the input was converted to FP8.
        if (
            type(self.attention_quant_mode) is not int
            or self.attention_quant_mode not in HOPPER_ATTENTION_QUANT_MODES
        ):
            raise ValueError(
                "Hopper attention quantization mode must be an integer from -1 to 5"
            )
        projection_precisions = [
            precision
            for precision in (
                self.up_projection_precision,
                self.down_projection_precision,
            )
            if precision is not None
        ]
        if projection_precisions:
            from ops.pt_ops.te_addmm import get_projection_recipe

            for precision in projection_precisions:
                get_projection_recipe(precision, self.projection_scaling)
        if (projection_precisions or self.attention_quant_mode != -1) and (
            self.backbone != "hstu" or not self.bf16 or self.export_mode
        ):
            raise ValueError(
                "HSTU FP8 requires the BF16 HSTU backbone in PyTorch inference"
            )
        if self.transformer_fp8_linear and self.backbone != "transformer":
            raise ValueError("transformer_fp8_linear requires the transformer backbone")
        if self.transformer_fp8_linear and not self.bf16:
            raise ValueError("transformer_fp8_linear requires bf16")
        if self.transformer_attention not in ("sdpa", "fa4"):
            raise ValueError(
                f"Unknown transformer attention: {self.transformer_attention}"
            )
        if self.transformer_attention != "sdpa" and self.backbone != "transformer":
            raise ValueError("transformer_attention requires the transformer backbone")
        if self.transformer_attention == "fa4" and not (self.bf16 or self.fp16):
            raise ValueError("FA4 attention requires bf16 or fp16")
        if self.export_mode and (
            self.transformer_fp8_linear or self.transformer_attention == "fa4"
        ):
            raise ValueError("FP8 projections and FA4 attention cannot be exported")
        if self.transformer_ffn_dim is not None and self.transformer_ffn_dim <= 0:
            raise ValueError("transformer_ffn_dim must be positive")
        if self.backbone == "transformer":
            for name in (
                "hidden_size",
                "num_heads",
                "head_dim",
                "num_layers",
                "max_batch_size",
                "max_seq_len",
            ):
                if getattr(self, name) <= 0:
                    raise ValueError(f"{name} must be positive")


def get_inference_hstu_config(
    hidden_size: int,
    num_layers: int,
    num_attention_heads: int,
    head_dim: int,
    max_batch_size: int,
    max_seq_len: int,
    norm_epsilon=1e-5,
    dtype: torch.dtype = torch.bfloat16,
    learnable_input_layernorm: bool = True,
    residual: bool = True,
    is_causal: bool = True,
    target_group_size: int = 1,
    position_encoding_config: Optional[PositionEncodingConfig] = None,
    contextual_max_seqlen: int = 0,
    scaling_seqlen: int = -1,
    embedding_backend=None,
    export_mode: Optional[bool] = None,
    backbone: str = "hstu",
    transformer_ffn_dim: Optional[int] = None,
    hstu_preprocessing_config: Optional[HSTUPreprocessingConfig] = None,
    transformer_fp8_linear: bool = False,
    transformer_attention: str = "sdpa",
    up_projection_precision: HSTUProjectionPrecision = None,
    down_projection_precision: HSTUProjectionPrecision = None,
    projection_scaling: str = "per-tensor",
    attention_quant_mode: int = -1,
) -> InferenceHSTUConfig:
    """
    Create the HSTU configuration.

    Args:
        hidden_size (int): The hidden dimension size.
        num_layers (int): Number of attention layers.
        num_attention_heads (int): Number of attention heads.
        head_dim (int): Number of key-value channels (per attention head).
        max_batch_size (int): The maximum batch size for the inference input.
        max_seq_len (int): The upper bound of sequence length for each sequence in the inference batch.
        norm_epsilon (float, optional): Epsilon value for normalization. Defaults to 1e-5.
        dtype (torch.dtype): Data type (e.g., torch.float16).
        learnable_input_layernorm (bool, optional): Whether to have input layernorm weights. Defaults to True.
        residual (bool, optional): Whether to add residual connection. Defaults to True.
        is_causal (bool, optional): Whether the attention is causal. Defaults to False.
        target_group_size (int, optional): The size of the sub-candidate group where causal attention is applied only within a sub-group (usually in the case of ranking). Defaults to 1.
        position_encoding_config (Optional[PositionEncodingConfig], optional): Position embedding config. Defaults to None.
        contextual_max_seqlen (int, optional): The (maximum) length of contextual features.
        backbone (str, optional): Dense inference backbone, hstu or transformer. Defaults to hstu.
        up_projection_precision (str, optional): Use "fp8" for the HSTU UVQK projection or None for the model dtype.
        down_projection_precision (str, optional): Use "fp8" for the HSTU output projection or None for the model dtype.
        projection_scaling (str, optional): Named scaling recipe for enabled HSTU projections.
        attention_quant_mode (int, optional): Native Hopper FBGEMM mode for uncached HSTU attention, or -1.
        transformer_ffn_dim (Optional[int], optional): Transformer feed-forward width. Defaults to four times hidden_size.
        hstu_preprocessing_config (Optional[HSTUPreprocessingConfig], optional): HSTU preprocessing config. Defaults to None.
        transformer_fp8_linear (bool, optional): Run the Transformer projections as FP8 DeepGEMM GEMMs; needs bf16 and cannot be exported. Defaults to False.
        transformer_attention (str, optional): Transformer attention, sdpa (padded reference) or fa4 (FlashAttention 4; needs bf16 or fp16 and cannot be exported). Defaults to sdpa.
    Returns:
        HSTUConfig: The HSTU configuration object.
    """
    is_bf16 = dtype == torch.bfloat16
    is_fp16 = dtype == torch.float16
    if export_mode is None:
        export_mode = os.getenv("HSTU_INFERENCE_EXPORT_MODE", "0").lower() in (
            "1",
            "true",
            "yes",
            "on",
        )
    return InferenceHSTUConfig(  # type: ignore
        hidden_size=hidden_size,
        num_layers=num_layers,
        num_heads=num_attention_heads,
        head_dim=head_dim,
        max_batch_size=max_batch_size,
        max_seq_len=max_seq_len,
        layernorm_epsilon=norm_epsilon,
        bf16=is_bf16,
        fp16=is_fp16,
        learnable_input_layernorm=learnable_input_layernorm,
        residual=residual,
        is_causal=is_causal,
        target_group_size=target_group_size,
        position_encoding_config=position_encoding_config,
        contextual_max_seqlen=contextual_max_seqlen,
        scaling_seqlen=scaling_seqlen,
        embedding_backend=embedding_backend,
        export_mode=export_mode,
        backbone=backbone,
        transformer_ffn_dim=transformer_ffn_dim,
        hstu_preprocessing_config=hstu_preprocessing_config,
        transformer_fp8_linear=transformer_fp8_linear,
        transformer_attention=transformer_attention,
        up_projection_precision=up_projection_precision,
        down_projection_precision=down_projection_precision,
        projection_scaling=projection_scaling,
        attention_quant_mode=attention_quant_mode,
    )
