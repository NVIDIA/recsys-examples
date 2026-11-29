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
import warnings
from dataclasses import dataclass
from enum import Enum, unique
from typing import Literal, Optional

import torch

try:
    from megatron.core import parallel_state
    from megatron.core.transformer import TransformerConfig
except:
    parallel_state = None

    class TransformerConfig:  # type: ignore
        pass


HSTUProjectionPrecision = Literal["fp8"] | None


def validate_hopper_attention_quant_mode(quant_mode: int) -> None:
    """Reject IDs that the Hopper wrapper would silently run unquantized."""
    if type(quant_mode) is not int or not -1 <= quant_mode <= 5:
        raise ValueError(
            "Hopper attention quantization mode must be an integer from -1 to 5"
        )


def validate_hstu_precision(
    up_projection_precision: HSTUProjectionPrecision,
    down_projection_precision: HSTUProjectionPrecision,
    attention_quant_mode: int,
) -> None:
    """Validate HSTU precision settings before selecting kernels."""
    for precision in (up_projection_precision, down_projection_precision):
        if precision not in (None, "fp8"):
            raise ValueError(f"Unsupported HSTU projection precision: {precision!r}")
    validate_hopper_attention_quant_mode(attention_quant_mode)


@unique
class HSTULayerType(Enum):
    """
    Enum class representing different HSTU layer types.

    Attributes:
      FUSED: Represents the fused type. The fused layer is scheduleable and pipelineable. Does not support TP. This will be deprecated in the future.
      NATIVE: Represents the non-fused type. Support TP.
      DEBUG: Represents the debug type. This does not support TP and is used for debugging.
    """

    FUSED = "FUSED"
    NATIVE = "NATIVE"
    DEBUG = "DEBUG"


@unique
class KernelBackend(Enum):
    """
    Enum class representing different kernel backends.

    Attributes:
      TRITON: Represents the TRITON backend.
      PYTORCH: Represents the PYTORCH backend.
      CUTLASS: Represents the CUTLASS backend.
    """

    TRITON = "TRITON"
    PYTORCH = "PYTORCH"
    CUTLASS = "CUTLASS"


@dataclass
class PositionEncodingConfig:
    """
    Configuration data class for position encoding settings.

    Args:
      num_position_buckets: The number of buckets used for position encoding.
      num_time_buckets: The number of buckets used for time encoding.
      use_time_encoding: A boolean flag indicating whether time encoding should be used.
      static_max_seq_len: The static maximum length of sequence.

    """

    num_position_buckets: int
    num_time_buckets: int
    use_time_encoding: bool
    static_max_seq_len: Optional[int] = None


@dataclass
class HSTUPreprocessingConfig:
    item_embedding_dim: int
    contextual_embedding_dim: int


@dataclass
class HSTUConfig(TransformerConfig):
    """
    HSTUConfig is a configuration data class for the HSTU model, inheriting from TransformerConfig.

    Args:
      hstu_preprocessing_config (HSTUPreprocessingConfig): HSTU preprocessing config. Defaults to None.
      position_encoding_config (PositionEncodingConfig): Position embedding config. Defaults to None.
      is_causal (bool): Indicates if the model is causal. Defaults to True.
      enable_relative_attention_bias (bool): Flag to enable relative attention bias. Defaults to False.
      kernel_backend (KernelBackend): Backend for kernel operations. Defaults to KernelBackend.CUTLASS.
      target_group_size (int): The size of the sub-candidate group where causal attention is applied only within a sub-group (usually in the case of ranking). Defaults to 1.
      learnable_input_layernorm (bool): Flag to enable learnable input layernorm. Defaults to True.
      residual (bool): Flag to enable residual connection. Defaults to True.
      async_wgrad (bool): Flag to enable async wgrad. Defaults to False.
      async_wgrad_stream (torch.cuda.Stream): Stream for async wgrad. Defaults to None.
      async_wgrad_event (torch.cuda.Event): Event for async wgrad. Defaults to None.
      recompute_input_layernorm (bool): Flag to enable recompute input layernorm. Defaults to False.
      recompute_input_silu (bool): Flag to enable recompute input silu. Defaults to False.
      attention_quant_mode (int): Native Hopper FBGEMM mode, or -1 for unquantized attention.
      up_projection_precision (str, optional): Use "fp8" for the UVQK projection or None for the model dtype.
      down_projection_precision (str, optional): Use "fp8" for the output projection or None for the model dtype.
      linear_fp8_scaling (str): Scaling for FP8 projections, "per-tensor" or "rowwise".
      linear_fp8_backward (bool): Use FP8 gradients for enabled per-tensor FP8 projections.
    """

    hstu_preprocessing_config: Optional[HSTUPreprocessingConfig] = None
    position_encoding_config: Optional[PositionEncodingConfig] = None
    is_causal: bool = True
    enable_relative_attention_bias: bool = False

    kernel_backend: KernelBackend = KernelBackend.CUTLASS
    hstu_layer_type: HSTULayerType = HSTULayerType.FUSED  # DEBUG|NATIVE|FUSED

    target_group_size: int = 1
    learnable_input_layernorm: bool = True
    learnable_output_layernorm: bool = True
    # whether to add residual connection
    residual: bool = True
    # whether to use async wgrad
    async_wgrad: bool = False
    async_wgrad_stream: Optional[torch.cuda.Stream] = None
    async_wgrad_event: Optional[torch.cuda.Event] = None
    # whether to recompute input layernorm
    recompute_input_layernorm: bool = False
    recompute_input_silu: bool = False
    # whether is the inference mode
    is_inference: bool = False
    add_uvqk_bias: bool = True
    fuse_norm_mul_dropout: bool = True
    scaling_seqlen: int = -1
    disable_contextual_mask: bool = False
    attention_quant_mode: int = -1
    up_projection_precision: HSTUProjectionPrecision = None
    down_projection_precision: HSTUProjectionPrecision = None
    linear_fp8_scaling: str = "per-tensor"
    linear_fp8_backward: bool = False

    def __post_init__(self):
        super().__post_init__()
        validate_hstu_precision(
            self.up_projection_precision,
            self.down_projection_precision,
            self.attention_quant_mode,
        )
        if (
            self.up_projection_precision == "fp8"
            or self.down_projection_precision == "fp8"
            or self.attention_quant_mode != -1
        ) and (self.hstu_layer_type != HSTULayerType.FUSED or not self.bf16):
            raise ValueError("HSTU FP8 requires the BF16 fused layer (TP=1)")


def get_hstu_config(
    hidden_size,
    kv_channels,
    num_attention_heads,
    num_layers,
    dtype,
    hstu_preprocessing_config: Optional[HSTUPreprocessingConfig] = None,
    position_encoding_config: Optional[PositionEncodingConfig] = None,
    hidden_dropout=0.2,
    norm_epsilon=1e-5,
    is_causal: bool = True,
    kernel_backend: KernelBackend = KernelBackend.CUTLASS,
    target_group_size: int = 1,
    hstu_layer_type: HSTULayerType = HSTULayerType.FUSED,
    sequence_parallel: bool = False,
    learnable_input_layernorm: bool = True,
    learnable_output_layernorm: bool = True,
    residual: bool = True,
    async_wgrad: bool = False,
    recompute_input_layernorm: bool = False,
    recompute_input_silu: bool = False,
    is_inference: bool = False,
    add_uvqk_bias: bool = True,
    fuse_norm_mul_dropout: bool = True,
    scaling_seqlen: int = -1,
    disable_contextual_mask: bool = False,
    attention_quant_mode: int = -1,
    up_projection_precision: HSTUProjectionPrecision = None,
    down_projection_precision: HSTUProjectionPrecision = None,
    linear_fp8_scaling: str = "per-tensor",
    linear_fp8_backward: bool = False,
) -> HSTUConfig:
    """
    Create the HSTU configuration.

    Args:
        hidden_size (int): The hidden dimension size. (TransformerConfig)
        kv_channels (int): Number of key-value channels (per attention head). (TransformerConfig)
        num_attention_heads (int): Number of attention heads. (TransformerConfig)
        num_layers (int): Number of attention layers. (TransformerConfig)
        dtype (torch.dtype): Data type (e.g., torch.float16).
        hstu_preprocessing_config (Optional[HSTUPreprocessingConfig], optional): HSTU preprocessing config. Defaults to None.
        position_encoding_config (Optional[PositionEncodingConfig], optional): Position embedding config. Defaults to None.
        hidden_dropout (float, optional): Dropout rate for hidden layers. Defaults to 0.2.
        norm_epsilon (float, optional): Epsilon value for normalization. Defaults to 1e-5.
        is_causal (bool, optional): Whether the attention is causal. Defaults to False.
        kernel_backend (KernelBackend, optional): Backend for kernel operations. Defaults to KernelBackend.CUTLASS.
        target_group_size (int, optional): The size of the sub-candidate group where causal attention is applied only within a sub-group (usually in the case of ranking). Defaults to 1.
        hstu_layer_type (HSTULayerType, optional): The type of HSTU layer. Defaults to HSTULayerType.FUSED.
        learnable_input_layernorm (bool, optional): Whether to use learnable input layernorm. Defaults to True.
        residual (bool, optional): Whether to add residual connection. Defaults to True.
        async_wgrad (bool, optional): Whether to use async wgrad. Defaults to False.
        recompute_input_layernorm (bool, optional): Whether to recompute input layernorm. Defaults to False.
        recompute_input_silu (bool, optional): Whether to recompute input silu. Defaults to False.
        is_inference (bool, optional): Whether is the inference mode
        attention_quant_mode (int, optional): Native Hopper FBGEMM mode, or -1 for unquantized attention.
        up_projection_precision (str, optional): Use "fp8" for the UVQK projection or None for the model dtype.
        down_projection_precision (str, optional): Use "fp8" for the output projection or None for the model dtype.
        linear_fp8_scaling (str, optional): Scaling for FP8 projections, "per-tensor" or "rowwise".
        linear_fp8_backward (bool, optional): Use FP8 gradients for enabled per-tensor FP8 projections.
    Returns:
        HSTUConfig: The HSTU configuration object.
    """
    is_bf16 = dtype == torch.bfloat16
    is_fp16 = dtype == torch.float16
    if async_wgrad:
        async_wgrad_stream = torch.cuda.Stream()
        async_wgrad_event = torch.cuda.Event(enable_timing=False)
    else:
        async_wgrad_stream = None
        async_wgrad_event = None
    tp_size = (
        parallel_state.get_tensor_model_parallel_world_size() if not is_inference else 1
    )
    if tp_size == 1:
        warnings.warn("TP size is 1, setting sequence parallel to False")
        sequence_parallel = False
    return HSTUConfig(  # type: ignore
        hstu_preprocessing_config=hstu_preprocessing_config,
        position_encoding_config=position_encoding_config,
        hidden_size=hidden_size,
        kv_channels=kv_channels,
        num_attention_heads=num_attention_heads,
        hidden_dropout=hidden_dropout,
        layernorm_epsilon=norm_epsilon,
        num_layers=num_layers,
        bf16=is_bf16,
        tensor_model_parallel_size=tp_size if not is_inference else 1,
        pipeline_model_parallel_size=parallel_state.get_pipeline_model_parallel_world_size()
        if not is_inference
        else 1,
        context_parallel_size=parallel_state.get_pipeline_model_parallel_world_size()
        if not is_inference
        else 1,
        sequence_parallel=sequence_parallel,
        fp16=is_fp16,
        is_causal=is_causal,
        kernel_backend=kernel_backend,
        target_group_size=target_group_size,
        hstu_layer_type=hstu_layer_type,
        learnable_input_layernorm=learnable_input_layernorm,
        learnable_output_layernorm=learnable_output_layernorm,
        residual=residual,
        async_wgrad=async_wgrad,
        async_wgrad_stream=async_wgrad_stream,
        async_wgrad_event=async_wgrad_event,
        recompute_input_layernorm=recompute_input_layernorm,
        recompute_input_silu=recompute_input_silu,
        add_uvqk_bias=add_uvqk_bias,
        is_inference=is_inference,
        fuse_norm_mul_dropout=fuse_norm_mul_dropout,
        scaling_seqlen=scaling_seqlen,
        disable_contextual_mask=disable_contextual_mask,
        attention_quant_mode=attention_quant_mode,
        up_projection_precision=up_projection_precision,
        down_projection_precision=down_projection_precision,
        linear_fp8_scaling=linear_fp8_scaling,
        linear_fp8_backward=linear_fp8_backward,
    )
