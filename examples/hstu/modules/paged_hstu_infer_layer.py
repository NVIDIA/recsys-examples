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
# isort: off
import paged_kvcache_ops  # noqa: F401
import commons.ops.cuda_ops.fake_paged_kvcache_ops  # noqa: F401

# isort: on
import torch
import torch.nn.functional as F
from configs import InferenceHSTUConfig
from hstu import hstu_attn_varlen_func
from modules.hstu_attention import prepare_fp8_attention_metadata_cc90
from modules.jagged_data import JaggedData
from ops.pt_ops.fp8_projection import (
    allocate_fp8_activation,
    rowwise_fp8_projection,
    validate_fp8_projection_shape,
)
from ops.pt_ops.torch_addmm import torch_addmm_silu_fwd
from ops.triton_ops.triton_addmm import triton_addmm_silu_fwd
from ops.triton_ops.triton_fp8_weight import triton_quantize_fp8_weight
from ops.triton_ops.triton_layer_norm import triton_weighted_layer_norm_fwd
from ops.triton_ops.triton_norm_mul_dropout import triton_layer_norm_mul_dropout_fwd
from recsys_kvcache_manager.host_kvstorage_manager import HostKVBackend

from .debug.debug_paged_hstu_layer import dump, dump_paged_hstu_forward_naive


def _select_addmm_silu_impl(sm: int):
    if sm == 8:
        return triton_addmm_silu_fwd
    if sm in (9, 10, 12):
        return torch_addmm_silu_fwd
    raise ValueError(f"Unsupported SM major version: {sm}")


def _prepare_projection_weight(linear, fp8):
    """Keep only the layout consumed by this projection."""
    weight = linear.weight.T
    if fp8:
        validate_fp8_projection_shape(weight)
        return None, triton_quantize_fp8_weight(weight)
    return weight.contiguous(), None


@torch.inference_mode()
def _refresh_after_load(layer, incompatible_keys):
    # A parent can load a checkpoint *after* graph capture. Update all
    # derived tensors in place so replay keeps the same device addresses.
    for linear, transposed, quantized in (
        (layer._linear_uvqk, layer._linear_uvqk_weight, layer._uvqk_fp8),
        (layer._linear_proj, layer._linear_proj_weight, layer._proj_fp8),
    ):
        if quantized is None:
            transposed.copy_(linear.weight.T)
        else:
            values, scales = triton_quantize_fp8_weight(linear.weight.T)
            quantized[0].copy_(values)
            quantized[1].copy_(scales)


class PagedHSTUInferLayer(torch.nn.Module):
    """
    x = ln(x)
    u,v,q,k = silu(linear_bias(x))
    attn_output = hstu_attn_varlen_func(q,k,v,offsets,max_seqlen)
    normed_out = ln_mul_dropout(attn_output)
    out = linear_residual(normed_out)

    One basic unit of PagedHSTUBlock. Input and output are all JaggedData.
    """

    def __init__(
        self,
        config: InferenceHSTUConfig,
        layer_idx: int,
    ):
        super().__init__()
        self.layer_idx = layer_idx
        self._embedding_dim: int = config.hidden_size
        # per head dim;
        self._linear_dim_per_head: int = config.head_dim
        self._attention_dim_per_head: int = config.head_dim

        self._num_heads: int = config.num_heads

        self._eps = config.layernorm_epsilon
        self._is_causal = config.is_causal
        self._target_group_size = config.target_group_size
        self._alpha = 1.0 / (self._attention_dim_per_head**0.5)
        self._residual = config.residual

        self._split_arg_list = [
            self._linear_dim_per_head * self._num_heads,
            self._linear_dim_per_head * self._num_heads,
            self._attention_dim_per_head * self._num_heads,
            self._attention_dim_per_head * self._num_heads,
        ]
        self._max_seqlen = config.max_seq_len
        self._export_mode = self._resolve_export_mode(config)
        self._attention_quant_mode = config.attention_quant_mode
        self._up_projection_fp8 = config.up_projection_precision == "fp8"
        self._down_projection_fp8 = config.down_projection_precision == "fp8"

        dtype = (
            torch.bfloat16
            if config.bf16
            else torch.float16
            if config.fp16
            else torch.float32
        )
        device = torch.cuda.current_device()
        sm = torch.cuda.get_device_capability(device)[0]
        if (self._up_projection_fp8 or self._down_projection_fp8) and sm != 9:
            raise ValueError("HSTU FP8 projections require CUDA compute capability 9.x")
        if self._attention_quant_mode != -1 and sm != 9:
            raise ValueError(
                "FP8 HSTU attention inference only supported for Hopper for now"
            )
        if self._attention_quant_mode != -1 and config.head_dim not in (64, 128, 256):
            raise ValueError(
                "[FBGEMM]: Hopper FP8 HSTU attention requires head_dim 64, 128, or 256"
            )
        # linear_uvqk
        self._linear_uvqk = torch.nn.Linear(
            self._embedding_dim,
            (self._linear_dim_per_head * 2 + self._attention_dim_per_head * 2)
            * self._num_heads,
            bias=True,
            dtype=dtype,
            device=device,
        )
        for param in self._linear_uvqk.parameters():
            param.requires_grad = False
            param.copy_(torch.empty_like(param).uniform_(-0.5, 0.5))

        # input norm
        if config.learnable_input_layernorm:
            self._input_layernorm_weight = torch.nn.Parameter(
                torch.ones(self._embedding_dim, dtype=dtype, device=device),
                requires_grad=False,
            )
            self._input_layernorm_bias = torch.nn.Parameter(
                torch.zeros(self._embedding_dim, dtype=dtype, device=device),
                requires_grad=False,
            )
        else:
            self._input_layernorm_weight = None
            self._input_layernorm_bias = None

        # output norm
        self._output_layernorm_weight = torch.nn.Parameter(
            torch.ones(
                self._num_heads * self._linear_dim_per_head, dtype=dtype, device=device
            ),
            requires_grad=False,
        )
        self._output_layernorm_bias = torch.nn.Parameter(
            torch.zeros(
                self._num_heads * self._linear_dim_per_head, dtype=dtype, device=device
            ),
            requires_grad=False,
        )

        # linear_proj
        self._linear_proj = torch.nn.Linear(
            self._linear_dim_per_head * self._num_heads,
            self._embedding_dim,
            bias=False,
            dtype=dtype,
            device=device,
        )

        for param in self._linear_proj.parameters():
            param.requires_grad = False
            param.copy_(torch.randn_like(param))

        # Plain attributes stay out of state_dict and keep Module.bfloat16()
        # from casting the E4M3 weights and FP32 scales.
        self._linear_uvqk_weight, self._uvqk_fp8 = _prepare_projection_weight(
            self._linear_uvqk, self._up_projection_fp8
        )
        self._linear_proj_weight, self._proj_fp8 = _prepare_projection_weight(
            self._linear_proj, self._down_projection_fp8
        )
        self.register_load_state_dict_post_hook(_refresh_after_load)

        # output buffer
        max_num_tokens = config.max_batch_size * config.max_seq_len
        self.output_buffer_ = torch.empty(
            (max_num_tokens, config.hidden_size),
            dtype=dtype,
            device=device,
            requires_grad=False,
        )
        self.uvqk_buffer_ = torch.empty(
            (
                max_num_tokens,
                (self._linear_dim_per_head * 2 + self._attention_dim_per_head * 2)
                * self._num_heads,
            ),
            dtype=dtype,
            device=device,
            requires_grad=False,
        )

        self.addmm_silu_impl = _select_addmm_silu_impl(sm)

    @staticmethod
    def _resolve_export_mode(config: InferenceHSTUConfig) -> bool:
        return getattr(config, "export_mode", False)

    def _metadata_batch_view(self, tensor, batch_size: int, is_offsets: bool = False):
        if self._export_mode:
            return tensor
        return tensor[: batch_size + 1] if is_offsets else tensor[:batch_size]

    def _input_norm(self, x, *, fused):
        if not fused and not self._up_projection_fp8:
            normed = F.layer_norm(
                x,
                normalized_shape=[self._embedding_dim],
                weight=self._input_layernorm_weight,
                bias=self._input_layernorm_bias,
                eps=self._eps,
            )
            return normed, None

        quantized = allocate_fp8_activation(x) if self._up_projection_fp8 else None
        fp8_output, fp8_scale = quantized or (None, None)
        normed, _, _, _, _ = triton_weighted_layer_norm_fwd(
            x=x,
            weight=self._input_layernorm_weight,
            bias=self._input_layernorm_bias,
            eps=self._eps,
            fp8_output=fp8_output,
            fp8_scale=fp8_scale,
        )
        return normed, quantized

    def uvqk_addmm_impl(self, input_data, num_tokens, quantized_input=None, out=None):
        if self._up_projection_fp8:
            output_data = rowwise_fp8_projection(
                input_data,
                self._linear_uvqk.weight.T,
                self._linear_uvqk.bias,
                quantized_input=quantized_input,
                quantized_weight=self._uvqk_fp8,
            )
            if out is not None:
                return torch.ops.aten.silu.out(output_data, out=out)
            silu_output_data = F.silu(output_data, inplace=True)
        elif not self._export_mode and num_tokens >= 2048:  # fusion impl
            _, silu_output_data = self.addmm_silu_impl(
                x=input_data,
                w=self._linear_uvqk_weight,  # transposed
                y=self._linear_uvqk.bias,
                silu=True,
            )
        else:  # non fusion impl
            silu_output_data = self._linear_uvqk(input_data)
            F.silu(silu_output_data, inplace=True)

        return silu_output_data

    def uvqk_addmm_inplace_impl(
        self, input_data, silu_output_data, num_tokens, quantized_input=None
    ):
        if self._up_projection_fp8:
            self.uvqk_addmm_impl(
                input_data, num_tokens, quantized_input, out=silu_output_data
            )
        elif num_tokens >= 1024:  # fusion impl
            self.addmm_silu_impl(
                x=input_data,
                w=self._linear_uvqk_weight,  # transposed
                y=self._linear_uvqk.bias,
                silu=True,
                keep_unfused_out=False,
                silu_out=silu_output_data,
            )
        else:  # non fusion impl
            torch.addmm(
                self._linear_uvqk.bias,
                input_data,
                self._linear_uvqk_weight,
                out=silu_output_data,
            )
            F.silu(silu_output_data, inplace=True)

    def proj_addmm_impl(self, input_data, residual, num_tokens, quantized_input=None):
        if self._down_projection_fp8:
            output_data = rowwise_fp8_projection(
                input_data,
                self._linear_proj.weight.T,
                residual,
                quantized_input=quantized_input,
                quantized_weight=self._proj_fp8,
            )
        elif not self._export_mode and num_tokens >= 2048:  # fusion impl
            output_data, _ = self.addmm_silu_impl(
                x=input_data,
                w=self._linear_proj_weight,  # transposed
                y=residual,
                silu=False,
            )
        else:  # non fusion impl
            output_data = self._linear_proj(input_data)
            torch.add(output_data, residual, out=output_data)

            # output_data = torch.addmm(residual, input_data, self._linear_proj_weight)

        return output_data

    def proj_addmm_inplace_impl(
        self, input_data, residual, output_data, num_tokens, quantized_input=None
    ):
        if self._down_projection_fp8:
            output_data.copy_(
                self.proj_addmm_impl(input_data, residual, num_tokens, quantized_input)
            )
        elif num_tokens >= 1024:  # fusion impl
            self.addmm_silu_impl(
                x=input_data,
                w=self._linear_proj_weight,  # transposed
                y=residual,
                silu=False,
                out=output_data,
            )
        else:  # non fusion impl
            torch.add(self._linear_proj(input_data), residual, out=output_data)

            # output_data = torch.addmm(residual, input_data, self._linear_proj_weight)

        return output_data

    def norm_mul_impl(self, jagged_attn_output, user, enable_fusion):
        quantized = (
            allocate_fp8_activation(jagged_attn_output)
            if self._down_projection_fp8
            else None
        )
        if not self._export_mode and (enable_fusion or quantized is not None):
            fp8_output, fp8_scale = quantized or (None, None)
            parallel_input, _, _, _, _, _ = triton_layer_norm_mul_dropout_fwd(
                x=jagged_attn_output,
                u=user,
                weight=self._output_layernorm_weight,
                bias=self._output_layernorm_bias,
                eps=self._eps,
                dropout_ratio=0.0,
                training=False,
                fp8_output=fp8_output,
                fp8_scale=fp8_scale,
            )
        else:  # non fusion impl
            parallel_input = user * F.layer_norm(
                jagged_attn_output,
                normalized_shape=[self._num_heads * self._linear_dim_per_head],
                weight=self._output_layernorm_weight,
                bias=self._output_layernorm_bias,
                eps=self._eps,
            )

        return parallel_input, quantized

    def _fp8_attention(
        self, query, key, value, jd, batch_size, max_seqlen, scaling_seqlen
    ):
        if torch.cuda.is_current_stream_capturing():
            raise ValueError(
                "FP8 HSTU attention requires inference without CUDA graphs"
            )
        offsets, _, num_targets = prepare_fp8_attention_metadata_cc90(
            self._attention_quant_mode,
            jd.seqlen_offsets[: batch_size + 1],
            None,
            jd.num_candidates[:batch_size],
        )
        with torch.cuda.device(query.device):
            return hstu_attn_varlen_func(
                q=query,
                k=key,
                v=value,
                cu_seqlens_q=offsets,
                cu_seqlens_k=offsets,
                seqused_q=None,
                seqused_k=None,
                max_seqlen_q=max_seqlen,
                max_seqlen_k=max_seqlen,
                scaling_seqlen=scaling_seqlen,
                num_contexts=None,
                num_targets=num_targets,
                target_group_size=1,
                window_size=(-1, 0),
                alpha=self._alpha,
                quant_mode=self._attention_quant_mode,
                kv_cache=None,
            )

    def hstu_attn_export_impl(
        self,
        query,
        key,
        value,
        jd: JaggedData,
        kv_cache_metadata,
        kv_cache_table,
        batch_size: int,
    ):
        sm_major_version = torch.cuda.get_device_properties(0).major
        if sm_major_version not in (8, 12):
            raise RuntimeError(
                "Export-mode paged-KV HSTU attention currently supports sm80 and sm120 GPUs only."
            )
        jagged_attn_output, _ = torch.ops.fbgemm.hstu_varlen_fwd_80(
            query,
            key,
            value,
            self._metadata_batch_view(jd.seqlen_offsets, batch_size, is_offsets=True),
            self._metadata_batch_view(
                kv_cache_metadata.kv_seqlen_offsets, batch_size, is_offsets=True
            ),
            None,
            None,  # seqused_q, seqused_k
            jd.max_seqlen,
            jd.max_seqlen,
            jd.scaling_seqlen,
            None,  # num_contexts
            self._metadata_batch_view(jd.num_candidates, batch_size),
            self._target_group_size,
            -1,
            0,
            self._alpha,
            None,
            None,  # rab, func
            kv_cache_table,
            kv_cache_metadata.kv_indptr,
            kv_cache_metadata.kv_indices,
            kv_cache_metadata.kv_last_page_len,
        )
        return jagged_attn_output

    def layer_output(num_tokens):
        return self.output_buffer_[:num_tokens, ...]

    def load_variable(
        self,
    ):
        pass

    @dump("forward_naive", dump_paged_hstu_forward_naive)
    @torch.inference_mode()
    def forward_naive(
        self,
        batch_size: int,
        num_tokens: int,
        layer_input: torch.Tensor,
        jd: JaggedData,
        kv_cache_metadata,
    ) -> JaggedData:
        if self._attention_quant_mode != -1 and kv_cache_metadata is not None:
            raise ValueError(
                "[FBGEMM]: HSTU attention does not yet support FP8 KV-cache"
            )
        if self._up_projection_fp8 or self._down_projection_fp8:
            layer_input = layer_input[:num_tokens]
        normed_input, quantized = self._input_norm(layer_input, fused=False)
        mixed_uvqk = self.uvqk_addmm_impl(normed_input, num_tokens, quantized)
        (user, value, query, key) = torch.split(
            mixed_uvqk,
            self._split_arg_list,
            dim=-1,
        )

        value = value.view(-1, self._num_heads, self._linear_dim_per_head)
        query = query.view(-1, self._num_heads, self._attention_dim_per_head)
        key = key.view(-1, self._num_heads, self._attention_dim_per_head)

        if self._export_mode:
            if kv_cache_metadata is None:
                raise RuntimeError("kv_cache_metadata must not be None in export mode")

        if kv_cache_metadata is not None:
            kv_cache_table = kv_cache_metadata.kv_cache_table[self.layer_idx]
            kv_cache_table = torch.ops.paged_kvcache_ops.append_kvcache(
                key,
                value,
                kv_cache_metadata.batch_indices,
                kv_cache_metadata.position,
                self._metadata_batch_view(
                    jd.num_candidates_offsets, batch_size, is_offsets=True
                ),
                kv_cache_metadata.new_history_nnz_cuda,
                0,  # max_nnz, 0 means use nnz_cuda
                kv_cache_table,
                kv_cache_metadata.kv_indices,
                kv_cache_metadata.kv_indptr,
                kv_cache_metadata.kv_last_page_len,
                0,  # NHD layout
            )

            if not self._export_mode and kv_cache_metadata.kv_onload_handle is not None:
                handle = kv_cache_metadata.kv_onload_handle
                if handle.backend == HostKVBackend.FLEXKV:
                    if handle.is_layerwise:
                        handle.wait_layer(self.layer_idx)
                else:
                    handle.stream_wait_layer(self.layer_idx)
            if self._export_mode:
                jagged_attn_output = self.hstu_attn_export_impl(
                    query,
                    key,
                    value,
                    jd,
                    kv_cache_metadata,
                    kv_cache_table,
                    batch_size,
                )
            else:
                jagged_attn_output = hstu_attn_varlen_func(
                    query,
                    key,
                    value,
                    jd.seqlen_offsets[: batch_size + 1],
                    kv_cache_metadata.kv_seqlen_offsets[: batch_size + 1],
                    None,
                    None,  # seqused_q, seqused_k
                    jd.max_seqlen,
                    jd.max_seqlen,
                    jd.scaling_seqlen,
                    None,  # num_contexts
                    jd.num_candidates[:batch_size],
                    self._target_group_size,
                    (-1, 0),
                    self._alpha,
                    None,
                    None,  # rab, func
                    kv_cache_table,
                    kv_cache_metadata.kv_indptr,
                    kv_cache_metadata.kv_indices,
                    kv_cache_metadata.kv_last_page_len,
                )
        elif self._attention_quant_mode != -1 and num_tokens:
            jagged_attn_output = self._fp8_attention(
                query, key, value, jd, batch_size, jd.max_seqlen, jd.scaling_seqlen
            )
        else:
            jagged_attn_output = hstu_attn_varlen_func(
                query,
                key,
                value,
                jd.seqlen_offsets[: batch_size + 1],
                jd.seqlen_offsets[: batch_size + 1],
                None,
                None,  # seqused_q, seqused_k
                jd.max_seqlen,
                jd.max_seqlen,
                jd.scaling_seqlen,
                None,  # num_contexts
                jd.num_candidates[:batch_size],
                target_group_size=1,
                window_size=(-1, 0),
                alpha=self._alpha,
            )

        jagged_attn_output = jagged_attn_output.view(
            -1, self._num_heads * self._linear_dim_per_head
        )

        parallel_input, quantized = self.norm_mul_impl(
            jagged_attn_output, user, num_tokens >= 2048
        )

        if self._residual or self._down_projection_fp8:
            layer_output = self.proj_addmm_impl(
                parallel_input,
                layer_input if self._residual else None,
                num_tokens,
                quantized,
            )
        else:
            layer_output = self._linear_proj(parallel_input)
        return layer_output

    @torch.inference_mode()
    def forward_input(
        self,
        batch_size: int,
        num_tokens: int,
        input_buffer: torch.Tensor,
        jd: JaggedData,
        kv_cache_metadata,
    ) -> JaggedData:
        if self._attention_quant_mode != -1 and kv_cache_metadata is not None:
            raise ValueError("FP8 HSTU attention requires inference without a KV cache")
        input_tensor = input_buffer[:num_tokens, ...]
        normed_input, quantized = self._input_norm(input_tensor, fused=True)
        self.uvqk_addmm_inplace_impl(
            normed_input, self.uvqk_buffer_[:num_tokens, ...], num_tokens, quantized
        )
        (user, value, query, key) = torch.split(
            self.uvqk_buffer_[:num_tokens, ...],
            self._split_arg_list,
            dim=-1,
        )

        value = value.view(-1, self._num_heads, self._linear_dim_per_head)
        key = key.view(-1, self._num_heads, self._attention_dim_per_head)

        if self._export_mode:
            if kv_cache_metadata is None:
                raise RuntimeError("kv_cache_metadata must not be None in export mode")

        if kv_cache_metadata is not None:
            kv_cache_table = kv_cache_metadata.kv_cache_table[self.layer_idx]
            kv_cache_metadata.kv_cache_table[
                self.layer_idx
            ] = torch.ops.paged_kvcache_ops.append_kvcache(
                key,
                value,
                kv_cache_metadata.batch_indices,
                kv_cache_metadata.position,
                jd.num_candidates_offsets[: batch_size + 1],
                kv_cache_metadata.new_history_nnz_cuda,
                kv_cache_metadata.new_history_nnz,
                kv_cache_table,
                kv_cache_metadata.kv_indices,
                kv_cache_metadata.kv_indptr,
                kv_cache_metadata.kv_last_page_len,
                0,  # NHD layout
            )

        return self.uvqk_buffer_[:num_tokens, ...]

    @torch.inference_mode()
    def forward_output(
        self,
        batch_size: int,
        num_tokens: int,
        input_buffer: torch.Tensor,
        jd: JaggedData,
        kv_cache_metadata,
    ) -> JaggedData:
        (user, value, query, key) = torch.split(
            self.uvqk_buffer_[:num_tokens, ...],
            self._split_arg_list,
            dim=-1,
        )

        value = value.view(-1, self._num_heads, self._linear_dim_per_head)
        query = query.view(-1, self._num_heads, self._attention_dim_per_head)
        key = key.view(-1, self._num_heads, self._attention_dim_per_head)

        if self._export_mode:
            if kv_cache_metadata is None:
                raise RuntimeError("kv_cache_metadata must not be None in export mode")

        use_kvcache = True if self._export_mode else kv_cache_metadata is not None
        kv_cache_table = (
            kv_cache_metadata.kv_cache_table[self.layer_idx] if use_kvcache else None
        )
        if self._attention_quant_mode != -1 and use_kvcache:
            raise ValueError("HSTU attention does not yet support FP8 KV-cache")
        if self._attention_quant_mode != -1 and num_tokens:
            jagged_attn_output = self._fp8_attention(
                query, key, value, jd, batch_size, self._max_seqlen, self._max_seqlen
            )
        else:
            jagged_attn_output = hstu_attn_varlen_func(
                query,
                key,
                value,
                jd.seqlen_offsets[: batch_size + 1],
                kv_cache_metadata.kv_seqlen_offsets[: batch_size + 1]
                if use_kvcache
                else jd.seqlen_offsets[: batch_size + 1],
                None,
                None,  # seqused_q, seqused_k
                self._max_seqlen,
                self._max_seqlen,
                self._max_seqlen,  # scaling_seqlen
                None,  # num_contexts
                jd.num_candidates[:batch_size],
                target_group_size=1,
                window_size=(-1, 0),
                alpha=self._alpha,
                kv_cache=kv_cache_table,
                page_offsets=kv_cache_metadata.kv_indptr if use_kvcache else None,
                page_ids=kv_cache_metadata.kv_indices if use_kvcache else None,
                last_page_lens=kv_cache_metadata.kv_last_page_len
                if use_kvcache
                else None,
            )

        jagged_attn_output = jagged_attn_output.view(
            -1, self._num_heads * self._linear_dim_per_head
        )
        parallel_input, quantized = self.norm_mul_impl(jagged_attn_output, user, True)

        if self._residual or self._down_projection_fp8:
            self.proj_addmm_inplace_impl(
                parallel_input,
                input_buffer[:num_tokens, ...] if self._residual else None,
                self.output_buffer_[:num_tokens, ...],
                num_tokens,
                quantized,
            )
        else:
            self.output_buffer_[:num_tokens, ...] = self._linear_proj(parallel_input)

        return self.output_buffer_[:num_tokens, ...]
