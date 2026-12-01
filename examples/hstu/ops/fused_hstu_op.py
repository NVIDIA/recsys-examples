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

from collections import OrderedDict
from typing import Optional

import hstu
import hstu.hstu_ops_gpu  # noqa: F401 – registers fake impls for torch.export
import nvtx
import torch
import torch.nn.functional as F
from commons.utils.clear_tensor_data import clear_tensor_data
from configs import KernelBackend
from modules.hstu_attention import prepare_fp8_attention_metadata_cc90
from ops.pt_ops.te_addmm import RowwiseFP8Projection, TEProjection
from ops.pt_ops.torch_addmm import torch_addmm_silu_fwd
from ops.triton_ops.triton_addmm import triton_addmm_silu_bwd, triton_addmm_silu_fwd
from ops.triton_ops.triton_hstu_attention import (
    triton_hstu_attention_bwd,
    triton_hstu_attention_fwd,
)
from ops.triton_ops.triton_layer_norm import (
    triton_weighted_layer_norm_bwd,
    triton_weighted_layer_norm_fwd,
)
from ops.triton_ops.triton_norm_mul_dropout import (
    triton_layer_norm_mul_dropout_bwd,
    triton_layer_norm_mul_dropout_fwd,
)


def _get_addmm_silu_fwd_impl(device: torch.device):
    sm = torch.cuda.get_device_properties(device).major
    if sm == 8:
        return triton_addmm_silu_fwd
    if sm in (9, 10, 12):
        return torch_addmm_silu_fwd
    raise ValueError(f"Unsupported SM major version: {sm}")


def _import_sm100_hstu_ops():
    try:
        from fbgemm_gpu.experimental.hstu.hstu_blackwell import hstu_ops_gpu
    except ImportError:
        try:
            from hstu.hstu_blackwell import hstu_ops_gpu
        except ImportError:
            from hstu_blackwell import hstu_ops_gpu
    return hstu_ops_gpu


def _blackwell_num_contexts_or_none(
    num_contexts: Optional[int | torch.Tensor],
) -> None:
    if num_contexts is None:
        return None
    if isinstance(num_contexts, int):
        if num_contexts == 0:
            return None
        raise ValueError("Blackwell fused_hstu_op does not support contextual tokens")
    if torch.count_nonzero(num_contexts).item() == 0:
        return None
    raise ValueError("Blackwell fused_hstu_op does not support contextual tokens")


class FusedHSTULayerFunction(torch.autograd.Function):
    """
    This function has better precision performance than the native HSTULayer.

    y = layer_norm(input, input_norm_weight, input_norm_bias)
    y = linear_uvqk(y, linear_uvqk_weight, linear_uvqk_bias)
    y = silu(y)
    u,v,q,k = split(y)
    attn_out = hstu_attn(q,k,v)
    y = norm_mul_dropout(attn_out, u, output_norm_weight, output_norm_bias)
    y = linear_proj(y, linear_proj_weight) + x

    """

    @staticmethod
    def forward(
        ctx,
        input: torch.Tensor,  # [T, hidden_size]
        seqlen_offsets: torch.Tensor,  # [batchsize]
        max_seqlen: int,  # N
        scaling_seqlen: int,
        linear_uvqk_weight: torch.Tensor,
        linear_uvqk_bias: torch.Tensor,
        linear_proj_weight: torch.Tensor,
        num_heads: int,
        linear_dim_per_head: int,
        attention_dim_per_head: int,
        ln_eps: float,
        dropout_ratio: float,
        training: bool,
        # layer norm weight and bias
        input_norm_weight: Optional[torch.Tensor] = None,
        input_norm_bias: Optional[torch.Tensor] = None,
        output_norm_weight: Optional[torch.Tensor] = None,
        output_norm_bias: Optional[torch.Tensor] = None,
        # attn related
        attn_backend: KernelBackend = KernelBackend.CUTLASS,
        num_targets: Optional[torch.Tensor] = None,
        num_contextuals: int | Optional[torch.Tensor] = None,
        target_group_size: int = 1,
        alpha: float = 1.0,
        causal: bool = True,
        # dropout related
        seed: Optional[int] = None,
        # only for debug purpose!
        residual: bool = True,
        wgrad_stream: Optional[torch.cuda.Stream] = None,
        wgrad_event: Optional[torch.cuda.Event] = None,
        recompute_input_layernorm: bool = False,
        recompute_input_silu: bool = False,
        attention_quant_mode: int = -1,
        up_projection: TEProjection | RowwiseFP8Projection | None = None,
        down_projection: TEProjection | RowwiseFP8Projection | None = None,
        record_projection_backward: bool = False,
    ) -> torch.Tensor:
        """Forward pass of the fused HSTU layer.
        Args:
            input (torch.Tensor): Input tensor of shape [T, hidden_size]
            seqlen_offsets (torch.Tensor): Sequence length offsets tensor of shape [batchsize,]
            max_seqlen (int): Maximum sequence length.
            linear_uvqk_weight (torch.Tensor): Weight matrix for linear UVQK.
            linear_uvqk_bias (torch.Tensor): Bias vector for linear UVQK.
            linear_proj_weight (torch.Tensor): Weight matrix for final linear projection.
            num_heads (int): Number of attention heads.
            linear_dim_per_head (int): Linear dimension per head.
            attention_dim_per_head (int): Attention dimension per head.
            ln_eps (float): Layer norm epsilon
            dropout_ratio (float): Dropout probability
            training (bool): Whether in training mode
            input_norm_weight (Optional[torch.Tensor]): Input layer norm weight. Defaults to None.
            input_norm_bias (Optional[torch.Tensor]): Input layer norm bias. Defaults to None.
            output_norm_weight (Optional[torch.Tensor]): Output layer norm weight. Defaults to None.
            output_norm_bias (Optional[torch.Tensor]): Output layer norm bias. Defaults to None.
            attn_backend (KernelBackend): Attention kernel backend. KernelBackend.CUTLASS | KernelBackend.TRITON. Defaults to KernelBackend.CUTLASS.
            num_targets (Optional[torch.Tensor]): Number of targets. Defaults to None.
            num_contextuals (Union[int, Optional[torch.Tensor]]): Number of contextual tokens. Defaults to None.
            target_group_size (int): Target group size. Defaults to 1.
            alpha (float): Attention scaling factor. Defaults to 1.0.
            causal (bool): Whether to use causal attention. Defaults to True.
            seed (Optional[int]): Random seed for dropout(required by triton dropout). Defaults to None.
            residual (bool): Whether to use residual connection. Defaults to True.
            wgrad_stream (Optional[torch.cuda.Stream]): CUDA stream for weight gradient computation. Defaults to None.
            wgrad_event (Optional[torch.cuda.Event]): CUDA event for weight gradient computation. Defaults to None.
            recompute_input_layernorm (bool): Whether to recompute the input layer norm. Defaults to False.
            recompute_input_silu (bool): Whether to recompute the input silu. Defaults to False.
            attention_quant_mode (int): FBGEMM Hopper forward attention quantization mode, or -1 for unquantized forward.
            up_projection: Optional FP8 adapter for the UVQK projection.
            down_projection: Optional FP8 adapter for the output projection.
            record_projection_backward (bool): Save TE gradients when requested.
        Returns:
            torch.Tensor: Output tensor of shape [T, hidden_size]
        """
        ctx.attn_backend = attn_backend
        ctx.learnable_input_norm = input_norm_weight is not None
        ctx.learnable_output_norm = output_norm_weight is not None
        ctx.eps = ln_eps
        ctx.dropout_ratio = dropout_ratio
        ctx.num_heads = num_heads
        ctx.linear_dim_per_head = linear_dim_per_head
        ctx.attention_dim_per_head = attention_dim_per_head
        ctx.causal = causal
        ctx.scaling_seqlen = scaling_seqlen
        ctx.alpha = alpha
        ctx.training = training
        ctx.residual = residual
        ctx.wgrad_stream = wgrad_stream
        ctx.wgrad_event = wgrad_event
        ctx.recompute_input_silu = recompute_input_silu
        saved_tensor_map = OrderedDict()
        if attn_backend == KernelBackend.TRITON:
            if num_contextuals is None:
                num_contextuals = 0
            elif not isinstance(num_contextuals, int):
                num_contextuals = num_contextuals.view(-1)[0].item()
        assert input.dim() == 2, "input tensor must be 2D"
        assert linear_uvqk_bias.dim() == 1, "linear_uvqk_bias must be 1D"

        assert not ctx.learnable_input_norm or input_norm_bias is not None
        assert not ctx.learnable_output_norm or output_norm_bias is not None

        _split_arg_list = [
            linear_dim_per_head * num_heads,
            linear_dim_per_head * num_heads,
            attention_dim_per_head * num_heads,
            attention_dim_per_head * num_heads,
        ]
        ctx.split_arg_list = _split_arg_list
        addmm_silu_fwd = _get_addmm_silu_fwd_impl(input.device)
        num_tokens = input.size(0)

        def _projection_fwd(
            projection,
            name,
            x,
            w,
            y,
            silu,
            recompute_input=False,
            quantized_input=None,
        ):
            if projection is None:
                z, activation = addmm_silu_fwd(
                    x=x,
                    w=w,
                    y=y,
                    silu=silu,
                )
                gradient_graph = None
            else:
                if isinstance(projection, RowwiseFP8Projection):
                    z, gradient_graph = projection(
                        x, w, y, num_tokens=num_tokens, quantized_input=quantized_input
                    )
                else:
                    z, gradient_graph = projection(
                        x,
                        w,
                        y,
                        num_tokens=num_tokens,
                        record_backward=record_projection_backward,
                    )
                activation = F.silu(z) if silu else None
            if gradient_graph is None:
                if recompute_input:
                    clear_tensor_data(x, clear_storage=True)
                    x = None
                elif x.size(0) != num_tokens:
                    x = x[:num_tokens]
                gradient_graph = (None, x, w)
            for key, tensor in zip(("te_output", "input", "weight"), gradient_graph):
                saved_tensor_map[f"{name}_{key}"] = tensor
            return z, activation

        def _ln_linear_silu_fwd(
            input, ln_weight, ln_bias, linear_weight, linear_bias, ln_eps
        ):
            # 1. layer norm
            quantized_input = (
                up_projection.allocate_activation(input)
                if isinstance(up_projection, RowwiseFP8Projection)
                else None
            )
            fp8_output, fp8_scale = quantized_input or (None, None)
            (
                normed_input,
                input_mean,
                input_rstd,
                input_BLOCK_D,
                input_num_warps,
            ) = triton_weighted_layer_norm_fwd(
                x=input,
                weight=ln_weight,
                bias=ln_bias,
                eps=ln_eps,
                row_alignment=16 if isinstance(up_projection, TEProjection) else 1,
                fp8_output=fp8_output,
                fp8_scale=fp8_scale,
            )

            saved_tensor_map.update(
                {
                    "input": input,
                    "input_ln_weight": ln_weight,
                    "input_ln_bias": ln_bias,
                    "input_ln_mean": input_mean,
                    "input_ln_rstd": input_rstd,
                }
            )

            ctx.input_BLOCK_D = input_BLOCK_D
            ctx.input_num_warps = input_num_warps
            # 2. linear & silu
            # bias is 1D
            linear_uvqk, silu_linear_uvqk = _projection_fwd(
                up_projection,
                "linear_uvqk",
                normed_input,
                linear_weight,
                linear_bias,
                silu=True,
                recompute_input=recompute_input_layernorm,
                quantized_input=quantized_input,
            )
            saved_tensor_map.update(
                {
                    "silu_input": linear_uvqk,
                }
            )
            return silu_linear_uvqk

        def _hstu_attn_triton_fwd(
            N: int,
            scaling_seqlen: int,
            alpha: float,
            q: torch.Tensor,
            k: torch.Tensor,
            v: torch.Tensor,
            seq_offsets: torch.Tensor,
            num_targets: Optional[torch.Tensor],
            contextual_seq_len: int,
        ):
            saved_tensor_map.update(
                {
                    "q": q if not recompute_input_silu else None,
                    "k": k if not recompute_input_silu else None,
                    "v": v if not recompute_input_silu else None,
                    "seq_offsets": seq_offsets,
                    "num_contexts": None,
                    "num_targets": num_targets,
                }
            )

            ctx.has_multiple_targets = num_targets is not None
            ctx.N = N
            ctx.contextual_seq_len = contextual_seq_len

            jagged_attn_output = triton_hstu_attention_fwd(
                N=N,
                scaling_seqlen=scaling_seqlen,
                alpha=alpha,
                q=q,
                k=k,
                v=v,
                seq_offsets=seq_offsets,
                num_targets=num_targets,
                max_attn_len=0,
                contextual_seq_len=contextual_seq_len,
                sort_by_length_indices=None,
                enable_tma=False,
            ).reshape(-1, num_heads * attention_dim_per_head)
            return jagged_attn_output

        def _hstu_attn_cutlass_fwd(
            q,
            k,
            v,
            seq_offsets_q,
            max_seqlen_q,
            scaling_seqlen,
            num_contexts,
            num_targets,
            target_group_size,
            alpha,
        ):
            sm_major_version = torch.cuda.get_device_properties(q.device).major
            assert q.dim() == 3, "q shape should be (L, num_heads, head_dim)"
            assert k.dim() == 3, "k shape should be (L, num_heads, head_dim)"
            assert v.dim() == 3, "v shape should be (L, num_heads, hidden_dim)"
            seq_offsets_q = seq_offsets_q.to(torch.int32)
            num_contexts = (
                num_contexts.to(torch.int32) if num_contexts is not None else None
            )
            num_targets = (
                num_targets.to(torch.int32) if num_targets is not None else None
            )
            if sm_major_version in (8, 12):
                jagged_attn_output, _ = torch.ops.fbgemm.hstu_varlen_fwd_80(
                    q,
                    k,
                    v,
                    seq_offsets_q,
                    seq_offsets_q,
                    None,
                    None,  # seqused_q, seqused_k
                    max_seqlen_q,
                    max_seqlen_q,
                    scaling_seqlen,
                    num_contexts,
                    num_targets,
                    target_group_size,
                    -1,
                    0,
                    alpha,
                    None,
                    None,  # rab, func
                )
            elif (
                sm_major_version == 9
                and attention_quant_mode != -1
                and q.shape[0] > 0  # FP8 scaling needs a nonempty tensor.
            ):
                (
                    fp8_offsets,
                    fp8_contexts,
                    fp8_targets,
                ) = prepare_fp8_attention_metadata_cc90(
                    attention_quant_mode, seq_offsets_q, num_contexts, num_targets
                )
                with torch.cuda.device(q.device):
                    jagged_attn_output = hstu.hstu_attn_varlen_func(
                        q,
                        k,
                        v,
                        fp8_offsets,
                        fp8_offsets,
                        None,
                        None,
                        max_seqlen_q,
                        max_seqlen_q,
                        scaling_seqlen,
                        fp8_contexts,
                        fp8_targets,
                        target_group_size=target_group_size,
                        window_size=(-1, 0),
                        alpha=alpha,
                        quant_mode=attention_quant_mode,
                    )
            elif sm_major_version == 9:
                assert q.dtype in (
                    torch.bfloat16,
                    torch.float16,
                ), f"Hopper fwd expects bfloat16 or float16, got {q.dtype}"
                output_dtype = 0 if q.dtype == torch.bfloat16 else 1
                jagged_attn_output, _ = torch.ops.fbgemm.hstu_varlen_fwd_90(
                    q,
                    k,
                    v,
                    seq_offsets_q,
                    seq_offsets_q,
                    None,
                    None,  # seqused_q, seqused_k
                    max_seqlen_q,
                    max_seqlen_q,
                    scaling_seqlen,
                    num_contexts,
                    num_targets,
                    target_group_size,
                    -1,
                    0,
                    alpha,
                    None,
                    None,  # rab, func
                    -1,
                    output_dtype,  # quant_mode, output_dtype
                )
            elif sm_major_version == 10:
                assert q.dtype in (
                    torch.bfloat16,
                    torch.float16,
                ), f"Blackwell fwd expects bfloat16 or float16, got {q.dtype}"
                if q.shape[-1] not in (64, 128):
                    raise ValueError(
                        "Blackwell fwd only supports head_dim in (64, 128), "
                        f"got {q.shape[-1]}"
                    )
                num_contexts = _blackwell_num_contexts_or_none(num_contexts)
                jagged_attn_output = hstu.hstu_attn_varlen_func(
                    q,
                    k,
                    v,
                    seq_offsets_q,
                    seq_offsets_q,
                    None,
                    None,  # seqused_q, seqused_k
                    max_seqlen_q,
                    max_seqlen_q,
                    scaling_seqlen,
                    num_contexts,
                    num_targets,
                    target_group_size=target_group_size,
                    window_size=(-1, 0),
                    alpha=alpha,
                )
            else:
                raise ValueError(f"Unsupported SM major version: {sm_major_version}")
            # in case of padding
            P = jagged_attn_output[:, :, :linear_dim_per_head].reshape(
                -1, num_heads * linear_dim_per_head
            )
            saved_tensor_map.update(
                {
                    "q": q if not recompute_input_silu else None,
                    "k": k if not recompute_input_silu else None,
                    "v": v if not recompute_input_silu else None,
                    "seq_offsets_q": seq_offsets_q,
                    "num_contexts": num_contexts,
                    "num_targets": num_targets,
                }
            )
            del jagged_attn_output
            ctx.max_seqlen_q = max_seqlen_q
            ctx.target_group_size = target_group_size
            ctx.window_size_left = -1
            ctx.window_size_right = 0
            ctx.has_drab = False
            ctx.is_delta_q = False

            return P

        def _norm_mul_dropout_fwd(
            x: torch.Tensor,
            u: torch.Tensor,
            weight: torch.Tensor,
            bias: torch.Tensor,
            eps: float,
            dropout_ratio: float,
            training: bool,
            dropout_seed: Optional[int] = None,
            quantized_input: tuple[torch.Tensor, torch.Tensor] | None = None,
        ):
            fp8_output, fp8_scale = quantized_input or (None, None)
            (
                y,
                mean,
                rstd,
                BLOCK_D,
                num_warps,
                ret_seed,
            ) = triton_layer_norm_mul_dropout_fwd(
                x=x,
                u=u,
                weight=weight,
                bias=bias,
                eps=eps,
                dropout_ratio=dropout_ratio,
                training=training,
                concat_ux=False,
                seed=dropout_seed,
                row_alignment=16 if isinstance(down_projection, TEProjection) else 1,
                fp8_output=fp8_output,
                fp8_scale=fp8_scale,
            )

            ctx.dropout_seed = ret_seed
            ctx.output_BLOCK_D = BLOCK_D
            ctx.output_num_warps = num_warps
            saved_tensor_map.update(
                {
                    "out_ln_input": x,
                    "u": u if not recompute_input_silu else None,
                    "out_ln_weight": weight,
                    "out_ln_bias": bias,
                    "out_ln_mean": mean,
                    "out_ln_rstd": rstd,
                }
            )
            return y

        with nvtx.annotate("hstu ln+linear_bias+silu fwd", color="RED"):
            act_linear_uvqk = _ln_linear_silu_fwd(
                input=input,
                ln_weight=input_norm_weight,
                ln_bias=input_norm_bias,
                linear_weight=linear_uvqk_weight,
                linear_bias=linear_uvqk_bias,
                ln_eps=ln_eps,
            )
            tu, tv, tq, tk = torch.split(
                act_linear_uvqk,
                _split_arg_list,
                dim=-1,
            )
            tv = tv.view(-1, num_heads, linear_dim_per_head)
            tq = tq.view(-1, num_heads, attention_dim_per_head)
            tk = tk.view(-1, num_heads, attention_dim_per_head)

        with nvtx.annotate("hstu attn fwd", color="BLUE"):
            if ctx.attn_backend == KernelBackend.CUTLASS:
                # attn_output: [T, num_heads * attention_dim_per_head]
                attn_output = _hstu_attn_cutlass_fwd(
                    q=tq,
                    k=tk,
                    v=tv,
                    seq_offsets_q=seqlen_offsets,
                    max_seqlen_q=max_seqlen,
                    scaling_seqlen=scaling_seqlen,
                    num_contexts=num_contextuals,
                    num_targets=num_targets,
                    target_group_size=target_group_size,
                    alpha=ctx.alpha,
                )
            else:
                assert isinstance(
                    num_contextuals, int
                ), "num_contextuals must be an int when kernel backend is triton"
                assert (
                    target_group_size == 1
                ), "target_group_size must be 1 when kernel backend is triton"
                attn_output = _hstu_attn_triton_fwd(
                    N=max_seqlen,
                    scaling_seqlen=scaling_seqlen,
                    alpha=ctx.alpha,
                    q=tq,
                    k=tk,
                    v=tv,
                    seq_offsets=seqlen_offsets,
                    num_targets=num_targets,
                    contextual_seq_len=num_contextuals,
                )

        with nvtx.annotate("hstu norm mul dropout fwd", color="GREEN"):
            # dropout ratio and seed are set in ctx

            assert output_norm_weight is not None, "output_norm_weight must be provided"
            assert output_norm_bias is not None, "output_norm_bias must be provided"
            # register is in fp32
            down_quantized_input = (
                down_projection.allocate_activation(attn_output)
                if isinstance(down_projection, RowwiseFP8Projection)
                else None
            )
            y = _norm_mul_dropout_fwd(
                x=attn_output,
                u=tu,
                weight=output_norm_weight,
                bias=output_norm_bias,
                eps=ctx.eps,
                dropout_ratio=ctx.dropout_ratio,
                training=ctx.training,
                dropout_seed=seed,
                quantized_input=down_quantized_input,
            )
        if ctx.recompute_input_silu:
            clear_tensor_data(tu, tq, tk, tv)
            del tu, tq, tk, tv
        # if recompute is disabled, we cannot clear storage because saved u,q,k,v refers to the same storage
        clear_tensor_data(act_linear_uvqk, clear_storage=ctx.recompute_input_silu)
        del act_linear_uvqk
        with nvtx.annotate("hstu linear_residual fwd", color="YELLOW"):
            # Note that when residual is off, there might be slightly perf loss due to the tensor construction
            residual_tensor = torch.zeros_like(input) if not ctx.residual else input
            out, _ = _projection_fwd(
                down_projection,
                "linear_proj",
                y,
                linear_proj_weight,
                residual_tensor,
                silu=False,
                quantized_input=down_quantized_input,
            )
        ctx.save_for_backward(*saved_tensor_map.values())
        ctx.saved_tensor_name = list(saved_tensor_map.keys())
        return out

    @staticmethod
    def backward(
        ctx,
        grad_output,
    ) -> tuple[Optional[torch.Tensor], ...]:
        """Compute input and parameter gradients for the fused HSTU layer."""

        def _norm_mul_dropout_bwd(
            dy: torch.Tensor,
            x: torch.Tensor,
            u: torch.Tensor,
            weight: torch.Tensor,
            bias: torch.Tensor,
            mean: torch.Tensor,
            rstd: torch.Tensor,
            BLOCK_D: int,
            num_warps: int,
            eps: float,
            training: bool,
            dropout_ratio: float,
            seed: Optional[int] = None,
            wait_event: Optional[torch.cuda.Event] = None,
            du: Optional[torch.Tensor] = None,
        ):
            dx, du, dweight, dbias, _ = triton_layer_norm_mul_dropout_bwd(
                dy=dy,
                x=x,
                u=u,
                weight=weight,
                bias=bias,
                mean=mean,
                rstd=rstd,
                BLOCK_D=BLOCK_D,
                num_warps=num_warps,
                eps=eps,
                training=training,
                dropout_ratio=dropout_ratio,
                seed=seed,
                concat_ux=False,
                compute_y=False,
                wait_event=wait_event,
                du=du,
            )
            return dx, du, dweight, dbias

        def _hstu_attn_cutlass_bwd(
            dout: torch.Tensor,
            q: torch.Tensor,
            k: torch.Tensor,
            v: torch.Tensor,
            seq_offsets_q: torch.Tensor,
            max_seqlen_q: int,
            scaling_seqlen: int,
            num_contexts: Optional[torch.Tensor],  # b
            num_targets: Optional[torch.Tensor],  # b
            target_group_size: int,
            window_size_left: int,
            window_size_right: int,
            alpha: float,
            dq: Optional[torch.Tensor] = None,
            dk: Optional[torch.Tensor] = None,
            dv: Optional[torch.Tensor] = None,
        ):
            sm_major_version = torch.cuda.get_device_properties(q.device).major
            assert dout.dim() == 3
            if sm_major_version in (8, 12):
                dq, dk, dv, _ = torch.ops.fbgemm.hstu_varlen_bwd_80(
                    dout,
                    q,
                    k,
                    v,
                    seq_offsets_q,
                    seq_offsets_q,
                    None,
                    None,  # seqused_q, seqused_k
                    max_seqlen_q,
                    max_seqlen_q,
                    scaling_seqlen,
                    dq,
                    dk,
                    dv,
                    num_contexts,
                    num_targets,
                    target_group_size,
                    window_size_left,
                    window_size_right,
                    alpha,
                    None,
                    False,
                    None,
                    False,  # rab, has_drab, func, deterministic
                )
            elif sm_major_version == 9:
                assert dout.dtype in (
                    torch.bfloat16,
                    torch.float16,
                ), f"Hopper bwd expects bfloat16 or float16, got {dout.dtype}"
                output_dtype = 0 if dout.dtype == torch.bfloat16 else 1
                dq, dk, dv, _ = torch.ops.fbgemm.hstu_varlen_bwd_90(
                    dout,
                    None,  # dout_t
                    q,
                    None,  # q_t
                    k,
                    None,  # k_t
                    v,
                    seq_offsets_q,
                    seq_offsets_q,
                    None,
                    None,  # seqused_q, seqused_k
                    max_seqlen_q,
                    max_seqlen_q,
                    scaling_seqlen,
                    dq,
                    dk,
                    dv,
                    num_contexts,
                    num_targets,
                    target_group_size,
                    window_size_left,
                    window_size_right,
                    alpha,
                    quant_mode=-1,
                    output_dtype=output_dtype,
                )
            elif sm_major_version == 10:
                assert dout.dtype in (
                    torch.bfloat16,
                    torch.float16,
                ), f"Blackwell bwd expects bfloat16 or float16, got {dout.dtype}"
                num_contexts = _blackwell_num_contexts_or_none(num_contexts)
                if q.shape[-1] in (64, 128):
                    sm100_ops = _import_sm100_hstu_ops()
                    dq, dk, dv, _ = sm100_ops.hstu_varlen_bwd_100(
                        dout,
                        q,
                        k,
                        v,
                        seq_offsets_q,
                        seq_offsets_q,
                        max_seqlen_q,
                        max_seqlen_q,
                        dq,
                        dk,
                        dv,
                        num_contexts,
                        num_targets,
                        target_group_size,
                        window_size_left,
                        window_size_right,
                        alpha,
                        None,
                        False,
                        None,
                        False,  # rab, has_drab, func, deterministic
                    )
                else:
                    from ops.pt_ops.pt_hstu_attention import pytorch_hstu_mha

                    with torch.enable_grad():
                        q_ref = q.detach().requires_grad_(True)
                        k_ref = k.detach().requires_grad_(True)
                        v_ref = v.detach().requires_grad_(True)
                        ref_out = pytorch_hstu_mha(
                            max_seq_len=max_seqlen_q,
                            alpha=alpha,
                            q=q_ref,
                            k=k_ref,
                            v=v_ref,
                            seq_offsets=seq_offsets_q,
                            causal=ctx.causal,
                            dropout_pr=0.0,
                            training=True,
                            num_targets=num_targets,
                            num_contextuals=num_contexts,
                            target_group_size=target_group_size,
                            scaling_seqlen=scaling_seqlen,
                        )
                        grad_q, grad_k, grad_v = torch.autograd.grad(
                            ref_out, (q_ref, k_ref, v_ref), dout
                        )
                    if dq is None:
                        dq = grad_q
                    else:
                        dq.copy_(grad_q)
                    if dk is None:
                        dk = grad_k
                    else:
                        dk.copy_(grad_k)
                    if dv is None:
                        dv = grad_v
                    else:
                        dv.copy_(grad_v)
            else:
                raise ValueError(f"Unsupported SM major version: {sm_major_version}")

            return dq, dk, dv

        def _hstu_attn_triton_bwd(
            dout: torch.Tensor,
            q: torch.Tensor,
            k: torch.Tensor,
            v: torch.Tensor,
            seq_offsets: torch.Tensor,
            num_targets: Optional[torch.Tensor],
            N: int,
            scaling_seqlen: int,
            alpha: float,
            contextual_seq_len: int,
            dqkv: Optional[torch.Tensor] = None,
        ):
            dq = torch.empty_like(q)
            dk = torch.empty_like(k)
            dv = torch.empty_like(v)
            dq, dk, dv = triton_hstu_attention_bwd(
                dout=dout,
                q=q,
                k=k,
                v=v,
                dq=dq,
                dk=dk,
                dv=dv,
                seq_offsets=seq_offsets,
                num_targets=num_targets,
                N=N,
                scaling_seqlen=scaling_seqlen,
                alpha=alpha,
                max_attn_len=0,
                contextual_seq_len=contextual_seq_len,
                sort_by_length_indices=None,
                enable_tma=False,
            )
            return dq, dk, dv

        def _ln_linear_silu_bwd(
            grad_output,
            # ln
            input,
            ln_weight: Optional[torch.Tensor],
            ln_bias: Optional[torch.Tensor],
            learnable: bool,
            ln_mean,
            ln_rstd,
            ln_eps,
            BLOCK_D: int,
            num_warps: int,
            # linear
            linear_input,
            linear_weight,
            # silu
            silu_input,
            # grad residual out
            dx_residual: Optional[torch.Tensor] = None,
            wgrad_stream: Optional[torch.cuda.Stream] = None,
            wgrad_event: Optional[torch.cuda.Event] = None,
        ):
            assert (
                grad_output.dim() == 2
            ), "grad_output shape should be (T, num_heads * attention_dim_per_head)"
            # 1. silu + linear
            (
                grad_linear_input,
                grad_linear_weight,
                grad_lienar_bias,
            ) = triton_addmm_silu_bwd(
                x=linear_input,
                w=linear_weight,
                z=silu_input,
                grad_output=grad_output,
                is_y_1d=True,
                silu=True,
                wgrad_stream=wgrad_stream,
                wgrad_event=wgrad_event,
                projection_output=saved_tensor_map["linear_uvqk_te_output"],
            )
            # # 2. ln
            grad_input, grad_ln_weight, grad_ln_bias = triton_weighted_layer_norm_bwd(
                dy=grad_linear_input,
                x=input,
                weight=ln_weight,
                bias=ln_bias,
                mean=ln_mean,
                rstd=ln_rstd,
                learnable=learnable,
                eps=ln_eps,
                BLOCK_D=BLOCK_D,
                num_warps=num_warps,
                dx_accumulate=dx_residual,
                wait_event=wgrad_event,
            )
            return (
                grad_input,
                grad_ln_weight,
                grad_ln_bias,
                grad_linear_weight,
                grad_lienar_bias,
            )

        saved_tensor_name = ctx.saved_tensor_name
        saved_tensors = ctx.saved_tensors
        saved_tensor_map = OrderedDict(zip(saved_tensor_name, saved_tensors))
        duvqk = torch.empty_like(saved_tensor_map["silu_input"])
        pre_du, pre_dv, pre_dq, pre_dk = duvqk.split(ctx.split_arg_list, dim=-1)
        with nvtx.annotate("hstu linear_residual bwd", color="YELLOW"):
            (
                grad_output,
                grad_linear_proj_weight,
                grad_proj_residual,
            ) = triton_addmm_silu_bwd(
                x=saved_tensor_map["linear_proj_input"],
                w=saved_tensor_map["linear_proj_weight"],
                z=None,
                grad_output=grad_output,
                is_y_1d=False,
                wgrad_stream=ctx.wgrad_stream,
                wgrad_event=ctx.wgrad_event,
                projection_output=saved_tensor_map["linear_proj_te_output"],
            )
        if ctx.recompute_input_silu:
            silu_input = saved_tensor_map["silu_input"]
            merged_logit = torch.ops.aten.silu(silu_input)
            # split does nothing
            u, v, q, k = merged_logit.split(ctx.split_arg_list, dim=-1)
            saved_tensor_map["u"] = u
            saved_tensor_map["v"] = v.view(
                -1, ctx.num_heads, ctx.attention_dim_per_head
            )
            saved_tensor_map["q"] = q.view(
                -1, ctx.num_heads, ctx.attention_dim_per_head
            )
            saved_tensor_map["k"] = k.view(
                -1, ctx.num_heads, ctx.attention_dim_per_head
            )
        with nvtx.annotate("norm_mul_dropout bwd", color="GREEN"):
            (
                grad_output,
                grad_u,
                grad_out_ln_weight,
                grad_out_ln_bias,
            ) = _norm_mul_dropout_bwd(
                dy=grad_output,
                x=saved_tensor_map["out_ln_input"],
                u=saved_tensor_map["u"],
                weight=saved_tensor_map["out_ln_weight"],
                bias=saved_tensor_map["out_ln_bias"],
                mean=saved_tensor_map["out_ln_mean"],
                rstd=saved_tensor_map["out_ln_rstd"],
                BLOCK_D=ctx.output_BLOCK_D,
                num_warps=ctx.output_num_warps,
                eps=ctx.eps,
                training=ctx.training,
                dropout_ratio=ctx.dropout_ratio,
                seed=ctx.dropout_seed,
                wait_event=ctx.wgrad_event,
                du=pre_du,
            )
        with nvtx.annotate("hstu attn bwd", color="BLUE"):
            if ctx.attn_backend == KernelBackend.CUTLASS:
                grad_q, grad_k, grad_v = _hstu_attn_cutlass_bwd(
                    dout=grad_output.view(
                        -1, ctx.num_heads, ctx.attention_dim_per_head
                    ),
                    q=saved_tensor_map["q"],
                    k=saved_tensor_map["k"],
                    v=saved_tensor_map["v"],
                    seq_offsets_q=saved_tensor_map["seq_offsets_q"],
                    max_seqlen_q=ctx.max_seqlen_q,
                    scaling_seqlen=ctx.scaling_seqlen,
                    num_contexts=saved_tensor_map["num_contexts"],
                    num_targets=saved_tensor_map["num_targets"],
                    target_group_size=ctx.target_group_size,
                    window_size_left=ctx.window_size_left,
                    window_size_right=ctx.window_size_right,
                    alpha=ctx.alpha,
                    dq=pre_dq.view(-1, ctx.num_heads, ctx.attention_dim_per_head),
                    dk=pre_dk.view(-1, ctx.num_heads, ctx.attention_dim_per_head),
                    dv=pre_dv.view(-1, ctx.num_heads, ctx.attention_dim_per_head),
                )
                grad_output = duvqk
            else:
                grad_q, grad_k, grad_v = _hstu_attn_triton_bwd(
                    dout=grad_output.view(
                        -1, ctx.num_heads, ctx.attention_dim_per_head
                    ),
                    q=saved_tensor_map["q"],
                    k=saved_tensor_map["k"],
                    v=saved_tensor_map["v"],
                    seq_offsets=saved_tensor_map["seq_offsets"],
                    num_targets=saved_tensor_map["num_targets"],
                    N=ctx.N,  # => max_seqlen_q
                    scaling_seqlen=ctx.scaling_seqlen,
                    alpha=ctx.alpha,
                    contextual_seq_len=ctx.contextual_seq_len,
                )
                grad_q = grad_q.view(-1, ctx.num_heads * ctx.attention_dim_per_head)
                grad_k = grad_k.view(-1, ctx.num_heads * ctx.attention_dim_per_head)
                grad_v = grad_v.view(-1, ctx.num_heads * ctx.attention_dim_per_head)
                grad_u = grad_u.view(-1, ctx.num_heads * ctx.attention_dim_per_head)
                grad_output = torch.cat(
                    [grad_u, grad_v, grad_q, grad_k], dim=-1
                ).contiguous()

        with nvtx.annotate("ln_linear_silu bwd", color="RED"):
            if saved_tensor_map["linear_uvqk_input"] is None:
                (
                    normed_input,
                    _,
                    _,
                    _,
                    _,
                ) = triton_weighted_layer_norm_fwd(
                    x=saved_tensor_map["input"],
                    weight=saved_tensor_map["input_ln_weight"],
                    bias=saved_tensor_map["input_ln_bias"],
                    eps=ctx.eps,
                    mean=saved_tensor_map["input_ln_mean"],
                    rstd=saved_tensor_map["input_ln_rstd"],
                )
                saved_tensor_map["linear_uvqk_input"] = normed_input
            (
                grad_input,
                grad_input_ln_weight,
                grad_input_ln_bias,
                grad_linear_uqkv_weight,
                grad_linear_uqkv_bias,
            ) = _ln_linear_silu_bwd(
                grad_output=grad_output,
                input=saved_tensor_map["input"],
                ln_weight=saved_tensor_map["input_ln_weight"],  # Optional[torch.Tensor]
                ln_bias=saved_tensor_map["input_ln_bias"],  # Optional[torch.Tensor]
                learnable=ctx.learnable_input_norm,
                ln_mean=saved_tensor_map["input_ln_mean"],
                ln_rstd=saved_tensor_map["input_ln_rstd"],
                ln_eps=ctx.eps,
                BLOCK_D=ctx.input_BLOCK_D,
                num_warps=ctx.input_num_warps,
                linear_input=saved_tensor_map["linear_uvqk_input"],
                linear_weight=saved_tensor_map["linear_uvqk_weight"],
                silu_input=saved_tensor_map["silu_input"],
                dx_residual=grad_proj_residual if ctx.residual else None,
                wgrad_stream=ctx.wgrad_stream,
                wgrad_event=ctx.wgrad_event,
            )
        del saved_tensor_map

        return (
            grad_input,
            None,
            None,
            None,
            grad_linear_uqkv_weight,
            grad_linear_uqkv_bias,
            grad_linear_proj_weight,
            None,
            None,
            None,
            None,
            None,
            None,
            grad_input_ln_weight,
            grad_input_ln_bias,
            grad_out_ln_weight,
            grad_out_ln_bias,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
        )


def fused_hstu_op(
    input: torch.Tensor,  # [T, hidden_size]
    seqlen_offsets: torch.Tensor,  # [batchsize]
    max_seqlen: int,  # N
    scaling_seqlen: int,
    linear_uvqk_weight: torch.Tensor,
    linear_uvqk_bias: torch.Tensor,
    linear_proj_weight: torch.Tensor,
    num_heads: int,
    linear_dim_per_head: int,
    attention_dim_per_head: int,
    ln_eps: float,
    dropout_ratio: float,
    training: bool,
    # layer norm weight and bias
    input_norm_weight: Optional[torch.Tensor] = None,
    input_norm_bias: Optional[torch.Tensor] = None,
    output_norm_weight: Optional[torch.Tensor] = None,
    output_norm_bias: Optional[torch.Tensor] = None,
    # attn related
    attn_backend: KernelBackend = KernelBackend.CUTLASS,
    num_targets: Optional[torch.Tensor] = None,
    num_contextuals: int | Optional[torch.Tensor] = None,
    target_group_size: int = 1,
    alpha: float = 1.0,
    causal: bool = True,
    # dropout related
    seed: Optional[int] = None,
    # only for debug purpose!
    residual: bool = True,
    wgrad_stream: Optional[torch.cuda.Stream] = None,
    wgrad_event: Optional[torch.cuda.Event] = None,
    recompute_input_layernorm: bool = False,
    recompute_input_silu: bool = False,
    attention_quant_mode: int = -1,
    up_projection: TEProjection | RowwiseFP8Projection | None = None,
    down_projection: TEProjection | RowwiseFP8Projection | None = None,
):
    """Apply the fused HSTU layer with optional Hopper FP8 kernels."""
    if not (type(attention_quant_mode) is int and attention_quant_mode in range(-1, 6)):
        raise ValueError(
            "[FBGEMM:] Hopper attention quantization mode must be an integer from -1 to 5"
        )
    if (
        attention_quant_mode != -1
        or up_projection is not None
        or down_projection is not None
    ):
        if input.dtype != torch.bfloat16 or input.device.type != "cuda":
            raise ValueError("Quantized HSTU requires CUDA and BF16 base dtype")
        if (
            attention_quant_mode != -1
            and torch.cuda.get_device_capability(input.device)[0] != 9
        ):
            raise ValueError("FP8 HSTU attention requires Hopper for now")
    if attention_quant_mode != -1 and (
        attn_backend != KernelBackend.CUTLASS
        or linear_dim_per_head != attention_dim_per_head
        or attention_dim_per_head not in (64, 128, 256)
    ):
        raise ValueError(
            "FP8 requires CUTLASS attention and "
            "equal Q/K/V head dimensions of 64, 128, or 256"
        )
    for projection in (up_projection, down_projection):
        if projection is None:
            continue
        if projection.fp8_backward and wgrad_stream is not None:
            raise ValueError(
                "FP8 HSTU projection backward requires synchronous weight gradients"
            )
        projection.train(training)
    return FusedHSTULayerFunction.apply(
        input,
        seqlen_offsets,
        max_seqlen,
        scaling_seqlen,
        linear_uvqk_weight,
        linear_uvqk_bias,
        linear_proj_weight,
        num_heads,
        linear_dim_per_head,
        attention_dim_per_head,
        ln_eps,
        dropout_ratio,
        training,
        input_norm_weight,
        input_norm_bias,
        output_norm_weight,
        output_norm_bias,
        attn_backend,
        num_targets,
        num_contextuals,
        target_group_size,
        alpha,
        causal,
        seed,
        residual,
        wgrad_stream,
        wgrad_event,
        recompute_input_layernorm,
        recompute_input_silu,
        attention_quant_mode,
        up_projection,
        down_projection,
        torch.is_grad_enabled(),
    )
