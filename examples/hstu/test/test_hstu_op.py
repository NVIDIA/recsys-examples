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

import commons.utils.initialize as init
import fbgemm_gpu  # pylint: disable-unused-import
import pytest
import torch
from commons.ops.length_to_offsets import length_to_complete_offsets
from commons.utils.hstu_assert_close import assert_hstu_close
from configs import get_hstu_config
from configs.hstu_config import HSTULayerType, KernelBackend
from megatron.core.transformer.module import Float16Module
from modules.debug.debug_hstu_layer import HSTULayer
from modules.hstu_attention import create_hstu_attention
from modules.jagged_data import JaggedData
from ops.fused_hstu_op import fused_hstu_op


def generate_or_copy_parameters(
    embedding_dim: int,
    num_heads: int,
    hidden_dim_per_head: int,
    dtype: torch.dtype,
    device: torch.device,
    input_module: Optional[torch.nn.Module] = None,
    learnable_ln: bool = False,
):
    if input_module is None:
        linear_uvqk_weight = torch.nn.Parameter(
            torch.empty(
                (embedding_dim, hidden_dim_per_head * 4 * num_heads),
                dtype=dtype,
                device=device,
            )
        )
        torch.nn.init.xavier_uniform_(linear_uvqk_weight)
        linear_uvqk_bias = torch.nn.Parameter(
            torch.empty(
                (hidden_dim_per_head * 4 * num_heads,),
                dtype=dtype,
                device=device,
            ).uniform_(-0.01, 0.01)
        )
        linear_proj_weight = torch.nn.Parameter(
            torch.empty(
                (hidden_dim_per_head * num_heads, embedding_dim),
                dtype=dtype,
                device=device,
            ).uniform_(-0.1, 0.1)
        )
        torch.nn.init.xavier_uniform_(linear_proj_weight)
        if learnable_ln:
            input_norm_weight = torch.nn.Parameter(
                torch.empty(
                    (embedding_dim,),
                    dtype=dtype,
                    device=device,
                ).uniform_(-1, 1)
            )
            input_norm_bias = torch.nn.Parameter(
                torch.zeros(
                    (embedding_dim,),
                    dtype=dtype,
                    device=device,
                )
            ).uniform_(-0.01, 0.01)
            output_norm_weight = torch.nn.Parameter(
                torch.empty(
                    (embedding_dim,),
                    dtype=dtype,
                    device=device,
                ).uniform_(-1, 1)
            )
            output_norm_bias = torch.nn.Parameter(
                torch.zeros(
                    (embedding_dim,),
                    dtype=dtype,
                    device=device,
                ).uniform_(-0.01, 0.01)
            )
        else:
            input_norm_weight = None
            input_norm_bias = None
            # the output norm weight and bias are mandatory
            output_norm_weight = torch.ones(embedding_dim, device=device).to(dtype)
            output_norm_bias = torch.zeros(embedding_dim, device=device).to(dtype)

    else:
        with torch.no_grad():
            input_norm_weight = (
                torch.empty_like(input_module._input_layernorm_weight.data)
                .copy_(input_module._input_layernorm_weight.data)
                .to(dtype)
                .requires_grad_()
                if learnable_ln
                else None
            )
            input_norm_bias = (
                torch.empty_like(input_module._input_layernorm_bias.data)
                .copy_(input_module._input_layernorm_bias.data)
                .to(dtype)
                .requires_grad_()
                if learnable_ln
                else None
            )
            output_norm_weight = (
                torch.empty_like(input_module._output_layernorm_weight.data)
                .copy_(input_module._output_layernorm_weight.data)
                .to(dtype)
                .requires_grad_()
            )
            output_norm_bias = (
                torch.empty_like(input_module._output_layernorm_bias.data)
                .copy_(input_module._output_layernorm_bias.data)
                .to(dtype)
                .requires_grad_()
            )
            src_linear_uvqk_weight = input_module._linear_uvqk.weight.data
            input_size = src_linear_uvqk_weight.size(1)
            output_size = src_linear_uvqk_weight.size(0)
            linear_uvqk_weight = (
                torch.empty_like(src_linear_uvqk_weight)
                .copy_(src_linear_uvqk_weight)
                .reshape(num_heads, 4, -1, input_size)
                .transpose(0, 1)
                .reshape(output_size, input_size)
                .t()
                .to(dtype)
                .requires_grad_()
            )
            linear_uvqk_bias = (
                torch.empty_like(input_module._linear_uvqk.bias.data)
                .copy_(input_module._linear_uvqk.bias.data)
                .to(dtype)
                .requires_grad_()
            )
            linear_proj_weight = (
                torch.empty_like(input_module._linear_proj.weight.data)
                .copy_(input_module._linear_proj.weight.data)
                .t()
                .to(dtype)
                .requires_grad_()
            )
    return (
        input_norm_weight,
        input_norm_bias,
        output_norm_weight,
        output_norm_bias,
        linear_uvqk_weight,
        linear_uvqk_bias,
        linear_proj_weight,
    )


@pytest.mark.parametrize("heads", [8])
@pytest.mark.parametrize("hidden_dim", [128])
@pytest.mark.parametrize(
    "dtype",
    [
        torch.bfloat16,
        #    torch.float16
    ],
)
@pytest.mark.parametrize(
    "max_seqlen,max_num_candidates,max_num_contextuals,scaling_seqlen",
    [
        (1024, 128, 6, -1),
        (1024, 128, 6, 2048),
        (32, 0, 0, -1),
        (32, 0, 0, 1024),
        (1024, 128, 0, -1),
        (1024, 128, 0, 512),
    ],
)
@pytest.mark.parametrize("target_group_size", [2, 16, 256, 1])
@pytest.mark.parametrize("batchsize", [32])
@pytest.mark.parametrize(
    "is_causal,kernel_backend",
    [
        (True, KernelBackend.CUTLASS),
        (False, KernelBackend.CUTLASS),
    ],
)
@pytest.mark.parametrize("from_scratch", [True, False])
def test_hstu_attn(
    heads,
    hidden_dim,
    is_causal,
    dtype,
    max_seqlen,
    scaling_seqlen,
    max_num_candidates,
    max_num_contextuals,
    target_group_size,
    batchsize,
    kernel_backend,
    from_scratch,
):
    if kernel_backend == KernelBackend.TRITON and target_group_size > 1:
        pytest.skip("Triton is not supported when target_group_size > 1")
    if kernel_backend == KernelBackend.TRITON and max_num_contextuals > 0:
        pytest.skip("Triton is not supported when max_num_contextuals > 0")
    # TODO: uncomment this once cutlass supports causal attention
    if not is_causal and max_num_contextuals > 0:
        pytest.skip("Only causal attention is supported when max_num_contextuals > 0")

    init.initialize_distributed()
    init.set_random_seed(1234)
    device = torch.cuda.current_device()
    world_size = torch.distributed.get_world_size()
    if world_size > 1:
        return
    if not is_causal:
        max_num_candidates = 0

    ref_hstu_attn = create_hstu_attention(
        KernelBackend.PYTORCH,
        num_heads=heads,
        attention_dim=hidden_dim,
        linear_dim=hidden_dim,
        is_causal=is_causal,
    )
    hstu_attn = create_hstu_attention(
        kernel_backend,
        num_heads=heads,
        attention_dim=hidden_dim,
        linear_dim=hidden_dim,
        is_causal=is_causal,
    )
    linear_uvqk_weight = torch.nn.Parameter(
        torch.empty(
            (hidden_dim * heads, hidden_dim * 4 * heads),
            dtype=dtype,
            device=device,
        )
    )
    torch.nn.init.xavier_uniform_(linear_uvqk_weight)
    linear_uvqk_weight = torch.nn.functional.dropout(
        linear_uvqk_weight, p=0.8, training=True
    )
    linear_uvqk_bias = torch.nn.Parameter(
        torch.empty(
            (hidden_dim * 4 * heads,),
            dtype=dtype,
            device=device,
        ).uniform_(-0.01, 0.01)
    )

    def init_input(input):
        normad_input = torch.nn.functional.layer_norm(
            input, (hidden_dim * heads,), eps=1e-5
        )
        linear = normad_input.matmul(linear_uvqk_weight) + linear_uvqk_bias
        silu = torch.nn.functional.silu(linear)
        return silu

    def generate_input(from_scratch: bool = True):
        if from_scratch:
            input = (
                torch.empty(
                    (L, hidden_dim * heads),
                    dtype=dtype,
                    device=device,
                )
                .uniform_(-0.01, 0.01)
                .requires_grad_()
            )
            x = init_input(input)
            u, q, k, v = torch.split(
                x,
                [
                    hidden_dim * heads,
                    hidden_dim * heads,
                    hidden_dim * heads,
                    hidden_dim * heads,
                ],
                dim=-1,
            )
            q = q.detach().clone().requires_grad_()
            k = k.detach().clone().requires_grad_()
            v = v.detach().clone().requires_grad_()
        else:
            x = torch.empty(
                (L, heads, hidden_dim * 3),
                dtype=dtype,
                device=torch.device("cuda"),
            ).uniform_(-0.1, 0.1)

            q, k, v = torch.split(x, [hidden_dim, hidden_dim, hidden_dim], dim=-1)
            q = q.requires_grad_(True)
            k = k.requires_grad_(True)
            v = v.requires_grad_(True)

        return q, k, v

    if scaling_seqlen == -1:
        scaling_seqlen = max_seqlen
    for _ in range(100):
        lengths = torch.randint(
            1, max_seqlen + 1, (batchsize,), device=device, dtype=torch.int
        )
        seq_offsets = length_to_complete_offsets(lengths)
        L = int(seq_offsets[-1].item())
        if max_num_candidates == 0:
            num_candidates = None
        else:
            num_candidates = torch.randint(
                0, max_num_candidates + 1, (batchsize,), device=device
            )
            num_candidates = torch.clamp(
                num_candidates, max=lengths - 1, min=torch.zeros_like(num_candidates)
            )  # at least 1 history
        if max_num_contextuals == 0:
            num_contextuals = None
        else:
            num_contextuals = torch.randint(
                0, max_num_contextuals + 1, (batchsize,), device=device, dtype=torch.int
            )
            num_contextuals = torch.clamp(
                num_contextuals,
                max=lengths - 1 - num_candidates
                if num_candidates is not None
                else lengths - 1,
                min=torch.zeros_like(num_contextuals),
            )  # at least 1 history!!

        q, k, v = generate_input(from_scratch)
        q_fp32, k_fp32, v_fp32 = (
            q.detach().clone().float().requires_grad_(),
            k.detach().clone().float().requires_grad_(),
            v.detach().clone().float().requires_grad_(),
        )

        ref_out = ref_hstu_attn(
            q,
            k,
            v,
            seq_offsets,
            num_candidates=num_candidates,
            num_contextuals=num_contextuals,
            max_seqlen=max_seqlen,
            scaling_seqlen=scaling_seqlen,
            target_group_size=target_group_size,
        )
        ref_out_fp32 = ref_hstu_attn(
            q_fp32,
            k_fp32,
            v_fp32,
            seq_offsets,
            num_candidates=num_candidates,
            num_contextuals=num_contextuals,
            max_seqlen=max_seqlen,
            scaling_seqlen=scaling_seqlen,
            target_group_size=target_group_size,
        )
        dout = torch.randn_like(ref_out) * 0.01
        ref_out.backward(dout)
        ref_out_fp32.backward(dout.float())
        ref_dq = q.grad.clone()
        ref_dk = k.grad.clone()
        ref_dv = v.grad.clone()

        q = q.detach().clone().requires_grad_()
        k = k.detach().clone().requires_grad_()
        v = v.detach().clone().requires_grad_()
        dout = dout.detach().clone()
        out = hstu_attn(
            q,
            k,
            v,
            seq_offsets,
            num_candidates=num_candidates,
            num_contextuals=num_contextuals,
            max_seqlen=max_seqlen,
            scaling_seqlen=scaling_seqlen,
            target_group_size=target_group_size,
        )
        out.backward(dout)

        assert_hstu_close(out, ref_out, ref_out_fp32, fwd=True)
        assert_hstu_close(q.grad, ref_dq, q_fp32.grad, fwd=False)
        assert_hstu_close(k.grad, ref_dk, k_fp32.grad, fwd=False)
        assert_hstu_close(v.grad, ref_dv, v_fp32.grad, fwd=False)
    init.destroy_global_state()


@pytest.mark.parametrize(
    "dtype",
    [
        torch.bfloat16,
        #    torch.float16
    ],
)
@pytest.mark.parametrize("batchsize", [2])
@pytest.mark.parametrize("max_history_seqlen", [32, 200])
@pytest.mark.parametrize("max_num_targets", [4, 0])
@pytest.mark.parametrize("max_num_contextuals", [0, 4, 6])
@pytest.mark.parametrize("num_heads", [2, 8, 1])
@pytest.mark.parametrize("hidden_dim_per_head", [128])
@pytest.mark.parametrize("dropout_ratio", [0.0])
@pytest.mark.parametrize("training", [True])
@pytest.mark.parametrize("attn_backend", [KernelBackend.CUTLASS])
@pytest.mark.parametrize("target_group_size", [1, 4])
@pytest.mark.parametrize("causal", [True])
@pytest.mark.parametrize("seed", [None])
@pytest.mark.parametrize("learnable_ln", [True])
@pytest.mark.parametrize("upcast_reference", [False])
@pytest.mark.parametrize("residual", [False])
@pytest.mark.parametrize("async_wgrad", [True, False])
@pytest.mark.parametrize("recompute_input_layernorm", [True, False])
@pytest.mark.parametrize("recompute_input_silu", [True, False])
@pytest.mark.parametrize("only_targets", [True, False])
@pytest.mark.parametrize("scaling_seqlen", [-1, 200, 512])
def test_fused_hstu_op(
    dtype: torch.dtype,
    batchsize: int,
    max_history_seqlen: int,  # N
    max_num_targets: int,
    max_num_contextuals: int,
    num_heads: int,
    hidden_dim_per_head: int,
    dropout_ratio: float,
    training: bool,
    attn_backend: KernelBackend,
    target_group_size: int,
    causal: bool,
    seed: Optional[int],
    learnable_ln: bool,
    upcast_reference: bool,
    residual: bool,
    async_wgrad: bool,
    recompute_input_layernorm: bool,
    recompute_input_silu: bool,
    only_targets: bool,
    scaling_seqlen: int,
):
    init.initialize_distributed()
    init.set_random_seed(1234)
    world_size = torch.distributed.get_world_size()
    if world_size > 1:
        return
    device = torch.cuda.current_device()
    ln_eps = 1e-5
    hstu_config = get_hstu_config(
        hidden_size=hidden_dim_per_head * num_heads,
        kv_channels=hidden_dim_per_head,
        num_attention_heads=num_heads,
        num_layers=1,
        dtype=dtype,
        hidden_dropout=dropout_ratio,
        norm_epsilon=ln_eps,
        is_causal=causal,
        kernel_backend=attn_backend,  # attn_backend
        target_group_size=target_group_size,
        hstu_layer_type=HSTULayerType.DEBUG,
        learnable_input_layernorm=learnable_ln,
        residual=residual,
        async_wgrad=async_wgrad,
    )
    ref_hstu_layer = HSTULayer(hstu_config)

    hstu_config.kernel_backend = KernelBackend.PYTORCH
    hstu_config.dtype = torch.float32
    fp32_ref_hstu_layer = HSTULayer(hstu_config)
    fp32_ref_hstu_layer.load_state_dict(ref_hstu_layer.state_dict())
    fp32_ref_hstu_layer.cuda()
    ref_hstu_layer.cuda()
    fp32_input_module = fp32_ref_hstu_layer

    if not upcast_reference and dtype != torch.float32:
        ref_hstu_layer = Float16Module(hstu_config, ref_hstu_layer)
        input_module = ref_hstu_layer.module
    else:
        input_module = ref_hstu_layer

    if hidden_dim_per_head < 32:
        pytest.skip("Hidden dim per head must be >= 32")
    embedding_dim = hidden_dim_per_head * num_heads
    # TODO: this is not exact, but should be close
    max_seqlen = max_history_seqlen + max_num_targets + max_num_contextuals
    lengths = torch.randint(
        low=1, high=max_seqlen + 1, size=(batchsize,), device=device, dtype=torch.int
    )
    if scaling_seqlen == -1:
        scaling_seqlen = max_seqlen

    seq_offsets = length_to_complete_offsets(lengths)

    L = int(seq_offsets[-1].item())

    if attn_backend == KernelBackend.TRITON and max_num_contextuals > 0:
        pytest.skip("TRITON does not support contextuals")

    if attn_backend == KernelBackend.TRITON and target_group_size > 1:
        pytest.skip("TRITON does not support target grouped attention")
    num_targets = None
    num_contextuals = None

    if max_num_targets > 0:
        if only_targets:
            num_targets = lengths.clone()
        else:
            num_targets = torch.randint(
                low=0,
                high=max_num_targets + 1,
                size=(batchsize,),
                device=device,
                dtype=torch.int32,
            )
            num_targets = torch.clamp(
                num_targets, max=lengths - 1, min=torch.zeros_like(num_targets)
            )  # at least 1 history

    if max_num_contextuals > 0:
        num_contextuals = torch.randint(
            low=0,
            high=max_num_contextuals + 1,
            size=(batchsize,),
            device=device,
            dtype=torch.int32,
        )
        num_contextuals = torch.clamp(
            num_contextuals,
            max=lengths - 1 - num_targets if num_targets is not None else lengths - 1,
            min=torch.zeros_like(num_contextuals),
        )  # at least 1 history!!

    input = torch.empty(
        (L, hidden_dim_per_head * num_heads),
        dtype=dtype,
        device=device,
    ).uniform_(-0.1, 0.1)
    # sparse the input
    with torch.no_grad():
        input = torch.nn.functional.dropout(input, p=0.6, training=True)

    input.requires_grad_()
    ref_input = input.detach().clone().requires_grad_()
    fp32_ref_input = input.float().detach().clone().requires_grad_()

    (
        input_norm_weight,
        input_norm_bias,
        output_norm_weight,
        output_norm_bias,
        linear_uvqk_weight,
        linear_uvqk_bias,
        linear_proj_weight,
    ) = generate_or_copy_parameters(
        embedding_dim=embedding_dim,
        num_heads=num_heads,
        hidden_dim_per_head=hidden_dim_per_head,
        dtype=dtype,
        device=device,
        learnable_ln=learnable_ln,
        input_module=input_module,
    )

    ctor_nograd_dict = {
        "seqlen": lengths,
        "seqlen_offsets": seq_offsets,
        "max_seqlen": max_seqlen,
        "max_num_candidates": max_num_targets,
        "num_candidates": num_targets,
        "num_candidates_offsets": length_to_complete_offsets(num_targets)
        if num_targets is not None
        else None,
        "contextual_max_seqlen": max_num_contextuals,
        "contextual_seqlen": num_contextuals,
        "contextual_seqlen_offsets": length_to_complete_offsets(num_contextuals)
        if num_contextuals is not None
        else None,
        "scaling_seqlen": scaling_seqlen,
    }
    jd = JaggedData(values=ref_input, **ctor_nograd_dict)
    fp32_ref_jd = JaggedData(values=fp32_ref_input, **ctor_nograd_dict)
    # Float16Module converts output tensor object to fp32!, but here we return JaggedData object
    ref_out = ref_hstu_layer(jd)
    fp32_ref_out = fp32_ref_hstu_layer(fp32_ref_jd)

    out = fused_hstu_op(
        input=input,
        seqlen_offsets=seq_offsets,
        max_seqlen=max_seqlen,
        scaling_seqlen=scaling_seqlen,
        linear_uvqk_weight=linear_uvqk_weight,
        linear_uvqk_bias=linear_uvqk_bias,
        linear_proj_weight=linear_proj_weight,
        num_heads=num_heads,
        linear_dim_per_head=hidden_dim_per_head,
        attention_dim_per_head=hidden_dim_per_head,
        ln_eps=ln_eps,
        dropout_ratio=dropout_ratio,
        training=training,
        input_norm_weight=input_norm_weight,
        input_norm_bias=input_norm_bias,
        output_norm_weight=output_norm_weight,
        output_norm_bias=output_norm_bias,
        attn_backend=attn_backend,
        num_targets=num_targets,
        num_contextuals=num_contextuals,
        target_group_size=target_group_size,
        alpha=1.0 / (hidden_dim_per_head**0.5),
        causal=causal,
        seed=seed,
        residual=residual,
        wgrad_stream=None,
        wgrad_event=None,
        recompute_input_layernorm=recompute_input_layernorm,
        recompute_input_silu=recompute_input_silu,
    )
    ref_out = ref_out.values
    fp32_ref_out = fp32_ref_out.values
    diff = (out - ref_out).abs()
    print(f"\n fwd diff max : {diff.max()}, min {diff.min()}, mean : {diff.mean()}")
    # assert_hstu_close(out, ref_out, fp32_ref_out, fwd=True)
    dout = torch.empty_like(out).uniform_(-0.1, 0.1)
    # sparse the dout
    with torch.no_grad():
        dout = torch.nn.functional.dropout(dout, p=0.6, training=True)
    ref_out.backward(dout.detach().clone())  # bf16
    fp32_ref_out.backward(dout.detach().clone().float())
    with torch.no_grad():
        out.backward(dout.detach().clone())
    # dst
    input_size = linear_uvqk_weight.size(0)
    output_size = linear_uvqk_weight.size(1)
    grad_to_compared = OrderedDict(
        {
            "input_norm_weight": (
                input_norm_weight.grad if learnable_ln else None,
                input_module._input_layernorm_weight.grad if learnable_ln else None,
                fp32_input_module._input_layernorm_weight.grad
                if learnable_ln
                else None,
            ),
            "input_norm_bias": (
                input_norm_bias.grad if learnable_ln else None,
                input_module._input_layernorm_bias.grad if learnable_ln else None,
                fp32_input_module._input_layernorm_bias.grad if learnable_ln else None,
            ),
            # uvqk weight and bias layout is different from debug.
            "linear_uvqk_weight": (
                linear_uvqk_weight.grad,
                input_module._linear_uvqk.weight.grad.reshape(
                    num_heads, 4, -1, input_size
                )
                .transpose(0, 1)
                .reshape(output_size, input_size)
                .t(),
                fp32_input_module._linear_uvqk.weight.grad.reshape(
                    num_heads, 4, -1, input_size
                )
                .transpose(0, 1)
                .reshape(output_size, input_size)
                .t(),
            ),
            "linear_uvqk_bias": (
                linear_uvqk_bias.grad,
                input_module._linear_uvqk.bias.grad.reshape(num_heads, 4, -1)
                .transpose(0, 1)
                .reshape(output_size, -1),
                fp32_input_module._linear_uvqk.bias.grad.reshape(num_heads, 4, -1)
                .transpose(0, 1)
                .reshape(output_size, -1),
            ),
            "output_norm_weight": (
                output_norm_weight.grad if learnable_ln else None,
                input_module._output_layernorm_weight.grad if learnable_ln else None,
                fp32_input_module._output_layernorm_weight.grad
                if learnable_ln
                else None,
            ),
            "output_norm_bias": (
                output_norm_bias.grad if learnable_ln else None,
                input_module._output_layernorm_bias.grad if learnable_ln else None,
                fp32_input_module._output_layernorm_bias.grad if learnable_ln else None,
            ),
            "linear_proj_weight": (
                linear_proj_weight.grad,
                input_module._linear_proj.weight.grad.t(),
                fp32_input_module._linear_proj.weight.grad.t(),
            ),
        }
    )
    for tensor_name, (grad_fused, grad_ref, fp32_ref_grad) in reversed(
        grad_to_compared.items()
    ):
        print(
            (
                f"{tensor_name} abs diff max : {torch.abs(grad_ref - grad_fused).max()}, min {torch.abs(grad_ref - grad_fused).min()}, mean : {torch.abs(grad_ref - grad_fused).mean()}"
            )
        )
        assert_hstu_close(grad_fused, grad_ref, fp32_ref_grad, fwd=False)
        print(f"{tensor_name} assert passed")
        # torch.testing.assert_close(grad_ref, grad_fused)
    # torch.testing.assert_close(ref_input.grad, input.grad)
    assert_hstu_close(input.grad, ref_input.grad, fp32_ref_input.grad, fwd=False)


@pytest.mark.parametrize("k,n", [(15, 16), (16, 15), (0, 16), (16, 0)])
@pytest.mark.parametrize("projection", ["up", "down"])
def test_fused_hstu_op_rejects_unsupported_fp8_projection_shape(k, n, projection):
    weight = torch.empty((k, n), dtype=torch.bfloat16)
    aligned_weight = torch.empty((16, 16), dtype=torch.bfloat16)
    with pytest.raises(ValueError, match=rf"multiples of 16, got K={k}, N={n}"):
        fused_hstu_op(
            input=torch.empty((3, 16), dtype=torch.bfloat16),
            seqlen_offsets=torch.tensor([0, 3], dtype=torch.int32),
            max_seqlen=3,
            scaling_seqlen=3,
            linear_uvqk_weight=weight if projection == "up" else aligned_weight,
            linear_uvqk_bias=torch.empty(16, dtype=torch.bfloat16),
            linear_proj_weight=weight if projection == "down" else aligned_weight,
            num_heads=1,
            linear_dim_per_head=16,
            attention_dim_per_head=16,
            ln_eps=1e-5,
            dropout_ratio=0.0,
            training=True,
            up_projection_precision="fp8" if projection == "up" else None,
            down_projection_precision="fp8" if projection == "down" else None,
        )


@pytest.mark.parametrize("k,n", [(15, 16), (16, 15), (0, 16), (16, 0)])
def test_rowwise_fp8_projection_rejects_unsupported_weight_shape(monkeypatch, k, n):
    from ops.pt_ops import fp8_projection

    def unexpected_quantization(*args):
        pytest.fail("Unsupported projection shape reached FP8 quantization")

    monkeypatch.setattr(
        fp8_projection, "_quantize_fp8_per_row", unexpected_quantization
    )
    x = torch.empty((3, k), dtype=torch.bfloat16)
    w = torch.empty((k, n), dtype=torch.bfloat16)
    with pytest.raises(ValueError, match=rf"multiples of 16, got K={k}, N={n}"):
        fp8_projection.rowwise_fp8_projection(x, w, None)


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 9,
    reason="FP8 HSTU projections require Hopper",
)
def test_rowwise_fp8_projection_fp16_range():
    from ops.pt_ops.fp8_projection import rowwise_fp8_projection

    x = torch.zeros((7, 16), device="cuda", dtype=torch.float16)
    w = x.new_zeros((16, 16))
    bias = x.new_zeros(16)
    limits = torch.finfo(x.dtype)
    min_subnormal = limits.tiny * limits.eps
    # One nonzero per row and column avoids loss from sharing an FP8 scale.
    x.diagonal().copy_(
        x.new_tensor(
            [256, min_subnormal, min_subnormal, limits.max, -256, 1, 1 + 2**-10]
        )
    )
    w.diagonal()[:7].copy_(
        x.new_tensor([256, 1, 0.25, 1, 256, min_subnormal, 1 - 2**-10])
    )
    bias[0], bias[6] = -32768, -1
    residual = x.new_zeros(x.shape)
    residual.diagonal().copy_(bias[:7])
    expected = x.new_tensor(
        [32768, min_subnormal, 0, limits.max, -torch.inf, min_subnormal, -(2**-20)]
    )

    # The transposed storage forces the residual fallback even with scaled_addmm.
    for addend in (bias, residual, residual.T.contiguous().T):
        result = rowwise_fp8_projection(x, w, addend).diagonal()
        torch.testing.assert_close(result[:-1], expected[:-1], rtol=0, atol=0)
        # Cancellation exposes small differences from computing the FP32 scales.
        torch.testing.assert_close(
            result[-1], expected[-1], rtol=0, atol=3 * min_subnormal
        )


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 9,
    reason="FP8 fused HSTU training requires Hopper",
)
@pytest.mark.parametrize("mode", [-1, 1])
def test_fused_hstu_op_fp8(monkeypatch, mode):
    from modules.fused_hstu_layer import FusedHSTULayer
    from ops import fused_hstu_op as fused_ops
    from torch.nn import functional as F

    dtype = torch.bfloat16
    hidden = 256
    config = dict(
        hidden_size=hidden,
        kv_channels=64,
        num_attention_heads=4,
        num_layers=1,
        dtype=dtype,
        is_inference=True,
        hidden_dropout=0,
        recompute_input_layernorm=True,
        recompute_input_silu=True,
    )
    with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
        torch.manual_seed(1234)
        baseline = FusedHSTULayer(get_hstu_config(**config)).to("cuda", dtype)
        fp8 = FusedHSTULayer(
            get_hstu_config(
                **config,
                attention_quant_mode=mode,
                up_projection_precision="fp8",
                down_projection_precision="fp8",
            )
        ).to("cuda", dtype)
        fp8.load_state_dict(baseline.state_dict(), strict=True)
        # Keep an empty span and align mode 1's transposed FP8 loads.
        lengths = (32, 0, 80, 144, 208) if mode == 1 else (23, 0, 65, 129, 201)
        lengths = torch.tensor(lengths, device="cuda", dtype=torch.int32)
        jd = JaggedData.random(lengths, hidden, device="cuda", dtype=dtype)
        grad = torch.randn_like(jd.values)

    def run(layer, packed, downstream):
        values = packed.values.detach().clone().requires_grad_()
        output = layer(packed.copy_others_but_set_values(values)).values
        gradients = torch.autograd.grad(
            output, (values, *layer.parameters()), downstream
        )
        return output, *gradients

    expected = run(baseline, jd, grad)
    gemms = []
    scaled_mm = F.scaled_mm
    scaled_addmm = getattr(F, "scaled_addmm", None)

    def record_rowwise_gemm(a, b, recipe_a, recipe_b):
        assert a.dtype == b.dtype == torch.float8_e4m3fn
        assert recipe_a == recipe_b == F.ScalingType.RowWise
        assert a.size(0) == jd.values.size(0)
        gemms.append(b.size(1))

    def capture_scaled_mm(a, b, scale_a, recipe_a, scale_b, recipe_b, **kwargs):
        record_rowwise_gemm(a, b, recipe_a, recipe_b)
        return scaled_mm(a, b, scale_a, recipe_a, scale_b, recipe_b, **kwargs)

    monkeypatch.setattr(F, "scaled_mm", capture_scaled_mm)
    if scaled_addmm is not None:

        def capture_scaled_addmm(
            residual, a, b, scale_a, recipe_a, scale_b, recipe_b, **kwargs
        ):
            result = scaled_addmm(
                residual, a, b, scale_a, recipe_a, scale_b, recipe_b, **kwargs
            )
            record_rowwise_gemm(a, b, recipe_a, recipe_b)
            return result

        monkeypatch.setattr(F, "scaled_addmm", capture_scaled_addmm)
    attention = []
    for direction, q_index in (("fwd", 0), ("bwd", 2)):
        name = f"hstu_varlen_{direction}_90"
        kernel = getattr(torch.ops.fbgemm, name)

        def capture_attention(*args, kernel=kernel, q_index=q_index, **kwargs):
            if q_index == 2 and args[2].numel():
                assert torch.equal(args[7], jd.seqlen_offsets)
            quant_mode = (
                args[18]
                if q_index == 0 and len(args) > 18
                else kwargs.get("quant_mode", -1)
            )
            attention.append((args[q_index].dtype, quant_mode))
            return kernel(*args, **kwargs)

        monkeypatch.setattr(torch.ops.fbgemm, name, capture_attention)

    actual = run(fp8, jd, grad)
    assert attention == [
        (torch.float8_e4m3fn if mode >= 0 else dtype, mode),
        (dtype, -1),
    ]
    assert gemms == [4 * hidden, hidden]
    if mode == -1:
        monkeypatch.setattr(fused_ops, "allocate_fp8_activation", lambda x: None)
        with torch.no_grad():
            standalone = fp8(jd).values
        torch.testing.assert_close(actual[0], standalone, rtol=0.01, atol=0.01)
    for result, reference in zip(actual, expected, strict=True):
        assert result.dtype == dtype
        assert torch.isfinite(result).all()
        error = (result.float() - reference.float()).norm()
        assert error < 0.18 * reference.float().norm().clamp_min(1e-6)

    if mode == 1:
        jd.seqlen_offsets[1:3] += 1
        with pytest.raises(ValueError, match="mode 1 requires .* multiples of 16"):
            fp8(jd)

        attention.clear()
        gemms.clear()
        empty = JaggedData.random(
            torch.zeros_like(lengths), hidden, device="cuda", dtype=dtype
        )
        empty.max_seqlen = jd.max_seqlen
        output, *gradients = run(fp8, empty, grad[:0])
        assert output.shape == (0, hidden)
        assert all(torch.count_nonzero(g) == 0 for g in gradients)
        assert not gemms
        assert all(call == (dtype, -1) for call in attention)
