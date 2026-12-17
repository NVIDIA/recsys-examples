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

"""
Smoke test for the FBGEMM HSTU attention (hstu package) against PyTorch reference.

New package:
  - hstu.hstu_attn_varlen_func  (unified, auto-dispatch by GPU arch)
"""

import pytest
import torch

fbgemm_gpu = pytest.importorskip("fbgemm_gpu")  # noqa: F401
hstu = pytest.importorskip("hstu")
from hstu import hstu_attn_varlen_func as new_hstu_attn_func


def get_arch_sm():
    major = torch.cuda.get_device_properties(0).major
    minor = torch.cuda.get_device_properties(0).minor
    return f"{major}{minor}"


def get_arch_major():
    return torch.cuda.get_device_properties(0).major


@pytest.mark.parametrize("batchsize", [32])
@pytest.mark.parametrize("max_seqlen", [200])
@pytest.mark.parametrize("head_dim", [32, 64, 128])
@pytest.mark.parametrize("num_heads", [4])
@pytest.mark.parametrize("max_num_targets", [10])
@pytest.mark.parametrize("max_num_contextuals", [0, 4])
def test_fbgemm_hstu_fwd_bwd(
    batchsize,
    max_seqlen,
    head_dim,
    num_heads,
    max_num_targets,
    max_num_contextuals,
):
    """Test forward + backward of FBGEMM HSTU against PyTorch reference."""
    arch_sm = get_arch_sm()
    major = get_arch_major()
    if major not in (8, 9, 10):
        pytest.skip(f"Unsupported SM major version: {arch_sm}")

    from commons.utils.hstu_assert_close import assert_hstu_close
    from ops.pt_ops.pt_hstu_attention import pytorch_hstu_mha

    device = torch.device("cuda")
    lengths = torch.randint(
        low=2,
        high=max_seqlen + 1,
        size=(batchsize,),
        device=device,
        dtype=torch.int,
    )
    num_targets = torch.randint(
        low=0,
        high=max_num_targets + 1,
        size=(batchsize,),
        device=device,
        dtype=torch.int32,
    )
    num_targets = torch.clamp(
        num_targets, max=lengths - 1, min=torch.zeros_like(num_targets)
    )

    num_contextuals = torch.randint(
        low=0,
        high=max_num_contextuals + 1,
        size=(batchsize,),
        device=device,
        dtype=torch.int32,
    )
    num_contextuals = torch.clamp(
        num_contextuals,
        max=lengths - 1 - num_targets,
        min=torch.zeros_like(num_contextuals),
    )

    seq_offsets = torch.ops.fbgemm.asynchronous_complete_cumsum(lengths)
    L = int(seq_offsets[-1].item())
    alpha = 1.0 / (head_dim**0.5)

    x = torch.empty(
        (L, num_heads * head_dim), dtype=torch.bfloat16, device=device
    ).uniform_(-0.1, 0.1)

    head_dim_total = num_heads * head_dim
    normed = torch.nn.functional.layer_norm(x, (head_dim_total,))
    linear = (
        torch.nn.Linear(head_dim_total, head_dim_total * 3, bias=False)
        .cuda()
        .bfloat16()
    )
    mixed = linear(normed)
    mixed = torch.nn.functional.layer_norm(mixed, (mixed.shape[-1],))
    tq, tk, tv = torch.split(
        mixed, [head_dim_total, head_dim_total, head_dim_total], dim=-1
    )
    tq, tk, tv = tq.contiguous(), tk.contiguous(), tv.contiguous()

    cu_seqlens = seq_offsets.to(torch.int32)

    # New FBGEMM HSTU
    nq = tq.view(-1, num_heads, head_dim).detach().clone().requires_grad_(True)
    nk = tk.view(-1, num_heads, head_dim).detach().clone().requires_grad_(True)
    nv = tv.view(-1, num_heads, head_dim).detach().clone().requires_grad_(True)

    # Exercise both the SM10x CuTe path and the contextual CUTLASS path.
    num_contextuals_arg = num_contextuals if max_num_contextuals else None
    new_out = new_hstu_attn_func(
        nq,
        nk,
        nv,
        cu_seqlens,
        cu_seqlens,
        None,
        None,  # seqused_q, seqused_k
        max_seqlen,
        max_seqlen,
        max_seqlen,  # scaling_seqlen
        num_contextuals_arg,
        num_targets,
        target_group_size=1,
        window_size=(-1, 0),
        alpha=alpha,
    )

    # PyTorch reference (bf16)
    ref_q = tq.view(-1, num_heads, head_dim).detach().clone().requires_grad_(True)
    ref_k = tk.view(-1, num_heads, head_dim).detach().clone().requires_grad_(True)
    ref_v = tv.view(-1, num_heads, head_dim).detach().clone().requires_grad_(True)
    ref_out = pytorch_hstu_mha(
        max_seq_len=max_seqlen,
        alpha=alpha,
        q=ref_q,
        k=ref_k,
        v=ref_v,
        seq_offsets=seq_offsets,
        num_contextuals=num_contextuals,
        num_targets=num_targets,
        causal=True,
        dropout_pr=0.0,
        training=True,
        target_group_size=1,
        scaling_seqlen=max_seqlen,
    )

    # PyTorch reference (fp32)
    ref_q_fp32 = ref_q.detach().clone().float().requires_grad_(True)
    ref_k_fp32 = ref_k.detach().clone().float().requires_grad_(True)
    ref_v_fp32 = ref_v.detach().clone().float().requires_grad_(True)
    ref_out_fp32 = pytorch_hstu_mha(
        max_seq_len=max_seqlen,
        alpha=alpha,
        q=ref_q_fp32,
        k=ref_k_fp32,
        v=ref_v_fp32,
        seq_offsets=seq_offsets,
        num_contextuals=num_contextuals,
        num_targets=num_targets,
        causal=True,
        dropout_pr=0.0,
        training=True,
        target_group_size=1,
        scaling_seqlen=max_seqlen,
    )

    torch.cuda.synchronize()
    assert_hstu_close(new_out, ref_out, ref_out_fp32, fwd=True)
    print(f"[FWD] sm{arch_sm} head_dim={head_dim} ctx={max_num_contextuals} PASS")

    dout = torch.rand_like(new_out)
    new_out.backward(dout)
    ref_out.backward(dout)
    ref_out_fp32.backward(dout.float())
    torch.cuda.synchronize()
    assert_hstu_close(nq.grad, ref_q.grad, ref_q_fp32.grad, fwd=False)
    assert_hstu_close(nk.grad, ref_k.grad, ref_k_fp32.grad, fwd=False)
    assert_hstu_close(nv.grad, ref_v.grad, ref_v_fp32.grad, fwd=False)
    print(f"[BWD] sm{arch_sm} head_dim={head_dim} ctx={max_num_contextuals} PASS")


@pytest.mark.parametrize("contexts", [None, 2, [0, 4]])
def test_fused_hstu_op_b200_smoke(contexts):
    """Compare fused Blackwell outputs and gradients with unfused PyTorch."""
    arch_sm = get_arch_sm()
    if get_arch_major() != 10:
        pytest.skip(f"fused_hstu_op B200 smoke only runs on sm10x, got sm{arch_sm}")

    import torch.nn.functional as F
    from commons.utils.hstu_assert_close import assert_hstu_close
    from configs.hstu_config import KernelBackend
    from ops.fused_hstu_op import fused_hstu_op
    from ops.pt_ops.pt_hstu_attention import pytorch_hstu_mha

    torch.manual_seed(1234)
    device = torch.device("cuda")
    dtype = torch.bfloat16
    batchsize = 2
    max_seqlen = 64
    num_heads = 2
    dim_per_head = 128
    hidden_size = num_heads * dim_per_head

    lengths = torch.tensor([32, max_seqlen], device=device, dtype=torch.int32)
    if isinstance(contexts, list):
        contexts = torch.tensor(contexts, device=device, dtype=torch.int32)
    seq_offsets = torch.ops.fbgemm.asynchronous_complete_cumsum(lengths).to(torch.int32)
    total_length = int(seq_offsets[-1].item())

    num_targets = torch.randint(
        low=0,
        high=5,
        size=(batchsize,),
        device=device,
        dtype=torch.int32,
    )
    num_targets = torch.clamp(
        num_targets, max=lengths - 1, min=torch.zeros_like(num_targets)
    )

    input = torch.empty(
        (total_length, hidden_size), dtype=dtype, device=device
    ).uniform_(-0.1, 0.1)
    input.requires_grad_()

    input_norm_weight = torch.nn.Parameter(
        torch.empty((hidden_size,), dtype=dtype, device=device).uniform_(0.5, 1.5)
    )
    input_norm_bias = torch.nn.Parameter(
        torch.empty((hidden_size,), dtype=dtype, device=device).uniform_(-0.01, 0.01)
    )
    output_norm_weight = torch.nn.Parameter(
        torch.empty((hidden_size,), dtype=dtype, device=device).uniform_(0.5, 1.5)
    )
    output_norm_bias = torch.nn.Parameter(
        torch.empty((hidden_size,), dtype=dtype, device=device).uniform_(-0.01, 0.01)
    )
    linear_uvqk_weight = torch.nn.Parameter(
        torch.empty((hidden_size, hidden_size * 4), dtype=dtype, device=device)
    )
    torch.nn.init.xavier_uniform_(linear_uvqk_weight)
    linear_uvqk_bias = torch.nn.Parameter(
        torch.empty((hidden_size * 4,), dtype=dtype, device=device).uniform_(
            -0.01, 0.01
        )
    )
    linear_proj_weight = torch.nn.Parameter(
        torch.empty((hidden_size, hidden_size), dtype=dtype, device=device)
    )
    torch.nn.init.xavier_uniform_(linear_proj_weight)

    out = fused_hstu_op(
        input=input,
        seqlen_offsets=seq_offsets,
        max_seqlen=max_seqlen,
        scaling_seqlen=max_seqlen,
        linear_uvqk_weight=linear_uvqk_weight,
        linear_uvqk_bias=linear_uvqk_bias,
        linear_proj_weight=linear_proj_weight,
        num_heads=num_heads,
        linear_dim_per_head=dim_per_head,
        attention_dim_per_head=dim_per_head,
        ln_eps=1e-5,
        dropout_ratio=0.0,
        training=True,
        input_norm_weight=input_norm_weight,
        input_norm_bias=input_norm_bias,
        output_norm_weight=output_norm_weight,
        output_norm_bias=output_norm_bias,
        attn_backend=KernelBackend.CUTLASS,
        num_targets=num_targets,
        num_contextuals=contexts,
        target_group_size=1,
        alpha=1.0 / (dim_per_head**0.5),
        causal=True,
        residual=False,
        recompute_input_layernorm=False,
        recompute_input_silu=False,
    )
    dout = torch.empty_like(out).uniform_(-0.1, 0.1)
    inputs = (
        input,
        input_norm_weight,
        input_norm_bias,
        output_norm_weight,
        output_norm_bias,
        linear_uvqk_weight,
        linear_uvqk_bias,
        linear_proj_weight,
    )
    grads = torch.autograd.grad(out, inputs, dout)

    def reference(ref_dtype):
        params = tuple(t.detach().to(ref_dtype).requires_grad_() for t in inputs)
        x, in_w, in_b, out_w, out_b, uvqk_w, uvqk_b, proj_w = params
        normed = F.layer_norm(x, (hidden_size,), in_w, in_b)
        u, v, q, k = F.silu(torch.addmm(uvqk_b, normed, uvqk_w)).chunk(4, dim=-1)
        attn = pytorch_hstu_mha(
            max_seq_len=max_seqlen,
            alpha=dim_per_head**-0.5,
            q=q.view(-1, num_heads, dim_per_head),
            k=k.view(-1, num_heads, dim_per_head),
            v=v.view(-1, num_heads, dim_per_head),
            seq_offsets=seq_offsets,
            num_contextuals=contexts,
            num_targets=num_targets,
        )
        normed = F.layer_norm(attn.flatten(1), (hidden_size,), out_w, out_b)
        result = (normed * u) @ proj_w
        return result, torch.autograd.grad(result, params, dout.to(ref_dtype))

    ref, ref_grads = reference(dtype)
    fp32_ref, fp32_grads = reference(torch.float32)
    assert_hstu_close(out, ref, fp32_ref)
    for grad, ref_grad, fp32_grad in zip(grads, ref_grads, fp32_grads):
        assert_hstu_close(grad, ref_grad, fp32_grad, fwd=False)
    print(f"[FUSED_OP] sm{arch_sm} head_dim={dim_per_head} ctx={contexts} PASS")


@pytest.mark.parametrize("paged", [False, True], ids=["dense", "paged"])
def test_blackwell_hstu_aoti(tmp_path, paged):
    """Compile both attention entry points and replay on a new token count."""
    if get_arch_major() != 10:
        pytest.skip("Requires Blackwell SM10x")

    from commons.utils.hstu_assert_close import assert_hstu_close
    from ops.pt_ops.pt_hstu_attention import pytorch_hstu_mha

    class Attention(torch.nn.Module):
        def forward(self, q, k, v, offsets, targets):
            return new_hstu_attn_func(
                q,
                k,
                v,
                offsets,
                offsets,
                None,
                None,
                64,
                64,
                64,
                None,
                targets,
                window_size=(-1, 0),
                alpha=128**-0.5,
            )

    if paged:
        from types import SimpleNamespace

        from configs import InferenceHSTUConfig
        from modules.paged_hstu_infer_layer import PagedHSTUInferLayer

        class PagedAttention(PagedHSTUInferLayer):
            def forward(self, q, k, v, offsets, targets, cache, indptr, indices, last):
                batch = SimpleNamespace(
                    seqlen_offsets=offsets,
                    num_candidates=targets,
                    max_seqlen=64,
                    scaling_seqlen=64,
                )
                metadata = SimpleNamespace(
                    kv_seqlen_offsets=offsets,
                    kv_indptr=indptr,
                    kv_indices=indices,
                    kv_last_page_len=last,
                )
                return self.hstu_attn_export_impl(
                    q, k, v, batch, metadata, cache, batch_size=2
                )

        model = PagedAttention(
            InferenceHSTUConfig(
                hidden_size=256,
                num_layers=1,
                num_heads=2,
                head_dim=128,
                max_batch_size=2,
                max_seq_len=64,
                export_mode=True,
            ),
            layer_idx=0,
        )
    else:
        model = Attention()

    def make_inputs(tokens):
        q, k, v = torch.randn(
            3, tokens, 2, 128, device="cuda", dtype=torch.bfloat16
        ).unbind()
        offsets = torch.tensor([0, 32, tokens], device="cuda", dtype=torch.int32)
        targets = torch.tensor([3, 5], device="cuda", dtype=torch.int32)
        return q, k, v, offsets, targets

    def model_args(q, k, v, offsets, targets):
        if not paged:
            return q, k, v, offsets, targets

        # Only candidates remain in the input K/V. Store each user's history
        # in the cache, with the second user spanning two noncontiguous pages.
        cache = k.new_zeros((3, 2, 32, 2, 128))
        kv = torch.stack((k, v))
        cache[1, :, :29] = kv[:, :29]
        cache[2] = kv[:, 32:64]
        cache[0, :, : q.shape[0] - 69] = kv[:, 64:-5]
        kv[:, :29] = 0
        kv[:, 32:-5] = 0
        return (
            q,
            kv[0],
            kv[1],
            offsets,
            targets,
            cache,
            offsets.new_tensor([0, 1, 3]),
            offsets.new_tensor([1, 2, 0]),
            offsets.new_tensor([29, q.shape[0] - 69]),
        )

    torch.manual_seed(1234)
    tokens = torch.export.Dim("tokens", min=70, max=96)
    inputs = model_args(*make_inputs(80))
    program = torch.export.export(
        model.eval(),
        inputs,
        dynamic_shapes=({0: tokens},) * 3 + (None,) * (len(inputs) - 3),
    )
    assert any(
        node.target == torch.ops.fbgemm.hstu_varlen_fwd_80.default
        for node in program.graph.nodes
    )
    package = torch._inductor.aoti_compile_and_package(
        program, package_path=str(tmp_path / "attention.pt2")
    )
    run = torch._inductor.aoti_load_package(package)
    q, k, v, offsets, targets = make_inputs(95)
    actual = run(*model_args(q, k, v, offsets, targets))

    def reference(dtype):
        return pytorch_hstu_mha(
            max_seq_len=64,
            alpha=128**-0.5,
            q=q.to(dtype),
            k=k.to(dtype),
            v=v.to(dtype),
            seq_offsets=offsets,
            num_targets=targets,
        )

    assert_hstu_close(actual, reference(torch.bfloat16), reference(torch.float32))
