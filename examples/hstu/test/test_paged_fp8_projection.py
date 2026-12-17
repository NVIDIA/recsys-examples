# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0
"""Hopper HSTU projection tests with BF16 attention and a paged KV cache."""

import sys
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

HSTU_ROOT = Path(__file__).resolve().parents[1]
for path in (HSTU_ROOT, HSTU_ROOT.parent):
    sys.path.insert(0, str(path))

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 9,
    reason="HSTU FP8 projections require Hopper",
)
pytest.importorskip("paged_kvcache_ops")

from configs import get_inference_hstu_config
from modules.jagged_data import JaggedData
from modules.paged_hstu_infer_layer import PagedHSTUInferLayer
from ops.pt_ops.fp8_projection import rowwise_fp8_projection
from recsys_kvcache_manager.kvcache_metadata import get_kvcache_metadata_buffer


def _layer(up, down):
    config = get_inference_hstu_config(
        hidden_size=128,
        num_layers=1,
        num_attention_heads=2,
        head_dim=64,
        max_batch_size=2,
        max_seq_len=32,
        dtype=torch.bfloat16,
        up_projection_precision=up,
        down_projection_precision=down,
    )
    return PagedHSTUInferLayer(config, 0)


def _cache():
    # One page per user. Start with one and two cached tokens, append two
    # history tokens each, and attend to one and two candidates respectively.
    cache = get_kvcache_metadata_buffer(2, 4, 2)
    for name, values in dict(
        kv_indices=[0, 1],
        kv_indptr=[0, 1, 2],
        kv_last_page_len=[3, 4],
        total_history_lengths=[3, 4],
        total_history_offsets=[0, 3, 7],
        new_history_offsets=[0, 2, 4],
        kv_seqlens=[4, 6],
        kv_seqlen_offsets=[0, 4, 10],
        batch_indices=[0, 0, 1, 1],
        position=[1, 2, 2, 3],
    ).items():
        getattr(cache, name).copy_(torch.tensor(values))
    cache.new_history_nnz_cuda.fill_(4)
    rng = torch.Generator(device="cuda").manual_seed(7)
    cache.kv_cache_table = [
        torch.randn(2, 2, 32, 2, 64, device="cuda", dtype=torch.bfloat16, generator=rng)
    ]
    return cache


@pytest.mark.parametrize("up,down", [("fp8", None), (None, "fp8")])
def test_cached_projection_matches_fresh_quantization(up, down, monkeypatch):
    torch.manual_seed(0)
    source = _layer(None, None)
    layer = _layer(up, down).bfloat16()
    layer.load_state_dict(source.state_dict(), strict=True)
    x = torch.randn(7, 128, dtype=torch.bfloat16, device="cuda")
    residual = torch.randn_like(x)
    uvqk = source._linear_uvqk
    proj = source._linear_proj
    expected_up = rowwise_fp8_projection(x, uvqk.weight.T, uvqk.bias) if up else uvqk(x)
    expected_down = (
        rowwise_fp8_projection(x, proj.weight.T, residual)
        if down
        else proj(x) + residual
    )

    def unexpected_quantization(*args, **kwargs):
        pytest.fail("Inference requantized weights during a request")

    for module in ("ops.pt_ops.fp8_projection", "modules.paged_hstu_infer_layer"):
        monkeypatch.setattr(
            f"{module}.triton_quantize_fp8_weight", unexpected_quantization
        )
    actual_up = layer.uvqk_addmm_impl(x, len(x))
    actual_down = layer.proj_addmm_impl(x, residual, len(x))
    torch.testing.assert_close(actual_up, F.silu(expected_up), rtol=0, atol=0)
    torch.testing.assert_close(actual_down, expected_down, rtol=0, atol=0)


def test_paged_fp8_projections_replay_inputs_and_loaded_weights():
    torch.manual_seed(1234)
    layer = _layer("fp8", "fp8")
    jd = JaggedData.random(
        torch.tensor([3, 4], dtype=torch.int32, device="cuda"),
        128,
        num_candidates=torch.tensor([1, 2], dtype=torch.int32, device="cuda"),
        scaling_seqlen=32,
        device="cuda",
        dtype=torch.bfloat16,
    )
    jd.max_seqlen = 32
    static_cache = _cache()
    static = (2, 7, jd.values, jd, static_cache)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(2):
            layer.forward_input(*static)
            layer.forward_output(*static)
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        layer.forward_input(*static)
        output = layer.forward_output(*static)

    @torch.inference_mode()
    def check_replay(reference):
        # Keep the eager buffers independent so they cannot mask stale graph data.
        cache = _cache()
        args = (2, 7, jd.values, jd, cache)
        eager = reference.forward_naive(*args)
        reference.forward_input(*args)
        split = reference.forward_output(*args)
        output.fill_(float("nan"))
        graph.replay()
        torch.testing.assert_close(output, split, rtol=0, atol=0)
        torch.testing.assert_close(
            static_cache.kv_cache_table[0], cache.kv_cache_table[0], rtol=0, atol=0
        )
        # Both FP8 paths quantize activations in the same normalization kernels.
        torch.testing.assert_close(output, eager, rtol=0, atol=0)

    reference = _layer("fp8", "fp8")
    reference.load_state_dict(layer.state_dict())
    check_replay(reference)
    jd.values.normal_()
    check_replay(reference)

    # Serving casts the module to BF16 and loads its checkpoint after capture.
    replacement = _layer("fp8", "fp8")
    layer.bfloat16().load_state_dict(replacement.state_dict())
    check_replay(replacement)
