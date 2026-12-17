# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0
"""Hopper HSTU inference through the ranking CLI and paged attention layer."""

import runpy
import sys
from pathlib import Path
from textwrap import dedent
from unittest.mock import Mock

import pytest
import torch

HSTU_ROOT = Path(__file__).resolve().parents[1]
pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 9,
    reason="FP8 HSTU inference requires Hopper",
)


@pytest.fixture(autouse=True)
def hstu_imports(monkeypatch):
    for path in (HSTU_ROOT.parent, HSTU_ROOT, HSTU_ROOT / "model"):
        monkeypatch.syspath_prepend(str(path))


def test_ranking_fp8_attention(tmp_path, monkeypatch):
    import gin
    import inference_ranking_gr
    from modules import paged_hstu_infer_layer as paged
    from torchrec.sparse.jagged_tensor import KeyedJaggedTensor

    # One simulated KuaiRand request with four history items and six candidates.
    monkeypatch.chdir(tmp_path)
    data = tmp_path / "tmp_data/KuaiRand-1K/data"
    data.mkdir(parents=True)
    (data / "processed_seqs_inference.csv").write_text(
        'user_id,date,video_id,action_weights\n1,1,"[1,2,3,4]","[1,2,1,2]"\n'
    )
    (data / "processed_batches.csv").write_text(
        "user_id,date,interval_end_ts,interval_indptr\n1,1,100,4\n"
    )

    config = tmp_path / "ranking.gin"
    config.write_text(
        dedent(
            """
            DatasetArgs.dataset_name = "kuairand-1k"
            DatasetArgs.max_history_seqlen = 4
            DatasetArgs.max_num_candidates = 6
            NetworkArgs.num_layers = 1
            NetworkArgs.num_attention_heads = 2
            NetworkArgs.hidden_size = 128
            NetworkArgs.kv_channels = 64
            RankingArgs.prediction_head_arch = [128, 1]
            MixedPrecisionArgs.up_projection_precision = "fp8"
            MixedPrecisionArgs.down_projection_precision = "fp8"
            MixedPrecisionArgs.attention_quant_mode = 4
            """
        )
    )
    script = str(HSTU_ROOT / "inference/inference_gr_ranking.py")
    argv = [
        script,
        "--gin_config_file",
        str(config),
        "--checkpoint_dir",
        str(tmp_path),
        "--mode",
        "simulate",
        "--disable_auc",
        "--disable_context",
    ]

    # Preserve the dataset's exact item and action lengths without a sparse checkpoint.
    def embed(features):
        return KeyedJaggedTensor(
            keys=features.keys(),
            values=torch.randn(features.values().numel(), 128, device="cuda"),
            lengths=features.lengths(),
        ).to_dict()

    monkeypatch.setattr(inference_ranking_gr, "InferenceEmbedding", lambda *_: embed)
    logits = []

    def use_initial_weights(model, path):
        cfg = model.dense_module._hstu_config
        assert cfg.up_projection_precision == cfg.down_projection_precision == "fp8"
        model.dense_module._mlp.register_forward_hook(
            lambda module, inputs, output: logits.append(output)
        )

    monkeypatch.setattr(
        inference_ranking_gr.InferenceRankingGR, "load_checkpoint", use_initial_weights
    )
    attention = Mock(wraps=paged.hstu_attn_varlen_func)
    monkeypatch.setattr(paged, "hstu_attn_varlen_func", attention)

    monkeypatch.setattr(sys, "argv", argv)
    previous = gin.config_str()
    gin.clear_config()
    try:
        with pytest.raises(ValueError, match="without a KV cache"):
            runpy.run_path(script, run_name="__main__")
        argv.append("--disable_kvcache")
        runpy.run_path(script, run_name="__main__")
    finally:
        gin.clear_config()
        gin.parse_config(previous)

    (output,) = logits
    assert output.shape == (6, 1)
    assert torch.isfinite(output).all()
    attention.assert_called_once()
    assert attention.call_args.kwargs["quant_mode"] == 4
    assert attention.call_args.kwargs["kv_cache"] is None


def test_fp8_attention_rejects_cuda_graphs():
    from transformer_test_utils import dense_config, dense_module

    cfg = dense_config(backbone="hstu", attention_quant_mode=4)
    with pytest.raises(ValueError, match="without CUDA graphs"):
        dense_module(0, cfg, use_cudagraph=True)


@pytest.mark.parametrize(
    "precision",
    [
        dict(attention_quant_mode=4),
        dict(up_projection_precision="fp8"),
        dict(down_projection_precision="fp8"),
    ],
)
def test_fp8_rejects_export(precision):
    from transformer_test_utils import dense_config

    with pytest.raises(ValueError, match="export"):
        dense_config(backbone="hstu", export_mode=True, **precision)
