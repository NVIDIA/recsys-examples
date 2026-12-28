# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0
"""Regression coverage for ranking requests built from simulation logs."""

from pathlib import Path
from unittest.mock import Mock

import pytest
import torch


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA preprocessing")
@pytest.mark.parametrize("candidates", [2, 6])
def test_simulated_ranking_batch(tmp_path, monkeypatch, candidates):
    root = Path(__file__).resolve().parents[1]
    for path in (root.parent, root, root / "model"):
        monkeypatch.syspath_prepend(str(path))

    from inference import inference_gr_ranking as ranking
    from modules.hstu_processor import hstu_preprocess_embeddings
    from torchrec.sparse.jagged_tensor import KeyedJaggedTensor

    monkeypatch.chdir(tmp_path)
    data = tmp_path / "tmp_data/KuaiRand-1K/data"
    data.mkdir(parents=True)
    (data / "processed_seqs_inference.csv").write_text(
        'user_id,date,video_id,action_weights\n1,1,"[1,2,3,4]","[1,2,1,2]"\n'
    )
    (data / "processed_batches.csv").write_text(
        "user_id,date,interval_end_ts,interval_indptr\n1,1,100,4\n"
    )
    args = ranking.DatasetArgs(
        dataset_name="kuairand-1k", max_history_seqlen=4, max_num_candidates=candidates
    )
    monkeypatch.setattr(
        ranking, "get_inference_dataset_and_embedding_configs", lambda _: (args, [])
    )
    build_model = Mock()
    monkeypatch.setattr(ranking, "get_inference_hstu_model", build_model)
    ranking.run_ranking_gr_simulate(
        checkpoint_dir="", disable_contextual_features=True, disable_kvcache=True
    )
    assert build_model.call_args.args[3] == 2 * (4 + candidates)
    forward = build_model.return_value.forward_nokvcache
    forward.assert_called_once()
    (batch,) = forward.call_args.args
    features = batch.features
    width = 4 + candidates
    assert features.lengths().tolist() == [width, width]
    assert features.values()[width:].tolist() == [1, 2, 1, 2] + [0] * candidates

    # Give every slot a distinct embedding, including the unused candidate actions.
    embeddings = KeyedJaggedTensor(
        keys=features.keys(),
        lengths=features.lengths(),
        values=torch.arange(2 * width, device="cuda", dtype=torch.bfloat16).view(-1, 1),
    ).to_dict()
    packed = hstu_preprocess_embeddings(embeddings, batch, is_inference=True)
    history = [token for i in range(4) for token in (i, width + i)]
    assert packed.values.flatten().tolist() == history + list(range(4, width))
