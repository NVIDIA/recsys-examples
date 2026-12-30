# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Frequency counter restoration across physical layouts and shard files."""

import json
import warnings

import pytest
import torch
from dynamicemb import (
    DynamicEmbCheckMode,
    DynamicEmbPoolingMode,
    DynamicEmbTableOptions,
    FrequencyAdmissionStrategy,
    KVCounter,
)
from dynamicemb.batched_dynamicemb_tables import BatchedDynamicEmbeddingTablesV2
from dynamicemb.checkpoint.files import encode_meta_json_file_path
from dynamicemb.embedding_admission import MultiTableKVCounter
from dynamicemb.key_ownership import OwnershipRule

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


def _model(capacity=1024, **counter_options):
    options = DynamicEmbTableOptions(
        dim=8,
        index_type=torch.int64,
        embedding_dtype=torch.float32,
        init_capacity=1024,
        max_capacity=1024,
        bucket_capacity=128,
        device_id=torch.cuda.current_device(),
        local_hbm_for_values=1024**3,
        caching=False,
        admit_strategy=FrequencyAdmissionStrategy(
            threshold=2, counter=KVCounter(capacity=capacity, **counter_options)
        ),
    )
    return BatchedDynamicEmbeddingTablesV2(
        table_options=[options],
        table_names=["items"],
        feature_table_map=[0],
        pooling_mode=DynamicEmbPoolingMode.NONE,
        output_dtype=torch.float32,
    )


@pytest.fixture
def checkpoint(tmp_path):
    source = _model(bucket_capacity=1024)
    keys = torch.arange(1, 1025, device="cuda")
    assert not source._admitter.admit(keys, torch.zeros_like(keys)).any()
    source.dump(str(tmp_path), counter=True)
    return keys


def test_legacy_counter_restore_warns_and_explicit_width_preserves_admission(
    tmp_path, checkpoint
):
    path = encode_meta_json_file_path(str(tmp_path), "items")
    with open(path) as f:
        meta = json.load(f)
    assert meta["bucket_capacity"] == 128  # Storage routing is independent.
    assert meta.pop("counter_layout") == {"bucket_capacity": 1024, "capacity": 1024}
    with open(path, "w") as f:
        json.dump(meta, f)

    # The eight 128-slot buckets have 11, 11 and 27 excess keys in three buckets.
    inherited = _model()
    with pytest.warns(UserWarning, match="items.*lost 49 of 1024.*legacy"):
        inherited.load(str(tmp_path), counter=True)
    keys = checkpoint
    tids = torch.zeros_like(keys)
    slots = inherited._admission_counter.table_.slots_of(keys, tids)
    lost = keys[slots < 0]
    assert lost.numel() == 49

    control = _model(bucket_capacity=1024, restore_check_mode=DynamicEmbCheckMode.ERROR)
    control.load(str(tmp_path), counter=True)
    assert (control._admission_counter.table_.slots_of(keys, tids) >= 0).all()
    # Victim identity can vary. Re-observe the same missing key in both models.
    assert not inherited._admitter.admit(lost[:1], tids[:1]).item()
    assert control._admitter.admit(lost[:1], tids[:1]).item()


def test_counter_restore_error_marks_runtime_failed(tmp_path, checkpoint):
    model = _model(restore_check_mode=DynamicEmbCheckMode.ERROR)
    with pytest.raises(
        RuntimeError, match="items.*lost 49 of 1024.*bucket_capacity.*1024"
    ):
        model.load(str(tmp_path), counter=True)
    assert model.runtime.has_failed


def test_counter_metadata_uses_effective_layout_and_only_when_dumped(tmp_path):
    model = _model(capacity=129)
    path = encode_meta_json_file_path(str(tmp_path), "items")
    model.dump(str(tmp_path), counter=False)
    with open(path) as f:
        assert "counter_layout" not in json.load(f)
    model.dump(str(tmp_path), counter=True)
    with open(path) as f:
        assert json.load(f)["counter_layout"] == {
            "bucket_capacity": 128,
            "capacity": 256,
        }


def test_ignore_skips_counter_verification(tmp_path, checkpoint, monkeypatch):
    model = _model(restore_check_mode=DynamicEmbCheckMode.IGNORE)
    table = model._admission_counter.table_
    with monkeypatch.context() as patch:
        patch.setattr(table, "size", lambda *_: pytest.fail("unexpected size check"))
        with warnings.catch_warnings():
            warnings.filterwarnings("error", message="Counter restore.*")
            model.load(str(tmp_path), counter=True)
    assert table.size(0).item() == 975


def test_merge_checks_only_saved_keys_and_allows_overwrites(tmp_path):
    keys = torch.tensor([1, 2], device="cuda")
    tids = torch.zeros_like(keys)
    source = _model(bucket_capacity=1024)
    source._admitter.admit(keys, tids)
    source.dump(str(tmp_path), counter=True)
    target = _model(restore_check_mode=DynamicEmbCheckMode.ERROR)
    target._admitter.admit(keys + 1, tids)  # Overlap at 2, keep unrelated key 3.
    target.load(str(tmp_path), counter=True)
    assert target._admission_counter.table_.size(0).item() == 3
    assert target._admitter.admit(keys, tids).all()


@pytest.mark.parametrize("merge", [False, True])
def test_counter_checks_all_files_after_shard_filtering(tmp_path, merge):
    # Both source files fit individually. Of 258 keys, shard zero owns 129.
    key_files, count_files = [], []
    for i, keys in enumerate(torch.arange(1, 259).chunk(2)):
        key_files.append(tmp_path / f"keys{i}")
        count_files.append(tmp_path / f"counts{i}")
        keys.numpy().tofile(key_files[-1])
        torch.ones_like(keys).numpy().tofile(count_files[-1])
    counter = MultiTableKVCounter(
        [
            KVCounter(128, bucket_capacity=128),
            KVCounter(
                128, bucket_capacity=128, restore_check_mode=DynamicEmbCheckMode.ERROR
            ),
        ],
        torch.device("cuda"),
    )
    if merge:
        counter.add(
            torch.tensor([2], device="cuda"),
            torch.tensor([0], device="cuda"),
            torch.tensor([1], device="cuda"),
        )
    with pytest.warns(UserWarning, match="shard 0 lost 1 of 129"):
        counter.load_files(key_files, count_files, 0, OwnershipRule("roundrobin", 2), 0)
    # A different logical table in the same fused counter can opt into errors.
    with pytest.raises(RuntimeError, match="table 1, shard 0 lost 1 of 129"):
        counter.load_files(key_files, count_files, 1, OwnershipRule("roundrobin", 2), 0)
