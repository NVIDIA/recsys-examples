# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Run with torchrun or srun, one process per GPU, on two or more GPUs."""

import os
import sys
import warnings
from functools import partial
from unittest.mock import patch

import torch
import torch.distributed as dist
import torchrec
from dynamicemb import (
    DynamicEmbInitializerArgs,
    DynamicEmbInitializerMode,
    DynamicEmbTableOptions,
    EmbOptimType,
    get_table_value_bytes,
)
from dynamicemb.planner import (
    DynamicEmbeddingShardingPlanner,
    DynamicEmbParameterConstraints,
)
from dynamicemb.shard import DynamicEmbeddingBagCollectionSharder, quiesce
from dynamicemb.shard.hier_output_dist import _OutputFunction
from fbgemm_gpu.split_embedding_configs import SparseType
from torchrec.distributed.model_parallel import DistributedModelParallel
from torchrec.distributed.planner import Topology
from torchrec.distributed.sharding.rw_sequence_sharding import RwSequenceEmbeddingDist
from torchrec.distributed.types import ShardingType
from torchrec.modules.embedding_configs import PoolingType

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "benchmark"))
from benchmark_utils import init_distributed  # noqa: E402


def model(
    use_index_dedup,
    output_dist,
    weighted,
    device,
    world_size,
    local_size,
    embedding_dim,
    output_dtype,
    *,
    mean=True,
    shared_feature=False,
    other_dim=None,
    clipping=False,
):
    tables = [
        torchrec.EmbeddingBagConfig(
            name="shared",
            feature_names=["a", "b"],
            embedding_dim=embedding_dim,
            num_embeddings=65536,
            pooling=PoolingType.SUM,
        ),
        torchrec.EmbeddingBagConfig(
            name="other",
            feature_names=["c", "a"] if shared_feature else ["c"],
            embedding_dim=other_dim if other_dim is not None else embedding_dim,
            num_embeddings=65536,
            pooling=PoolingType.MEAN if mean else PoolingType.SUM,
        ),
    ]
    ebc = torchrec.EmbeddingBagCollection(
        tables=tables, is_weighted=weighted, device=torch.device("meta")
    )
    constraints = {
        table.name: DynamicEmbParameterConstraints(
            sharding_types=[ShardingType.ROW_WISE.value],
            enforce_hbm=True,
            use_dynamicemb=True,
            dynamicemb_options=DynamicEmbTableOptions(
                global_hbm_for_values=get_table_value_bytes(
                    table, EmbOptimType.SGD, world_size
                ),
                dist_type="roundrobin",
                initializer_args=DynamicEmbInitializerArgs(
                    mode=DynamicEmbInitializerMode.DEBUG
                ),
                output_dist=output_dist,
                output_dist_capacity=65536,
            ),
        )
        for table in tables
    }
    sharder = DynamicEmbeddingBagCollectionSharder(
        use_index_dedup=use_index_dedup,
        fused_params={
            "optimizer": EmbOptimType.SGD,
            "learning_rate": 1.0,
            "output_dtype": output_dtype,
            "gradient_clipping": clipping,
            "max_gradient": 0.05,
        },
    )
    planner = DynamicEmbeddingShardingPlanner(
        topology=Topology(
            world_size=world_size, local_world_size=local_size, compute_device="cuda"
        ),
        constraints=constraints,
    )
    plan = planner.collective_plan(ebc, [sharder], dist.group.WORLD)
    return DistributedModelParallel(
        module=ebc, device=device, sharders=[sharder], plan=plan
    )


def batch(rank, weighted, device, long_bag=False, weighted_mean=False):
    # Input features are permuted. Key 7 repeats within bags, across ranks,
    # and in the two features sharing a table. Each feature has empty bags.
    keys = [7, 7, rank, rank + 17, 7, 7, 3, 3, 7, 3, rank, 7, 7, 7, 4]
    lengths = [0, 3, 1, 1, 2, 0, 3, 0, 1, 2, 0, 2]
    if long_bag:
        # Exercise the cooperative bag sum and the backward's heavy-key partials.
        keys.extend([7] * 1024)
        lengths[-1] += 1024
    weights = None
    if weighted:
        i = torch.arange(len(keys), device=device)
        # Keep the weighted MEAN divisor nonzero in nonempty bags. All-SUM
        # collections also exercise signed and zero weights.
        weights = ((1 + i % 4) * 0.25) if weighted_mean else ((i % 5 - 2) * 0.5)
    return torchrec.KeyedJaggedTensor.from_lengths_sync(
        keys=["c", "a", "b"],
        values=torch.tensor(keys, device=device),
        lengths=torch.tensor(lengths, dtype=torch.int32, device=device),
        weights=weights,
    )


def check(
    weighted,
    embedding_dim,
    output_dtype,
    rank,
    world_size,
    local_size,
    device,
    *,
    mean=True,
    shared_feature=False,
):
    make_model = partial(
        model,
        weighted=weighted,
        device=device,
        world_size=world_size,
        local_size=local_size,
        embedding_dim=embedding_dim,
        output_dtype=output_dtype,
        mean=mean,
        shared_feature=shared_feature,
    )
    make_batch = partial(batch, rank, weighted, device, weighted_mean=weighted and mean)
    # Disabling index dedup selects owner pooling even with a hierarchical window.
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        reference = make_model(False, "hierarchical")
    assert any("output_dist_capacity" in str(w.message) for w in caught)
    local, hierarchical = [
        make_model(True, mode) for mode in ("torchrec", "hierarchical")
    ]
    models = (reference, local, hierarchical)
    # Owner pooling rounds each rank's partial bag before reduce-scatter.
    # Requester pooling rounds the full bag after the reduction.
    rtol = max(1e-5, 2 * torch.finfo(output_dtype.as_dtype()).eps)
    with (
        patch.object(_OutputFunction, "forward", wraps=_OutputFunction.forward) as fwd,
        patch.object(
            _OutputFunction, "backward", wraps=_OutputFunction.backward
        ) as bwd,
        patch.object(
            RwSequenceEmbeddingDist,
            "forward",
            autospec=True,
            side_effect=RwSequenceEmbeddingDist.forward,
        ) as row_exchange,
    ):
        for step in range(3):
            # Long-bag accumulation is exercised by the FP32 and unweighted
            # tests. Keep weighted low-precision comparisons below overflow.
            long_bag = step == 1 and (not weighted or output_dtype == SparseType.FP32)
            inputs = partial(make_batch, long_bag=long_bag)

            expected = reference(inputs())
            assert (fwd.call_count, row_exchange.call_count) == (step, step)
            local_output = local(inputs())
            assert (fwd.call_count, row_exchange.call_count) == (step, step + 1)
            hier_output = hierarchical(inputs())
            assert (fwd.call_count, row_exchange.call_count) == (step + 1, step + 1)
            assert hierarchical.module._direct_hier_input == (not shared_feature)
            # Inspect the rows reaching the kernel. MEAN normalization can
            # promote the public output to FP32 after pooling.
            assert fwd.call_args.args[1].dtype == output_dtype.as_dtype()
            outputs = (expected, local_output, hier_output)
            # The long bag adds 1,026 rows. Serial and tiled FP32 sums can
            # differ by order 1,026 * eps even with identical lookup rows.
            step_rtol = (
                max(rtol, 1026 * torch.finfo(torch.float32).eps) if long_bag else rtol
            )
            for actual in outputs[1:]:
                assert actual.keys() == expected.keys()
                torch.testing.assert_close(
                    actual.values(), expected.values(), atol=1e-4, rtol=step_rtol
                )
            grad = torch.arange(expected.values().numel(), device=device).reshape_as(
                expected.values()
            )
            if output_dtype != SparseType.FP32:
                # Increasing row values avoid cancellation between owners.
                # Scale the heavy step so FP16 sums stay finite and each
                # small repeated BF16 gradient is exactly representable.
                grad = -(1 + grad % 2).float()
                if long_bag:
                    grad /= 1024
            elif weighted and not mean:
                grad = (grad + rank + step) % 7 - 3
            else:
                # The long bag repeats the same updated row 1024 times. Keep
                # each column's SGD contributions consistently signed across
                # ranks and features, so cancellation cannot dominate the
                # comparison between different FP32 summation orders.
                sign = 1 - 2 * (grad % 2)
                grad = sign * (1 + (grad + rank + step) % 5)
            grad = grad.to(expected.values().dtype)
            for out in outputs:
                out.values().backward(grad)
            assert (
                fwd.call_count == bwd.call_count == row_exchange.call_count == step + 1
            )
        for m in models:
            m.eval()
        with torch.no_grad():
            outputs = [m(make_batch()) for m in models]
            for actual in outputs[1:]:
                torch.testing.assert_close(
                    actual.values(), outputs[0].values(), atol=1e-4, rtol=rtol
                )
            assert fwd.call_count == row_exchange.call_count == 3
    quiesce(hierarchical)


def check_owner_fallbacks(rank, world_size, local_size, device):
    make_model = partial(
        model,
        weighted=False,
        device=device,
        world_size=world_size,
        local_size=local_size,
        embedding_dim=32,
        output_dtype=SparseType.FP32,
    )
    for options in ({"other_dim": 48}, {"clipping": True}):
        owner = make_model(False, "torchrec", **options)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            fallback = make_model(True, "hierarchical", **options)
        assert any("using owner-pooled distribution" in str(w.message) for w in caught)
        for _ in range(2):
            reference = owner(batch(rank, False, device))
            actual = fallback(batch(rank, False, device))
            assert actual.keys() == reference.keys()
            torch.testing.assert_close(actual.values(), reference.values())
            assert not any(
                s._local_pooling for s in fallback.module._embedding_shardings
            )
            for output in (reference, actual):
                output.values().sum().backward()

    # Variable stride is a per-batch decision. Compare the keys reaching the
    # owner (including duplicates) and its batch metadata after both waits.
    def variable_batch():
        features = ["a", "b", "c"]
        return torchrec.KeyedJaggedTensor.from_lengths_sync(
            keys=features,
            lengths=torch.tensor([2, 1, 1, 0, 2, 1], dtype=torch.int32, device=device),
            values=torch.tensor([7, 7, rank, 3, 7, 7, rank], device=device),
            stride_per_key_per_rank=[[1], [2], [3]],
            inverse_indices=(
                features,
                torch.tensor([[0, 0, 0], [0, 1, 0], [0, 1, 2]], device=device),
            ),
        )

    def owner_input(network):
        ebc = network.module
        ctx = ebc.create_context()
        features = ebc.input_dist(ctx, variable_batch()).wait().wait()[0]
        assert ctx.sharding_contexts[0].variable_batch_per_feature
        return features

    expected = owner_input(make_model(False, "torchrec"))
    for mode in ("torchrec", "hierarchical"):
        candidate = make_model(True, mode)
        actual = owner_input(candidate)
        assert all(s._local_pooling for s in candidate.module._embedding_shardings)
        assert actual.keys() == expected.keys()
        assert actual.stride_per_key_per_rank() == expected.stride_per_key_per_rank()
        torch.testing.assert_close(actual.lengths(), expected.lengths())
        torch.testing.assert_close(actual.values(), expected.values())


if __name__ == "__main__":
    rank, world_size, local_rank, local_size = init_distributed()
    assert world_size >= 2
    device = torch.device("cuda", local_rank)
    for weighted, embedding_dim, output_dtype, mean, shared_feature in (
        (False, 32, SparseType.FP32, True, False),
        (True, 32, SparseType.FP32, False, False),
        (True, 32, SparseType.FP32, True, False),
        (False, 32, SparseType.FP16, True, False),
        (False, 32, SparseType.BF16, True, False),
        (True, 32, SparseType.FP16, True, False),
        (True, 32, SparseType.BF16, True, False),
        (False, 32, SparseType.FP32, True, True),
        # 40 int4 vectors require a second tile in sum_long_bags.
        (False, 160, SparseType.FP32, True, False),
    ):
        check(
            weighted,
            embedding_dim,
            output_dtype,
            rank,
            world_size,
            local_size,
            device,
            mean=mean,
            shared_feature=shared_feature,
        )
    check_owner_fallbacks(rank, world_size, local_size, device)
    dist.destroy_process_group()
    if rank == 0:
        print("Pooled communication parity and owner fallback checks passed.")
