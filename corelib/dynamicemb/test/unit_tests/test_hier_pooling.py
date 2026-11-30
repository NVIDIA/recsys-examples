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
from dynamicemb.shard.hier_output_dist import _PooledOutputFunction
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
            feature_names=["c"],
            embedding_dim=embedding_dim,
            num_embeddings=65536,
            pooling=PoolingType.SUM if weighted else PoolingType.MEAN,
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


def batch(rank, weighted, device, long_bag=False):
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
        weights = (torch.arange(len(keys), device=device).float() % 5 - 2) * 0.5
    return torchrec.KeyedJaggedTensor.from_lengths_sync(
        keys=["c", "a", "b"],
        values=torch.tensor(keys, device=device),
        lengths=torch.tensor(lengths, dtype=torch.int32, device=device),
        weights=weights,
    )


def check(weighted, embedding_dim, output_dtype, rank, world_size, local_size, device):
    # Disabling index dedup selects owner pooling even with a hierarchical window.
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        reference = model(
            False,
            "hierarchical",
            weighted,
            device,
            world_size,
            local_size,
            embedding_dim,
            output_dtype,
        )
    assert any("output_dist_capacity" in str(w.message) for w in caught)
    local, hierarchical = [
        model(
            True,
            mode,
            weighted,
            device,
            world_size,
            local_size,
            embedding_dim,
            output_dtype,
        )
        for mode in ("torchrec", "hierarchical")
    ]
    models = (reference, local, hierarchical)
    # Owner pooling rounds each rank's partial bag before reduce-scatter.
    # Requester pooling rounds the full bag after the reduction.
    rtol = max(1e-5, 2 * torch.finfo(output_dtype.as_dtype()).eps)
    with (
        patch.object(
            _PooledOutputFunction, "forward", wraps=_PooledOutputFunction.forward
        ) as fwd,
        patch.object(
            _PooledOutputFunction, "backward", wraps=_PooledOutputFunction.backward
        ) as bwd,
        patch.object(
            RwSequenceEmbeddingDist,
            "forward",
            autospec=True,
            side_effect=RwSequenceEmbeddingDist.forward,
        ) as row_exchange,
    ):
        for step in range(3):
            inputs = partial(batch, rank, weighted, device, long_bag=(step == 1))

            expected = reference(inputs())
            assert (fwd.call_count, row_exchange.call_count) == (step, step)
            local_output = local(inputs())
            assert (fwd.call_count, row_exchange.call_count) == (step, step + 1)
            hier_output = hierarchical(inputs())
            assert (fwd.call_count, row_exchange.call_count) == (step + 1, step + 1)
            # Inspect the rows reaching the kernel. MEAN normalization can
            # promote the public output to FP32 after pooling.
            assert fwd.call_args.args[1].dtype == output_dtype.as_dtype()
            outputs = (expected, local_output, hier_output)
            # The long bag adds 1,026 rows. Serial and tiled FP32 sums can
            # differ by order 1,026 * eps even with identical lookup rows.
            step_rtol = (
                max(rtol, 1026 * torch.finfo(torch.float32).eps) if step == 1 else rtol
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
                if step == 1:
                    grad /= 1024
            elif weighted:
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
            outputs = [m(batch(rank, weighted, device)) for m in models]
            for actual in outputs[1:]:
                torch.testing.assert_close(
                    actual.values(), outputs[0].values(), atol=1e-4, rtol=rtol
                )
            assert fwd.call_count == row_exchange.call_count == 3
    quiesce(hierarchical)


if __name__ == "__main__":
    rank, world_size, local_rank, local_size = init_distributed()
    assert world_size >= 2
    for weighted, embedding_dim, output_dtype in (
        (False, 32, SparseType.FP32),
        (True, 32, SparseType.FP32),
        (False, 32, SparseType.FP16),
        (False, 32, SparseType.BF16),
        # 40 int4 vectors require a second tile in sum_long_bags.
        (False, 160, SparseType.FP32),
    ):
        check(
            weighted,
            embedding_dim,
            output_dtype,
            rank,
            world_size,
            local_size,
            torch.device("cuda", local_rank),
        )
    dist.destroy_process_group()
    if rank == 0:
        print(
            "Pooled communication and both deduplicated row paths passed mixed SUM/MEAN and weighted SUM."
        )
