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
import os
import shutil
from itertools import count, cycle, islice
from typing import Iterator, Optional, Union

import commons.checkpoint as checkpoint
import torch  # pylint: disable-unused-import
import torch.distributed as dist
from commons.checkpoint import get_unwrapped_module
from commons.pipeline.train_pipeline import (
    JaggedMegatronPrefetchTrainPipelineSparseDist,
    JaggedMegatronTrainNonePipeline,
    JaggedMegatronTrainPipelineSparseDist,
)
from commons.utils.gpu_timer import GPUTimer
from commons.utils.logger import print_rank_0
from commons.utils.perf import cal_hstu_flops, cal_mfu
from commons.utils.stringify import stringify_dict
from commons.utils.watchdog import watched_iter
from dynamicemb import DynamicEmbExclusiveAccess
from megatron.core import parallel_state
from model import RankingGR, RetrievalGR
from modules.metrics import RetrievalTaskMetricWithSampling
from utils import TrainerArgs


def evaluate(
    pipeline: Union[
        JaggedMegatronPrefetchTrainPipelineSparseDist,
        JaggedMegatronTrainNonePipeline,
        JaggedMegatronTrainPipelineSparseDist,
    ],
    stateful_metric_module: torch.nn.Module,
    trainer_args: TrainerArgs,
    eval_loader: torch.utils.data.DataLoader,
):
    eval_iter = 0
    torch.cuda.nvtx.range_push(f"#evaluate")
    max_eval_iters = trainer_args.max_eval_iters or len(eval_loader)
    max_eval_iters = min(max_eval_iters, len(eval_loader))
    # Limit the iterator to exactly max_eval_iters elements so that it
    # exhausts before (or together with) the loop.  This lets the
    # prefetch pipeline drain its internal batch queue naturally via
    # its _execute_all_batches / StopIteration mechanism — avoiding
    # stale eval batches leaking into the next training slice.
    iterated_eval_loader = islice(eval_loader, max_eval_iters)
    with torch.no_grad():
        while True:
            try:
                reporting_loss, _, (_, logits, labels, _) = pipeline.progress(
                    iterated_eval_loader
                )
            except StopIteration:
                break
            eval_iter += 1
            stateful_metric_module(logits, labels)
        # compute will reset the states
        if isinstance(stateful_metric_module, RetrievalTaskMetricWithSampling):
            retrieval_gr = get_unwrapped_module(pipeline._model)
            export_table_name = retrieval_gr.get_item_feature_table_name()
            eval_metric_dict, _, _ = stateful_metric_module.compute(
                *retrieval_gr._embedding_collection.export_local_embedding(
                    export_table_name
                ),
            )
        else:
            eval_metric_dict = stateful_metric_module.compute()
        dp_size = parallel_state.get_data_parallel_world_size()
    # TODO, fix the samples when there is incomplete batch
    print_rank_0(
        f"[eval] [eval {eval_iter * dp_size * trainer_args.eval_batch_size} users]:\n    "
        + stringify_dict(eval_metric_dict, prefix="Metrics", sep="\n    ")
    )
    torch.cuda.nvtx.range_pop()


def maybe_load_ckpts(
    ckpt_load_dir: str,
    model: Union[RankingGR, RetrievalGR],
    dense_optimizer: Optional[torch.optim.Optimizer] = None,
):
    if ckpt_load_dir == "":
        return

    assert os.path.exists(
        ckpt_load_dir
    ), f"ckpt_load_dir {ckpt_load_dir} does not exist"

    print_rank_0(f"Loading checkpoints from {ckpt_load_dir}")
    checkpoint.load(ckpt_load_dir, model, dense_optimizer=dense_optimizer)
    print_rank_0(f"Checkpoints loaded!!")


def save_ckpts(
    ckpt_save_dir: str,
    model: Union[RankingGR, RetrievalGR],
    dense_optimizer: Optional[torch.optim.Optimizer] = None,
):
    print_rank_0(f"Saving checkpoints to {ckpt_save_dir}")
    # No rank may touch an existing snapshot until every table is quiescent.
    with DynamicEmbExclusiveAccess(get_unwrapped_module(model), pg=dist.group.WORLD):
        failure = [None]
        if dist.get_rank() == 0:
            try:
                if os.path.exists(ckpt_save_dir):
                    shutil.rmtree(ckpt_save_dir)
                os.makedirs(ckpt_save_dir, exist_ok=True)
            except OSError as error:
                failure[0] = str(error)
        dist.broadcast_object_list(failure, src=0)
        if failure[0] is not None:
            raise OSError(f"Cannot prepare {ckpt_save_dir}: {failure[0]}")
        checkpoint.save(ckpt_save_dir, model, dense_optimizer=dense_optimizer)
    print_rank_0(f"Checkpoints saved!!")


def _training_slices(it: Iterator, steps: int, *intervals: int):
    """Limit lookahead to the next maintenance boundary, including short tails."""
    start = 0
    while start < steps:
        end = steps
        for interval in intervals:
            if interval and interval > 0:
                end = min(end, (start // interval + 1) * interval)
        yield end, islice(it, end - start)
        start = end


def _warm_up_data_parallel_collective() -> None:
    if not dist.is_available() or not dist.is_initialized():
        return

    warmup = torch.zeros(1, device=torch.cuda.current_device())
    dist.all_reduce(warmup, group=parallel_state.get_data_parallel_group())
    torch.cuda.synchronize()


def train_with_pipeline(
    pipeline: Union[
        JaggedMegatronPrefetchTrainPipelineSparseDist,
        JaggedMegatronTrainNonePipeline,
        JaggedMegatronTrainPipelineSparseDist,
    ],
    stateful_metric_module: torch.nn.Module,
    trainer_args: TrainerArgs,
    train_loader: torch.utils.data.DataLoader,
    eval_loader: torch.utils.data.DataLoader,
    dense_optimizer: torch.optim.Optimizer,
):
    gpu_timer = GPUTimer()
    max_train_iters = trainer_args.max_train_iters or len(train_loader)
    gpu_timer.start()
    last_td = 0
    # used to compute achieved flops/s
    ddp_seqlens = []
    ddp_num_contextuals = []
    ddp_num_candidates = []
    # using tensors on gpu to avoid d2h copy
    tokens_logged = torch.zeros(1).cuda().float()
    loss_logged = torch.zeros(1).cuda().float()
    # limit the number of iters to max_train_iters
    # we support max_train_iters > n_batches, i.e. multiple epochs
    train_loader_iter = islice(cycle(iter(train_loader)), max_train_iters)

    save_interval = trainer_args.ckpt_save_interval
    eval_interval = trainer_args.eval_interval
    start_iter = 0
    pipeline._model.train()
    _warm_up_data_parallel_collective()
    for end_step, batched_iterator in _training_slices(
        train_loader_iter, max_train_iters, save_interval, eval_interval
    ):
        # Run through StopIteration so the pipeline consumes every prefetched batch.
        for train_iter in watched_iter(count(start_iter), timeout=60, check_interval=1):
            profiling = train_iter < end_step and trainer_args.profile
            if profiling and train_iter == trainer_args.profile_step_start:
                dist.barrier(device_ids=[torch.cuda.current_device()])
                torch.cuda.profiler.start()
            if (
                trainer_args.profile
                and train_iter == trainer_args.profile_step_end
                and (train_iter < end_step or end_step == max_train_iters)
            ):
                torch.cuda.profiler.stop()
                dist.barrier(device_ids=[torch.cuda.current_device()])
            try:
                torch.cuda.nvtx.range_push(f"step {train_iter}")
                (
                    local_loss_sum,
                    global_tokens_step,
                    (
                        local_loss,
                        logits,
                        labels,
                        (ddp_seqlen, ddp_num_contextual, ddp_num_candidate),
                    ),
                ) = pipeline.progress(batched_iterator)
                ddp_seqlens.append(ddp_seqlen.view(-1))
                ddp_num_contextuals.append(ddp_num_contextual.view(-1))
                ddp_num_candidates.append(ddp_num_candidate.view(-1))
                tokens_logged += global_tokens_step
                loss_logged += local_loss_sum
                torch.cuda.nvtx.range_pop()
            except StopIteration:
                start_iter = train_iter
                torch.cuda.nvtx.range_pop()
                break
            # log
            is_log_step = (
                train_iter > 0 and (train_iter + 1) % trainer_args.log_interval == 0
            )
            if is_log_step:
                gpu_timer.stop()
                cur_td = gpu_timer.elapsed_time() - last_td
                hstu_config = get_unwrapped_module(pipeline._model)._hstu_config
                (
                    num_layers,
                    hidden_size,
                    num_heads,
                    dim_per_head,
                    is_causal,
                    residual,
                ) = (
                    hstu_config.num_layers,
                    hstu_config.hidden_size,
                    hstu_config.num_attention_heads,
                    hstu_config.kv_channels,
                    hstu_config.is_causal,
                    hstu_config.residual,
                )
                # Get DP process group to gather only from DP ranks (not TP duplicates)
                dp_pg = parallel_state.get_data_parallel_group()

                flops = cal_hstu_flops(
                    num_layers,
                    hidden_size,
                    num_heads,
                    dim_per_head,
                    seqlens=ddp_seqlens,
                    num_contextuals=ddp_num_contextuals,
                    num_candidates=ddp_num_candidates,
                    has_bwd=True,
                    is_causal=is_causal,
                    residual=residual,
                    dp_pg=dp_pg,
                )
                mfu = cal_mfu(
                    flops / cur_td / 1e9, world_size=dist.get_world_size(), dtype="bf16"
                )
                global_tokens = int(tokens_logged.item())
                torch.distributed.all_reduce(
                    loss_logged, group=parallel_state.get_data_parallel_group()
                )
                avg_loss = loss_logged.item() / global_tokens
                print_rank_0(
                    f"[train] [iter {train_iter}, tokens {global_tokens}, elapsed_time {cur_td:.2f} ms, achieved FLOPS {flops / cur_td / 1e9:.2f} TFLOPS, MFU {mfu:.2f}%]: loss {avg_loss:.6f}"
                )
                tokens_logged.zero_()
                loss_logged.zero_()
                ddp_seqlens = []
                ddp_num_contextuals = []
                ddp_num_candidates = []
                # Keep log-time collectives and metric bookkeeping out of the
                # next measured training interval.
                last_td = 0
                gpu_timer.start()
        if start_iter != end_step:
            raise RuntimeError(
                f"Pipeline stopped at step {start_iter}, expected {end_step}"
            )
        should_save = (
            save_interval and save_interval > 0 and end_step % save_interval == 0
        )
        should_evaluate = (
            eval_interval and eval_interval > 0 and end_step % eval_interval == 0
        )
        # Every input slice ends at a save, evaluation or training boundary.
        model = get_unwrapped_module(pipeline._model)
        with DynamicEmbExclusiveAccess(model, pg=dist.group.WORLD):
            if should_save:
                save_path = os.path.join(trainer_args.ckpt_save_dir, f"iter{end_step}")
                save_ckpts(save_path, pipeline._model, dense_optimizer)
            if should_evaluate:
                pipeline._model.eval()

        if should_evaluate:
            # Evaluation may use its own streams. Run it outside the scope.
            evaluate(
                pipeline,
                stateful_metric_module,
                trainer_args=trainer_args,
                eval_loader=eval_loader,
            )
            if end_step == max_train_iters:
                # Finish the final evaluation before communication teardown.
                with DynamicEmbExclusiveAccess(model, pg=dist.group.WORLD):
                    pipeline._model.train()
            else:
                pipeline._model.train()
