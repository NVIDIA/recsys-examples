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

import inspect
import logging
import os
import warnings
from collections import deque
from functools import wraps
from typing import Dict, List, Optional, Set, Tuple

import torch
import torch.distributed as dist
from dynamicemb.batched_dynamicemb_tables import BatchedDynamicEmbeddingTablesV2
from dynamicemb.state.table_execution import collective_phase, drain_tables
from torch import nn
from torchrec.distributed.embedding import ShardedEmbeddingCollection
from torchrec.distributed.embeddingbag import ShardedEmbeddingBagCollection
from torchrec.distributed.model_parallel import DMPCollection, get_unwrapped_module


def find_sharded_modules(
    module: nn.Module, path: str = ""
) -> List[Tuple[str, str, nn.Module]]:
    sharded_modules: List[Tuple[str, str, nn.Module]] = []
    stack: deque[Tuple[nn.Module, str, str]] = deque(
        [(module, path + "model", "model")]
    )

    while stack:
        current_module, current_path, current_name = stack.pop()
        current_module = get_unwrapped_module(current_module)
        if isinstance(
            current_module, (ShardedEmbeddingCollection, ShardedEmbeddingBagCollection)
        ):
            sharded_modules.append((current_path, current_name, current_module))
        else:
            for name, child in current_module.named_children():
                child_path = current_path + ("." if current_path else "") + name
                stack.append((child, child_path, name))
    return sharded_modules


def check_emb_collection_modules(
    module: nn.Module,
    ret_list: List[nn.Module],
    visited: Optional[Set[int]] = None,
):
    if visited is None:
        visited = set()

    mid = id(module)
    if mid in visited:
        return
    visited.add(mid)

    if isinstance(module, BatchedDynamicEmbeddingTablesV2):
        ret_list.append(module)
        return

    if isinstance(module, nn.Module):
        # Follow TorchRec/DynamicEmb internal attributes.
        # _lookups is stored as a plain Python list (not nn.ModuleList) so
        # nn.Module.children() cannot discover it — traverse it explicitly.
        for attr in ("_lookups", "_emb_modules", "_emb_module"):
            child = getattr(module, attr, None)
            if child is None:
                continue
            if isinstance(child, (list, nn.ModuleList)):
                for item in child:
                    check_emb_collection_modules(item, ret_list, visited)
            else:
                check_emb_collection_modules(child, ret_list, visited)

        # Recurse into nn.Module children so we can traverse through
        # wrapper modules (DMP / DDP / Float16Module) that are not
        # covered by the private attributes above.
        for child in module.children():
            check_emb_collection_modules(child, ret_list, visited)


def get_dynamic_emb_module(model: nn.Module) -> List[nn.Module]:
    dynamic_emb_module_list: List[nn.Module] = []
    check_emb_collection_modules(model, dynamic_emb_module_list)
    return dynamic_emb_module_list


def DynamicEmbDrain(model: nn.Module, pg: Optional[dist.ProcessGroup] = None) -> None:
    """Finish submitted DynamicEmb work after the caller drains its pipeline.

    An outstanding forward or backward raises instead of blocking. This does
    not flush cache rows. By default only this rank participates. With an
    explicit process group every rank must call, including ranks with no tables.
    """
    drain_tables(get_dynamic_emb_module(model), pg)


def _model_maintenance(*, distributed=False):
    """Preflight the entire model once, before the first table or file changes."""
    def decorate(fn):
        signature = inspect.signature(fn)

        @wraps(fn)
        def checked(*args, **kwargs):
            bound = signature.bind(*args, **kwargs)
            modules = get_dynamic_emb_module(bound.arguments["model"])
            pg = bound.arguments.get("pg")
            if distributed and pg is None:
                pg = dist.group.WORLD
            drain_tables(modules, pg)
            for module in modules:
                module._execution.precheck_depth += 1
            try:
                return fn(*args, **kwargs)
            finally:
                for module in modules:
                    module._execution.precheck_depth -= 1

        return checked
    return decorate


# TODO: Now only support Row-Wise sharding, will support TW/TWRW in future.
# TODO: Currently, the dump and load functions enforce dumping and loading of all parameters of the optimizer.
#      This mechanism prevents users from controlling certain parameters of the optimizer.
#      In order to allow users to set optimizer parameters more flexibly in the future,
#      we need to add functionality for dumping and loading specific args,
#      allowing for more flexible configuration of optimizer arguments
@_model_maintenance(distributed=True)
def DynamicEmbDump(
    path: str,
    model: nn.Module,
    table_names: Optional[Dict[str, List[str]]] = None,
    optim: Optional[bool] = False,
    counter: Optional[bool] = False,
    pg: dist.ProcessGroup = dist.group.WORLD,
    allow_overwrite: bool = False,
) -> None:
    """
    Dump the distributed weights and corresponding optimizer states of dynamic embedding tables from the model to the filesystem.
    The weights of the dynamic embedding table will be stored in each EmbeddingCollection or EmbeddingBagCollection folder.
    The name of the collection is the path of the torch module within the model, with the input module defined as str of model.

    Each dynamic embedding table will be stored as a key binary file and a value binary file, where the dtype of the key is int64_t,
    and the dtype of the value is the table's own ``embedding_dtype`` (float32, float16 or bfloat16) -- values are stored at the
    precision the table holds them at, not widened to float32. Each optimizer state is also treated as a dynamic embedding table,
    stored at the optimizer's state precision: the table's ``embedding_dtype``, except row-wise Adagrad's accumulator, which
    defaults to float32 (see ``optimizer_state_dtype``).

    The value files carry no header, so the per-table meta JSON records ``embedding_dtype``, ``embedding_dim`` and
    ``optim_state_dtype``; :func:`DynamicEmbLoad` reads the files by them. A checkpoint written before those keys existed is read
    as float32 with the row width recovered from the value file's size.

    Parameters
    ----------
    path : str
        The main folder for weight files.
    model : nn.Module
        The model containing dynamic embedding tables.
    table_names : Optional[Dict[str, List[str]]], optional
        A dictionary specifying which embedding collection and which table to dump. The key is the name of the embedding collection,
        and the value is a list of dynamic embedding table names within that collection. Defaults to None.
    optim : Optional[bool], optional
        Whether to dump the optimizer states. Defaults to False.
    counter : Optional[bool], optional
        Whether to dump the embedding admission counter table. Defaults to False.
    pg : Optional[dist.ProcessGroup], optional
        The process group used to control the communication scope in the dump. Defaults to None.

    Under TorchRec 2D sparse parallelism -- ``model`` is a ``DMPCollection`` -- every
    replica names its files by its own shard, so the replicas would write the same
    files. The first replica writes them and the others wait for it at ``pg``. Run
    ``DMPCollection.sync`` and ``DynamicEmbReplicaSync.sync`` right before, so that
    the first replica's rows are the model's.

    Returns
    -------
    None
    """

    if pg is None:
        pg = dist.group.WORLD
    if isinstance(model, DMPCollection):
        mesh = model.device_mesh
        # Writers finish their shard-group votes before rejoining the parent.
        with collective_phase(pg, "replica dump"):
            if dist.get_rank(mesh.get_group("replicate")) == 0:
                DynamicEmbDump(
                    path,
                    get_unwrapped_module(model),
                    table_names=table_names,
                    optim=optim,
                    counter=counter,
                    pg=mesh.get_group("shard"),
                    allow_overwrite=allow_overwrite,
                )
        return

    # A discovery error must reach the peers before they exchange paths.
    with collective_phase(pg, "dump collection discovery"):
        collections_list = find_sharded_modules(model, "")
        paths = sorted(name for name, _, _ in collections_list)
    # Collection paths must agree. The tables owned locally can differ.
    all_paths = [None] * dist.get_world_size(pg)
    dist.all_gather_object(all_paths, paths, group=pg)
    if any(peer != paths for peer in all_paths):
        raise RuntimeError("DynamicEmb dump collection paths differ across ranks")
    if not paths:
        warnings.warn("No sharded embedding collections to dump.", UserWarning)
        return

    # Finish checking the root on all ranks before anyone creates subdirectories.
    with collective_phase(pg, "dump directory preparation"):
        _prepare_dump_directory(path, allow_overwrite)
    with collective_phase(pg, "dump collection preparation"):
        for collection_path in paths:
            os.makedirs(os.path.join(path, collection_path), exist_ok=True)

    # No collectives in the loop. An error creating a later table's directory
    # or writing a shard still reaches the same vote on every rank.
    with collective_phase(pg, "checkpoint write"):
        for collection_path, _, current_collection_module in collections_list:
            full_collection_path = os.path.join(path, collection_path)
            current_dynamic_emb_module_list = get_dynamic_emb_module(
                current_collection_module
            )
            table_names_to_dump = (
                table_names.get(collection_path, None) if table_names else None
            )
            for dynamic_emb_module in current_dynamic_emb_module_list:
                dynamic_emb_module.dump(
                    full_collection_path,
                    optim=optim,
                    counter=counter,
                    table_names=table_names_to_dump,
                    pg=pg,
                )
        if torch.cuda.is_available():
            torch.cuda.synchronize()


def _prepare_dump_directory(path, allow_overwrite):
    if not os.path.exists(path):
        try:
            os.makedirs(path, exist_ok=True)
        except Exception as e:
            raise Exception("can't build path:", path) from e
    else:
        if os.path.isdir(path):
            if not os.listdir(path):
                pass
            elif not allow_overwrite:
                raise Exception(
                    f"DynamicEmb Cannot dump to {path} because it already contains files, "
                    "as it may cause overwriting of existing files with the same name."
                )
            else:
                logging.warning(f"DynamicEmb Overwriting existing files in {path}")
        else:
            raise Exception(f"The path '{path}' exists and is not a directory.")


# TODO: Now only support Row-Wise sharding, will support TW/TWRW in future.
# TODO: Currently, the dump and load functions enforce dumping and loading of all parameters of the optimizer.
#      This mechanism prevents users from controlling certain parameters of the optimizer.
#      In order to allow users to set optimizer parameters more flexibly in the future,
#      we need to add functionality for dumping and loading specific args,
#      allowing for more flexible configuration of optimizer arguments
@_model_maintenance(distributed=True)
def DynamicEmbLoad(
    path: str,
    model: nn.Module,
    table_names: Optional[List[str]] = None,
    optim: bool = False,
    counter: bool = False,
    pg: dist.ProcessGroup = dist.group.WORLD,
):
    """
    Load the distributed weights and corresponding optimizer states of dynamic embedding tables from the filesystem into the model.

    Each dynamic embedding table will be stored as a key binary file and a value binary file, where the dtype of the key is int64_t,
    and the dtype of the value is the table's own ``embedding_dtype``. Each optimizer state is also treated as a dynamic embedding
    table, stored at the optimizer's state precision: the table's ``embedding_dtype``, except row-wise Adagrad's accumulator,
    which defaults to float32 (see ``optimizer_state_dtype``).

    The value files are read at the precision and row width the per-table meta JSON records (``embedding_dtype`` /
    ``embedding_dim`` / ``optim_state_dtype``). A checkpoint written before those keys existed is read as float32 with the row
    width recovered from the value file's size. A dim that disagrees with the runtime table is an error; a differing precision is
    converted on load, with a warning.

    Parameters
    ----------
    path : str
        The main folder for weight files.
    model : nn.Module
        The model containing dynamic embedding tables.
    table_names : Optional[Dict[str, List[str]]], optional
        A dictionary specifying which embedding collection and which table to load. The key is the name of the embedding collection,
        and the value is a list of dynamic embedding table names within that collection. Defaults to None.
    optim : bool, optional
        Whether to load the optimizer states. Defaults to False.
    counter : bool, optional
        Whether to load the embedding admission counter table. Defaults to False.
    pg : Optional[dist.ProcessGroup], optional
        The process group used to control the communication scope in the load. Defaults to None.

    Under TorchRec 2D sparse parallelism every replica loads the files of its own
    shard, so all replicas hold the same rows afterwards; tell a
    ``DynamicEmbReplicaSync`` with ``mark_synced`` that they agree.

    Returns
    -------
    None
    """

    if not os.path.exists(path):
        raise Exception("can't find path to load, path:", path)

    collections_list: List[Tuple[str, str, nn.Module]] = find_sharded_modules(model, "")
    if len(collections_list) == 0:
        warnings.warn(
            "Input model don't have any TorchREC ShardedEmbeddingCollection or ShardedEmbeddingBagCollection module, can't load any embedding tables from filesystem!",
            UserWarning,
        )
        return

    for _, current_collection in enumerate(collections_list):
        (
            collection_path,
            _,
            current_collection_module,
        ) = current_collection
        full_collection_path = os.path.join(path, collection_path)
        current_dynamic_emb_module_list = get_dynamic_emb_module(
            current_collection_module
        )

        for dynamic_emb_module in current_dynamic_emb_module_list:
            table_names_to_load = (
                table_names.get(collection_path, None) if table_names else None
            )

            dynamic_emb_module.load(
                full_collection_path,
                optim=optim,
                counter=counter,
                table_names=table_names_to_load,
                pg=pg,
            )

    if torch.cuda.is_available():
        torch.cuda.synchronize()

    return
