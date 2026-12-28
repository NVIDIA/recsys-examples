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

import logging
import os
import warnings
from collections import deque
from contextlib import contextmanager
from contextvars import ContextVar
from typing import List, Mapping, Optional, Set, Tuple

import torch
import torch.distributed as dist
from dynamicemb.batched_dynamicemb_tables import BatchedDynamicEmbeddingTablesV2
from dynamicemb.state.table_runtime import (
    exclusive_table_access,
    guard_checkpoint_load,
    propagate_rank_errors,
)
from dynamicemb_extensions import device_timestamp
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


def _select_checkpoint_tables(
    path: str, model: nn.Module, table_names: Optional[Mapping[str, List[str]]]
):
    """Return selected collection paths and this rank's checkpoint work."""
    collections = find_sharded_modules(model, "")
    if table_names is not None:
        if not isinstance(table_names, Mapping):
            raise TypeError("table_names must map collection paths to lists of table names")
        paths = {name for name, _, _ in collections}
        for name, names in table_names.items():
            if name not in paths:
                raise ValueError(
                    f"Unknown checkpoint collection {name!r}. Available paths: {sorted(paths)}"
                )
            if not isinstance(names, list) or not all(isinstance(t, str) for t in names):
                raise TypeError(f"table_names[{name!r}] must be a list of table names")

    selected_paths = []
    local_tables = []
    for name, _, collection in collections:
        if table_names is not None and (name not in table_names or not table_names[name]):
            continue
        # All ranks select the same collection, even when only some own its tables.
        selected_paths.append(name)
        directory = os.path.join(path, name)
        requested = set(table_names[name]) if table_names is not None else None
        for module in get_dynamic_emb_module(collection):
            selected = None
            if requested is not None:
                selected = [t for t in module.table_names if t in requested]
                if not selected:
                    continue
            local_tables.append((module, directory, selected))
    return sorted(selected_paths), local_tables


# Match model scopes even on ranks that own no local tables. Deciding whether
# to vote from the local table list would desynchronize the process group.
_active_model_access = ContextVar("dynamicemb_model_access", default=None)


@contextmanager
def DynamicEmbExclusiveAccess(model: nn.Module, pg: Optional[dist.ProcessGroup] = None):
    """Finish submitted table work and reserve the model's tables until exit.

    Finish the training pipeline first. All ranks in an explicit group must
    enter, including those without tables. Without a group entry is local.
    Keep the model structure, submitting thread and CUDA stream unchanged.
    """
    active = _active_model_access.get()
    if active is not None and active[0] is model and active[1] is pg:
        yield
        return

    def model_runtimes():
        # Discovery errors must also reach ranks without local tables.
        for module in get_dynamic_emb_module(model):
            yield module.runtime

    with exclusive_table_access(model_runtimes(), pg):
        token = _active_model_access.set((model, pg))
        try:
            yield
        finally:
            _active_model_access.reset(token)


# TODO: Now only support Row-Wise sharding, will support TW/TWRW in future.
# TODO: Currently, the dump and load functions enforce dumping and loading of all parameters of the optimizer.
#      This mechanism prevents users from controlling certain parameters of the optimizer.
#      In order to allow users to set optimizer parameters more flexibly in the future,
#      we need to add functionality for dumping and loading specific args,
#      allowing for more flexible configuration of optimizer arguments
def DynamicEmbDump(
    path: str,
    model: nn.Module,
    table_names: Optional[Mapping[str, List[str]]] = None,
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
    table_names : Optional[Mapping[str, List[str]]], optional
        Map full collection paths to lists of table names, e.g.
        ``{"model.embeddings": ["items"]}``. None selects all tables. An empty
        mapping selects none. Unknown collection paths raise ValueError.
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
    with DynamicEmbExclusiveAccess(model, pg):
        _dump_model(path, model, table_names, optim, counter, pg, allow_overwrite)


def _dump_model(path, model, table_names, optim, counter, pg, allow_overwrite):
    if isinstance(model, DMPCollection):
        mesh = model.device_mesh
        # Writers finish their shard-group votes before rejoining the parent.
        with propagate_rank_errors(pg, "replica dump"):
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
    with propagate_rank_errors(pg, "dump collection discovery"):
        paths, local_dumps = _select_checkpoint_tables(path, model, table_names)
    # Collection paths must agree. The tables owned locally can differ.
    all_paths = [None] * dist.get_world_size(pg)
    dist.all_gather_object(all_paths, paths, group=pg)
    if any(peer != paths for peer in all_paths):
        raise RuntimeError("DynamicEmb dump collection paths differ across ranks")
    if not paths:
        if table_names is None:
            warnings.warn("No sharded embedding collections to dump.", UserWarning)
        return

    # Finish checking the root on all ranks before anyone creates subdirectories.
    with propagate_rank_errors(pg, "dump directory preparation"):
        _prepare_dump_directory(path, allow_overwrite)
    with propagate_rank_errors(pg, "dump collection preparation"):
        for collection_path in paths:
            os.makedirs(os.path.join(path, collection_path), exist_ok=True)

    # Sample each rank's own clock once, just after the preparation vote.
    # Sampling between writes would skew later tables' ages by rank-local I/O
    # time. Keep collectives outside the loop so a failed writer can still vote.
    with propagate_rank_errors(pg, "checkpoint write"):
        if not local_dumps:
            return
        dump_timestamp = device_timestamp()
        for module, collection_dir, selected_tables in local_dumps:
            module._dump_local(
                collection_dir,
                optim=optim,
                counter=counter,
                table_names=selected_tables,
                dump_timestamp=dump_timestamp,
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
def DynamicEmbLoad(
    path: str,
    model: nn.Module,
    table_names: Optional[Mapping[str, List[str]]] = None,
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
    table_names : Optional[Mapping[str, List[str]]], optional
        Map full collection paths to lists of table names, e.g.
        ``{"model.embeddings": ["items"]}``. None selects all tables. An empty
        mapping selects none. Unknown collection paths raise ValueError.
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

    if pg is None:
        pg = dist.group.WORLD
    with DynamicEmbExclusiveAccess(model, pg):
        _load_model(path, model, table_names, optim, counter, pg)


def _load_model(path, model, table_names, optim, counter, pg):
    # Complete discovery on every rank before any table can be modified.
    with propagate_rank_errors(pg, "load preparation"):
        paths, local_loads = _select_checkpoint_tables(path, model, table_names)
        if (paths or table_names is None) and not os.path.exists(path):
            raise Exception("can't find path to load, path:", path)
        if not paths and table_names is None:
            warnings.warn("No sharded embedding collections to load.", UserWarning)

    # Local table counts and shard groups can differ. Only the model group
    # votes, after all local file reads, counter loads and device work.
    with guard_checkpoint_load((module.runtime for module, _, _ in local_loads), pg):
        for module, collection_dir, selected_tables in local_loads:
            module._load_local(collection_dir, optim, counter, selected_tables)
        if local_loads and torch.cuda.is_available():
            torch.cuda.synchronize()
