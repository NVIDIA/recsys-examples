# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0

"""Submission and completion for one group of embedding tables."""

import inspect
from contextlib import contextmanager
from functools import wraps

import torch
import torch.distributed as dist

from .table_access import TableAccessGate, table_section


class TableExecution:
    """One training submitter, with ordered erase and writeback workers.

    The module owns the prefetch queue. Count only batches taken over by
    forward, including generic tables whose rows are never pinned.
    """

    def __init__(self):
        self.gate = TableAccessGate()
        self._num_active_batches = 0
        self.error = None
        self.erase_handles = []
        self.maintenance_depth = 0
        self.precheck_depth = 0

    def check(self):
        if self.error is not None:
            raise RuntimeError(f"DynamicEmb table failed: {self.error}") from self.error

    def fail(self, error):
        if self.error is None:
            self.error = error

    @contextmanager
    def submission(self):
        """Only enter once a failure can strand pins, rows or a consumed batch."""
        self.check()
        try:
            yield
        except BaseException as error:
            self.fail(error)
            raise

    @property
    def num_active_batches(self) -> int:
        return self._num_active_batches

    def begin_batch(self) -> None:
        """Forward has taken this batch out of the prefetch queue."""
        self._num_active_batches += 1

    def finish_batch(self) -> None:
        """The last update or no-grad read and any pin releases are submitted."""
        if not self._num_active_batches:
            raise RuntimeError("DynamicEmb has no active batch to finish.")
        self._num_active_batches -= 1

    def check_forward(self, layout):
        self.check()
        if self.num_active_batches and not (layout.caching or layout.hbm_direct):
            raise RuntimeError(
                "Generic DynamicEmb updates a private copy of the entire row. "
                "Complete the previous backward before the next training forward."
            )

    def track_erase(self, handle):
        # Drop completed jobs, remembering errors even if the caller lost its handle.
        previous, self.erase_handles = self.erase_handles, [handle]
        for job in previous:
            try:
                if not job.done():
                    self.erase_handles.append(job)
            except Exception as error:
                self.fail(error)
        self.check()
        return handle

    @contextmanager
    def values(self, cache):
        if self.maintenance_depth:
            yield
            return
        with self.gate(), table_section(getattr(cache, "value_gate", None)):
            yield


@contextmanager
def collective_phase(pg, operation):
    """Vote after local work, before any rank can enter the next collective."""
    if pg is None:
        yield
        return
    error = None
    try:
        yield
    except Exception as exc:
        error = exc
    device = torch.cuda.current_device() if dist.get_backend(pg) == "nccl" else "cpu"
    failed = torch.tensor(int(error is not None), device=device)
    dist.all_reduce(failed, group=pg)
    if error is not None:
        raise error
    if failed.item():
        raise RuntimeError(f"DynamicEmb {operation} failed on another rank")


def drain_tables(modules, pg=None):
    # Even ranks with no local tables vote before a checkpoint can change.
    with collective_phase(pg, "drain"):
        _drain_local(modules)


def _drain_local(modules):
    """Join every producer before synchronizing its device, even after an error."""
    tables = [m for m in dict.fromkeys(modules) if not m._execution.maintenance_depth]
    num_queued_batches = sum(len(m._prefetch_states) for m in tables)
    num_active_batches = sum(m._execution.num_active_batches for m in tables)
    # Waiting on a future forward/backward would deadlock the submitter.
    if (num_queued_batches or num_active_batches) and not any(
        m._execution.error for m in tables
    ):
        raise RuntimeError(
            f"DynamicEmb drain needs {num_queued_batches} forward(s) and "
            f"{num_active_batches} backward(s). "
            "Finish the training pipeline before maintenance."
        )
    devices = {}
    for module in tables:
        execution = module._execution
        devices.setdefault(module.device_id, execution)
        # No table lock here. The erase worker still takes it for each chunk.
        jobs, execution.erase_handles = execution.erase_handles, []
        waits = [job.wait for job in jobs]
        waits.extend(module._writeback_waits())
        for wait in waits:
            try:
                wait()
            except Exception as error:
                execution.fail(error)
    for device, execution in devices.items():
        try:
            torch.cuda.synchronize(device=device)
        except Exception as error:
            execution.fail(error)
    for module in tables:
        module._execution.check()


def maintenance(method=None, *, shard_collective=False):
    """An outer model-level call can cover all of its per-table calls."""

    if method is None:
        return lambda fn: maintenance(fn, shard_collective=shard_collective)
    signature = inspect.signature(method)

    @wraps(method)
    def wrapped(self, *args, **kwargs):
        execution = self._execution
        if execution.maintenance_depth:
            return method(self, *args, **kwargs)
        if not execution.precheck_depth:
            # Standalone dump/load already use the shard barrier. A local
            # incremental dump remains local unless the caller requests a group.
            pg = signature.bind(self, *args, **kwargs).arguments.get("pg")
            if dist.is_initialized() and (shard_collective or pg is not None):
                if self._shard_pg is not None:
                    pg = self._shard_pg
                elif pg is None:
                    pg = dist.group.WORLD
            drain_tables([self], pg)
        execution.maintenance_depth += 1
        try:
            with execution.gate():
                return method(self, *args, **kwargs)
        finally:
            execution.maintenance_depth -= 1

    return wrapped
