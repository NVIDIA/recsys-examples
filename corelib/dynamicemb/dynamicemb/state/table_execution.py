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
        self.active = 0
        self.error = None
        self.erases = []
        self.maintenance_depth = 0
        self.prechecked = 0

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

    def check_forward(self, layout):
        self.check()
        if self.active and not (layout.caching or layout.hbm_direct):
            raise RuntimeError(
                "Generic DynamicEmb updates a private copy of the entire row. "
                "Complete the previous backward before the next training forward."
            )

    def track_erase(self, handle):
        # Drop completed jobs, remembering errors even if the caller lost its handle.
        previous, self.erases = self.erases, [handle]
        for job in previous:
            try:
                if not job.done():
                    self.erases.append(job)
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
    queued = sum(len(m._prefetch_states) for m in tables)
    active = sum(m._execution.active for m in tables)
    # Waiting on a future forward/backward would deadlock the submitter.
    if (queued or active) and not any(m._execution.error for m in tables):
        raise RuntimeError(
            f"DynamicEmb drain needs {queued} forward(s) and {active} backward(s). "
            "Finish the training pipeline before maintenance."
        )
    devices = {}
    for module in tables:
        ex = module._execution
        devices.setdefault(module.device_id, ex)
        # No table lock here. The erase worker still takes it for each chunk.
        jobs, ex.erases = ex.erases, []
        waits = [job.wait for job in jobs]
        waits.extend(module._writeback_waits())
        for wait in waits:
            try:
                wait()
            except Exception as error:
                ex.fail(error)
    for device, ex in devices.items():
        try:
            torch.cuda.synchronize(device=device)
        except Exception as error:
            ex.fail(error)
    for module in tables:
        module._execution.check()


def maintenance(method=None, *, shard_collective=False):
    """An outer model-level call can cover all of its per-table calls."""

    if method is None:
        return lambda fn: maintenance(fn, shard_collective=shard_collective)
    signature = inspect.signature(method)

    @wraps(method)
    def wrapped(self, *args, **kwargs):
        ex = self._execution
        if ex.maintenance_depth:
            return method(self, *args, **kwargs)
        if not ex.prechecked:
            # Standalone dump/load already use the shard barrier. A local
            # incremental dump remains local unless the caller requests a group.
            pg = signature.bind(self, *args, **kwargs).arguments.get("pg")
            if dist.is_initialized() and (shard_collective or pg is not None):
                if self._shard_pg is not None:
                    pg = self._shard_pg
                elif pg is None:
                    pg = dist.group.WORLD
            drain_tables([self], pg)
        ex.maintenance_depth += 1
        try:
            with ex.gate():
                return method(self, *args, **kwargs)
        finally:
            ex.maintenance_depth -= 1

    return wrapped
