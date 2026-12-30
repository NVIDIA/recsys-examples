# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0

"""Batch lifetimes, table access and maintenance for DynamicEmb."""

from collections import deque
from contextlib import ExitStack, contextmanager, nullcontext
from threading import Lock, get_ident
from typing import TYPE_CHECKING, Callable, Deque, Iterable, Iterator, List, Optional

import torch
import torch.distributed as dist

from .storage_layout import StorageLayout
from .table_access import TableAccessGate

if TYPE_CHECKING:
    from dynamicemb.async_erase import AsyncEraser, EraseHandle
    from dynamicemb.lookup.embedding_batch import BatchPlacement, EmbeddingBatch
    from dynamicemb.lookup.prefetch import PrefetchState
    from dynamicemb.lookup.prefetch_executor import PrefetchConfig, PrefetchStreams


class TableRuntime:
    """Shared state of one table module with a single training submitter.

    A queued batch still needs a forward. An active batch has been taken
    over by forward and must finish its no-grad read or backward update.
    """

    # Only the failure path needs to arbitrate between the worker and submitter.
    _failure_lock = Lock()

    def __init__(
        self,
        storage_layout: StorageLayout,
        device_id: int,
        writeback_waits: Iterable[Callable[[], None]] = (),
        *,
        prefetch_config: Optional["PrefetchConfig"],
        prefetch_streams: Optional["PrefetchStreams"],
    ):
        self.device_id = device_id
        self._writeback_waits = tuple(writeback_waits)
        self.prefetch_config = prefetch_config
        self.prefetch_streams = prefetch_streams
        self._prefetch_queue: Deque["PrefetchState"] = deque()
        self._hbm_direct = storage_layout.hbm_direct
        self._allows_multiple_forwards = not storage_layout.placement_in_forward
        # Placement and erase share the table gate. Pinned cache rows can
        # receive optimizer updates independently of a later prefetch.
        self.table_gate = TableAccessGate()
        self.cache_backward_gate = (
            TableAccessGate() if storage_layout.local_inclusive else nullcontext
        )
        self._num_active_batches = 0
        self._error = None
        self._erase_handles: List["EraseHandle"] = []
        self._exclusive_owner = None
        self._exclusive_stream = None

    @property
    def has_failed(self) -> bool:
        return self._error is not None

    def raise_if_failed(self) -> None:
        if self._error is not None:
            raise RuntimeError(
                f"DynamicEmb table failed: {self._error}"
            ) from self._error

    def record_failure(self, error: BaseException) -> None:
        with self._failure_lock:
            if self._error is None:
                self._error = error

    @contextmanager
    def guard_submission(self) -> Iterator[None]:
        """Reject a failed table and retain the first error during submission."""
        self.raise_if_failed()
        try:
            yield
        except BaseException as error:
            self.record_failure(error)
            raise

    @property
    def num_queued_batches(self) -> int:
        return len(self._prefetch_queue)

    @property
    def num_active_batches(self) -> int:
        return self._num_active_batches

    def enqueue_prefetch(self, state: "PrefetchState") -> None:
        self._prefetch_queue.append(state)

    def peek_prefetch(self) -> Optional["PrefetchState"]:
        return self._prefetch_queue[0] if self._prefetch_queue else None

    @contextmanager
    def consume_prefetch(self, device: torch.device) -> Iterator["PrefetchState"]:
        """Transfer the oldest batch only after a successful stream handoff."""
        state = self._prefetch_queue[0]
        with self.guard_submission():
            stream = torch.cuda.current_stream(device)
            state.wait_on(stream)
            state.record_stream(stream)
            self._prefetch_queue.popleft()
            self._num_active_batches += 1
            yield state

    def finish_batch(
        self, unique_batch: "EmbeddingBatch", placement: Optional["BatchPlacement"]
    ) -> None:
        """Submit pin releases after the last read or update, then retire the batch."""
        if not self._num_active_batches:
            raise RuntimeError("DynamicEmb has no active batch to finish.")
        if placement is not None:
            # Only direct HBM can rehash pinned slots. Keep the lookup and
            # decrement together, but let cache unpins overlap later prefetches.
            with self.table_access() if self._hbm_direct else nullcontext():
                placement.release_pins(unique_batch)
        self._num_active_batches -= 1

    def check_submission_allowed(self) -> None:
        self.raise_if_failed()
        if self.has_exclusive_access:
            raise RuntimeError(
                "Cannot submit training or async erase during exclusive table access"
            )

    def validate_forward(self) -> None:
        self.check_submission_allowed()
        if self.num_active_batches and not self._allows_multiple_forwards:
            raise RuntimeError(
                "Generic DynamicEmb updates a private copy of the entire row. "
                "Complete the previous backward before the next training forward."
            )

    def table_access(
        self, *, include_cache_backward: bool = False, refill_stream=None
    ):
        """Order table work on the current stream, reusing a drained exclusive scope.

        Flush and eval also join cache updates. Only placement can overlap a
        previous refill by providing the ordered refill stream.
        """
        if self.has_exclusive_access:
            self._check_exclusive_owner()
            return nullcontext()
        if include_cache_backward:
            if refill_stream is not None:
                raise ValueError("Access to updated cache rows must wait for refill")
            return self._acquire_both_gates()
        return self.table_gate(refill_stream=refill_stream)

    @contextmanager
    def _acquire_both_gates(self):
        # Acquire in table-first order and release in reverse order.
        with self.table_gate() as ready, self.cache_backward_gate():
            yield ready

    def submit_erase(
        self,
        eraser: "AsyncEraser",
        work: Callable[[torch.Tensor], None],
        stream: torch.cuda.Stream,
    ) -> "EraseHandle":
        """Check prior erases before enqueueing, then retain every submitted job."""
        if self._erase_handles:
            # done() also queries the CUDA event. Keep the full list for the
            # exclusive wait if a worker or device error interrupts the scan.
            with self.guard_submission():
                self._erase_handles = [
                    handle for handle in self._erase_handles if not handle.done()
                ]
        self.check_submission_allowed()
        handle = eraser.submit(work, stream, guard=self.guard_submission)
        self._erase_handles.append(handle)
        return handle

    def _wait_for_background_work(self) -> None:
        """Join all producers outside the gate, even after one of them fails."""
        handles, self._erase_handles = self._erase_handles, []
        for handle in handles:
            try:
                handle.wait()
            except Exception as error:
                self.record_failure(error)

        for wait in self._writeback_waits:
            try:
                wait()
            except Exception as error:
                self.record_failure(error)

    @property
    def has_exclusive_access(self) -> bool:
        return self._exclusive_owner is not None

    def _check_exclusive_owner(self) -> None:
        if (
            self._exclusive_owner != get_ident()
            or self._exclusive_stream != torch.cuda.current_stream()
        ):
            raise RuntimeError(
                "Exclusive access must stay on its owning thread and CUDA stream"
            )

    @contextmanager
    def _hold_table_gate(self):
        """Reserve a table after the outermost wait has completed."""
        with self.table_gate():
            self._exclusive_stream = torch.cuda.current_stream()
            self._exclusive_owner = get_ident()
            try:
                yield
            finally:
                self._exclusive_owner = None
                self._exclusive_stream = None


@contextmanager
def propagate_rank_errors(pg, operation):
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


@contextmanager
def guard_checkpoint_load(runtimes: Iterable[TableRuntime], pg):
    """Keep all local submission guards active through the group result."""
    # A peer may have failed after other shards were already overwritten.
    # Even ranks with no local shards must vote once, outside the table loop.
    with ExitStack() as guards, propagate_rank_errors(pg, "checkpoint load"):
        for runtime in dict.fromkeys(runtimes):
            guards.enter_context(runtime.guard_submission())
        yield


def wait_for_table_work(runtimes: Iterable[TableRuntime]) -> List[TableRuntime]:
    """Wait once per device and return only runtimes not already reserved."""
    pending = []
    for runtime in dict.fromkeys(runtimes):
        if runtime.has_exclusive_access:
            runtime._check_exclusive_owner()
            runtime.raise_if_failed()
        else:
            pending.append(runtime)

    num_queued_batches = sum(r.num_queued_batches for r in pending)
    num_active_batches = sum(r.num_active_batches for r in pending)
    # Waiting on a future forward/backward would deadlock the submitter.
    if (num_queued_batches or num_active_batches) and not any(
        r.has_failed for r in pending
    ):
        raise RuntimeError(
            f"DynamicEmb exclusive access needs {num_queued_batches} forward(s) and "
            f"{num_active_batches} backward(s). "
            "Finish the training pipeline before maintenance."
        )

    devices = {}
    for runtime in pending:
        devices.setdefault(runtime.device_id, []).append(runtime)
        runtime._wait_for_background_work()
    for device, device_runtimes in devices.items():
        try:
            torch.cuda.synchronize(device=device)
        except Exception as error:
            for runtime in device_runtimes:
                runtime.record_failure(error)
    for runtime in pending:
        runtime.raise_if_failed()
    return pending


@contextmanager
def exclusive_table_access(runtimes: Iterable[TableRuntime], pg=None):
    """Wait outside the gates, then reserve every table before the group vote."""
    with ExitStack() as stack:
        with propagate_rank_errors(pg, "exclusive access"):
            # Discover the tables inside the vote, including on empty ranks.
            for runtime in wait_for_table_work(runtimes):
                stack.enter_context(runtime._hold_table_gate())
        yield
