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

"""Fair serialization of table submissions and CUDA completion points."""

import collections
import contextlib
import threading
from typing import Callable, ContextManager, Optional

import torch


class FairLock:
    """A lock that goes to the threads that wait for it in the order they came.

    ``threading.Lock`` is free for an instant between one holder letting go and the
    woken waiter -- which the system still has to schedule, some microseconds -- taking
    it, and a thread that is running can take it in that instant. A thread that lets
    go and asks again at once (a worker launching chunk after chunk) therefore wins
    every time and a waiter is kept out until the loop ends. Here ``release`` hands the
    lock to the first waiter *itself*, and the lock is never free while someone waits:
    whoever asks next joins the queue behind. With two parties -- one training thread,
    one erase worker -- each waits for at most the section the other is in.

    Not reentrant: a thread that asks for a lock it holds waits for itself.
    """

    def __init__(self) -> None:
        self._state = threading.Lock()  # guards the two fields below, held for a moment
        self._held = False
        # One lock per waiter, taken by it, opened by the thread that hands the lock over.
        self._waiters: "collections.deque[threading.Lock]" = collections.deque()

    def acquire(self) -> None:
        with self._state:
            if not self._held and not self._waiters:
                self._held = True
                return
            baton = threading.Lock()
            baton.acquire()
            self._waiters.append(baton)
        try:
            self._wait_for_hand_over(baton)
        except BaseException:
            # Interrupted while waiting. Still queued: leave the queue. Already handed
            # the lock: it is ours and we are not going to use it, so pass it on.
            with self._state:
                try:
                    self._waiters.remove(baton)
                    handed_over = False
                except ValueError:
                    handed_over = True
            if handed_over:
                self.release()
            raise

    def _wait_for_hand_over(self, baton: "threading.Lock") -> None:
        baton.acquire()

    def release(self) -> None:
        with self._state:
            if not self._held:
                raise RuntimeError("release of a lock that is not held")
            if self._waiters:
                # Still held, now by the first waiter: nobody can slip in between.
                self._waiters.popleft().release()
            else:
                self._held = False

    def locked(self) -> bool:
        return self._held

    def __enter__(self) -> "FairLock":
        self.acquire()
        return self

    def __exit__(self, *exc) -> None:
        self.release()


class TableAccessGate:
    """Mutual exclusion on the tables of one ``BatchedDynamicEmbeddingTablesV2``, host side
    and device side.

    A lock orders the *launches*, not the kernels: two threads that launch on two
    streams in lock order may still run out of that order on the device. So the
    holder, on leaving, records an event on the stream it launched on, and the next
    holder's stream waits for it before anything it launches. The kernels of the
    ordinary holders are then one chain on the device, in the order of the lock, while the
    streams of forward and backward (which never enter) are not part of it.

    The lock is held while launching, not while waiting for the device, and it is fair
    (:class:`FairLock`): a thread that waits for it is let in after the section that
    holds it, not after however many the other thread can run in a row. What the
    other thread has already queued on the device is bounded by the erase itself (see
    ``ERASE_MAX_CHUNKS_IN_FLIGHT``).

    ``gate()`` returns the context manager of one section; a section runs on, and
    orders, the current stream of the thread that enters it. Inclusive placement
    can also supply its ordered refill stream. The yielded event joins both
    streams for the batch consumer and subsequent ordinary holders.
    """

    def __init__(self) -> None:
        self._lock = FairLock()
        self._last_access: Optional[torch.cuda.Event] = None
        self._last_metadata: Optional[torch.cuda.Event] = None
        self._metadata_read: Optional[torch.cuda.Event] = None
        self._refill_stream: Optional[torch.cuda.Stream] = None

    exclusive_unique = True
    ordered_refill = True

    def read_metadata(self, submit: Callable[[], None]) -> torch.cuda.Event:
        """Order a metadata snapshot without joining or extending a value refill."""
        with self._lock:
            stream = torch.cuda.current_stream()
            # A failed unique can leave a prior read writing the same CPU buffer.
            previous = self._metadata_read
            if previous is None:
                previous = self._last_metadata
            if previous is not None:
                stream.wait_event(previous)
            try:
                submit()
            finally:
                snapshot = stream.record_event()
                self._metadata_read = snapshot
            return snapshot

    def snapshot_is_current(self, snapshot: torch.cuda.Event) -> bool:
        """Check under the gate, before another section can change the metadata."""
        return self._metadata_read is snapshot

    @contextlib.contextmanager
    def __call__(self, *, refill_stream: Optional[torch.cuda.Stream] = None):
        with self._lock:
            stream = torch.cuda.current_stream(
                refill_stream.device if refill_stream is not None else None
            )
            # Consecutive placements may pipeline metadata. The refill stream
            # orders backing reads and writes. Each batch pins its cache rows
            # until forward has consumed them and backward releases them.
            previous = (
                self._last_metadata
                if refill_stream is not None and refill_stream == self._refill_stream
                else self._last_access
            )
            # A snapshot covers the preceding metadata but not outstanding values.
            if self._metadata_read is not None:
                stream.wait_event(self._metadata_read)
                if previous is self._last_metadata:
                    previous = None
            if previous is not None:
                stream.wait_event(previous)
            ready = torch.cuda.Event()
            try:
                yield ready
            finally:
                self._metadata_read = None
                self._last_metadata = stream.record_event(
                    ready if refill_stream is None else None
                )
                self._refill_stream = refill_stream
                if refill_stream is None:
                    self._last_access = self._last_metadata
                else:
                    # Joins fresh initialization and metadata too. Ordinary
                    # table users (including erase and flush) wait for both.
                    refill_stream.wait_event(self._last_metadata)
                    ready.record(refill_stream)
                    self._last_access = ready

    def __reduce__(self):
        # A lock and an event belong to one process and one device; a copy of the
        # ``BatchedDynamicEmbeddingTablesV2`` (copy.deepcopy, pickle) starts with a gate of
        # its own.
        return (TableAccessGate, ())


def table_section(
    gate: Optional[Callable[..., ContextManager]],
    *,
    refill_stream: Optional[torch.cuda.Stream] = None,
) -> ContextManager:
    """Use the gate's ordered refill protocol only for a separate refill stream."""
    if gate is None:
        return contextlib.nullcontext()
    return gate() if refill_stream is None else gate(refill_stream=refill_stream)
