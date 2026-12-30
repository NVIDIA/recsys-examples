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
    """Order submissions on the host and device for one group of table operations.

    Each gate has its own lock and CUDA events. On exit the holder records an
    event on its stream. The next ordinary holder waits on that event before
    launching work. TableRuntime uses separate gates for table operations and
    in-place cache updates so placement and backward can run concurrently.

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
        self._access_done: Optional[torch.cuda.Event] = None
        self._producer_done: Optional[torch.cuda.Event] = None
        self._producer_is_size_read = False
        self._last_refill_stream: Optional[torch.cuda.Stream] = None

    def submit_table_size_read(self, collect_sizes: Callable[[], None]) -> torch.cuda.Event:
        """Queue key and row counts after the last producer, independently of refill."""
        with self._lock:
            stream = torch.cuda.current_stream()
            if self._producer_done is not None:
                stream.wait_event(self._producer_done)
            try:
                collect_sizes()
            finally:
                # Even a failed submission may have queued a copy to the shared CPU buffer.
                self._producer_done = stream.record_event()
                self._producer_is_size_read = True
            return self._producer_done

    def is_table_size_read_current(self, sizes_ready: torch.cuda.Event) -> bool:
        """Under the gate, check for intervening access or resampling, not GPU completion."""
        return self._producer_is_size_read and self._producer_done is sizes_ready

    @contextlib.contextmanager
    def __call__(self, *, refill_stream: Optional[torch.cuda.Stream] = None):
        with self._lock:
            stream = torch.cuda.current_stream(
                refill_stream.device if refill_stream is not None else None
            )
            # Reusing the refill stream orders its transfers without stalling placement.
            # Some PyTorch versions return False for both None == stream and None != stream.
            same_refill_stream = (
                refill_stream is not None and refill_stream == self._last_refill_stream
            )
            if self._last_refill_stream is not None and not same_refill_stream:
                # The last access joined both streams, but a later size read ran independently.
                if self._producer_is_size_read:
                    stream.wait_event(self._producer_done)
                stream.wait_event(self._access_done)
            elif self._producer_done is not None:
                stream.wait_event(self._producer_done)
            access_done = torch.cuda.Event()
            try:
                yield access_done
            finally:
                self._producer_is_size_read = False
                self._producer_done = stream.record_event(
                    access_done if refill_stream is None else None
                )
                self._last_refill_stream = refill_stream
                if refill_stream is not None:
                    # Joins fresh initialization and placement too. Ordinary
                    # table users (including erase and flush) wait for both.
                    refill_stream.wait_event(self._producer_done)
                    access_done.record(refill_stream)
                self._access_done = access_done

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
