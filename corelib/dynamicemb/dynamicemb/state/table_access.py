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
    """Serialize table operations across CUDA streams."""

    def __init__(self) -> None:
        self._lock = FairLock()
        self._producer_done: Optional[torch.cuda.Event] = None
        self._producer_is_size_read = False

    def submit_table_size_read(self, collect_sizes: Callable[[], None]) -> torch.cuda.Event:
        """Queue key and row counts after the last producer."""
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
    def __call__(self):
        with self._lock:
            stream = torch.cuda.current_stream()
            if self._producer_done is not None:
                stream.wait_event(self._producer_done)
            done = torch.cuda.Event()
            try:
                yield done
            finally:
                done.record(stream)
                self._producer_done = done
                self._producer_is_size_read = False

    def __reduce__(self):
        # A lock and an event belong to one process and one device; a copy of the
        # ``BatchedDynamicEmbeddingTablesV2`` (copy.deepcopy, pickle) starts with a gate of
        # its own.
        return (TableAccessGate, ())


def table_section(gate: Optional[Callable[..., ContextManager]]) -> ContextManager:
    return contextlib.nullcontext() if gate is None else gate()
