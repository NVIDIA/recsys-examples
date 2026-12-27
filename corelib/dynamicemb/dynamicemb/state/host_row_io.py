# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0
"""CPU gather and victim writeback for mapped host tables."""

import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import TYPE_CHECKING, Callable, Optional, Sequence

from dynamicemb.state.extendable_buffer import ExtendableBuffer
from dynamicemb_extensions import HostRowReader, host_read_pci_bus_id

if TYPE_CHECKING:
    from dynamicemb.state.mixed_dim_buffers import MixedDimBuffers


def gather_cores(device):
    """One worker per physical core permitted by the training process."""
    domain, bus, slot = host_read_pci_bus_id(device.index).lower().split(":")
    pci = f"{int(domain, 16):04x}:{bus}:{slot}"
    try:
        ranges = (Path("/sys/bus/pci/devices") / pci / "local_cpulist").read_text()
        local = set()
        for span in ranges.strip().split(","):
            ends = [int(v) for v in span.split("-")]
            local.update(range(ends[0], ends[-1] + 1))
    except (OSError, ValueError):
        return []
    cores = {}
    for cpu in sorted(local & os.sched_getaffinity(0)):
        topology = Path(f"/sys/devices/system/cpu/cpu{cpu}/topology")
        try:
            key = tuple(
                (topology / f).read_text() for f in ("physical_package_id", "core_id")
            )
        except OSError:
            # Without topology information leave the transfer to the GPU.
            return []
        cores.setdefault(key, cpu)
    return list(cores.values())[-28:]


class HostReader:
    """Reuse the native reader until either side changes its row mappings."""

    def __init__(self, sources: Sequence[ExtendableBuffer]):
        self._sources = sources
        self.mode = os.getenv("DYNAMICEMB_HOST_READ", "auto")
        if self.mode not in ("auto", "gpu", "cpu"):
            raise ValueError("DYNAMICEMB_HOST_READ must be auto, gpu or cpu")
        self.invalidate()

    def invalidate(self) -> None:
        self._reader = None
        self._cache_key = None

    def get_or_create(self, cache: "MixedDimBuffers") -> Optional[HostRowReader]:
        """Reuse the worker pool while the source and destination views are valid."""
        # A cache growth rebuilds its view even if its base address is unchanged.
        cache_key = (cache, cache.flat_tables_view())
        if self._cache_key != cache_key:
            cpus = gather_cores(cache.emb_dims.device)
            reader = None
            if cpus and (self.mode != "auto" or len(cpus) >= 28):
                reader = HostRowReader(
                    [source.tensor() for source in self._sources],
                    [cache.tensor(t) for t in range(cache.num_tables)],
                    cpus,
                )
            self._reader = reader
            self._cache_key = cache_key
        return self._reader


class HostWriteback:
    """One ordered background writer per backing allocation, across batches."""

    def __init__(
        self, destinations: Sequence[ExtendableBuffer], uniform_dims: bool, row_bytes: int
    ):
        # A worker must keep the HostVMMTensor owners alive until scatter finishes.
        self._destinations = destinations
        self.background = os.getenv("DYNAMICEMB_BACKGROUND_WRITEBACK") == "1"
        self._executor = None
        self._pending = None
        self.tables = []
        if uniform_dims:
            mode = os.getenv("DYNAMICEMB_HOST_WRITEBACK", "auto")
            if mode not in ("auto", "0", "1"):
                raise ValueError("DYNAMICEMB_HOST_WRITEBACK must be auto, 0 or 1")
            if mode == "1" or (mode == "auto" and row_bytes <= 512):
                self.tables = [buffer.tensor() for buffer in destinations]

    def refresh(self, table: int) -> None:
        if self.tables:
            self.tables[table] = self._destinations[table].tensor()

    def disable_background(self) -> None:
        # Exported views can outlive the next exchange and bypass wait().
        self.background = False
        self.wait()

    def wait(self) -> None:
        pending = self._pending
        if pending is not None:
            pending.result()
            if self._pending is pending:
                self._pending = None

    def submit(self, finish: Callable[[], None]) -> None:
        """Submit under the table gate after the exchange joined the previous writer."""
        if self._executor is None:
            self._executor = ThreadPoolExecutor(
                max_workers=1, thread_name_prefix="dynamicemb-writeback"
            )
        self._pending = self._executor.submit(self._run, finish)

    def _run(self, finish: Callable[[], None]) -> None:
        # The bound method retains the mappings even if the table is destroyed.
        finish()
