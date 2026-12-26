# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0
"""CPU gather for large reads from uniform, mapped backing tables."""

import os
from pathlib import Path

from dynamicemb_extensions import HostRowReader, host_read_pci_bus_id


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


def make_reader(storage, cache):
    cpus = gather_cores(storage._ptrs.device)
    if not cpus or (storage._host_read_mode == "auto" and len(cpus) < 28):
        return None
    return HostRowReader(
        [b.tensor() for b in storage._buffers],
        [b.tensor() for b in cache._buffers],
        cpus,
    )
