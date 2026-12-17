# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0

"""Check the built wheel itself, without loading torch or requiring a GPU."""

import subprocess
import sys
import tempfile
from pathlib import Path
from zipfile import ZipFile


def check_wheel(wheel: Path) -> None:
    with ZipFile(wheel) as archive, tempfile.TemporaryDirectory() as work:
        if wheel.name.startswith("fbgemm_gpu_hstu-"):
            archive.getinfo("hstu/hstu_blackwell/hstu_ops_gpu.py")
            library = "hstu/fbgemm_gpu_experimental_hstu.so"
        elif wheel.name.startswith("fbgemm_gpu-"):
            library = "fbgemm_gpu/fbgemm_gpu_sparse_async_cumsum.so"
        else:
            raise ValueError(f"Unexpected wheel {wheel}")

        binary = archive.extract(library, work)
        if wheel.name.startswith("fbgemm_gpu_hstu-"):
            # Linking a shared library can succeed even if the host dispatcher
            # refers to a kernel specialization omitted by the code generator.
            undefined = subprocess.check_output(
                ["nm", "-D", "-C", "--undefined-only", binary], text=True
            )
            for symbol in undefined.splitlines():
                if "run_hstu_" in symbol:
                    raise RuntimeError(f"Unresolved HSTU kernel in {library}: {symbol}")
        listing = subprocess.check_output(
            ["cuobjdump", "--list-elf", binary], text=True
        )
        # Match the full suffix. sm_100a is specific to SM100 and fails on SM103.
        if not any(line.endswith(".sm_100.cubin") for line in listing.splitlines()):
            raise RuntimeError(f"{wheel.name} lacks generic sm_100 code in {library}")
        print(f"Verified sm_100 in {wheel.name} ({library})")


if __name__ == "__main__":
    (path,) = sys.argv[1:]
    check_wheel(Path(path))
