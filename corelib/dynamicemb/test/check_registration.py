# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0

"""Check the training test lists without importing CUDA or running launchers."""

import shlex
import sys
from pathlib import Path
from string import Template


def launcher_tests(script):
    # Launchers use literal paths or simple assignments such as DIR=... and
    # TEST=$DIR/test_example.py. Inspect all branches, including multi-GPU runs.
    variables = {"SCRIPT_DIR": str(script.parent)}
    for line in script.read_text().replace("\\\n", " ").splitlines():
        args = shlex.split(line, comments=True)
        if len(args) == 1:
            name, sep, value = args[0].partition("=")
            if sep and name.isidentifier() and "$(" not in value:
                variables[name] = Template(value).safe_substitute(variables)
        while args and ("=" in args[0] or args[0] == "exec"):
            args.pop(0)
        if not args or args[0] not in {"pytest", "torchrun", "python", "python3"}:
            continue
        for arg in args[1:]:
            path = Template(arg).safe_substitute(variables).split("::", 1)[0]
            if path.endswith(".py"):
                yield Path(path)


def check_registration(entries):
    discovered = set(Path("test").rglob("test_*.py"))
    # Top-level shell scripts also include separate CPU and inference builds.
    discovered.update(Path("test/unit_tests").rglob("test_*.sh"))
    registered = set(entries)
    for script in entries:
        if script.suffix == ".sh" and script.is_file():
            registered.update(launcher_tests(script))

    missing = discovered - registered
    stale = {path for path in registered if not path.is_file()}
    if missing or stale:
        for path in sorted(missing):
            print(f"Unregistered test: {path}", file=sys.stderr)
        for path in sorted(stale):
            print(f"Missing test file: {path}", file=sys.stderr)
        raise SystemExit("Check test/unit_test.sh and its launchers.")


if __name__ == "__main__":
    check_registration(set(map(Path, sys.argv[1:])))
