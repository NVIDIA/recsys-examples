#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Exercise the Triton callback ABI on a CPU with mock replay plugins.
set -euo pipefail

here="$(cd -- "$(dirname -- "$0")" && pwd)"
root=$(mktemp -d)
trap 'rm -rf -- "$root"' EXIT
cmake -S "$here" -B "$root/build" -DNVE_INSTALL_ROOT="$root"
cmake --build "$root/build" --parallel 2

for version in default 26.05; do
    mkdir -p "$root/$version/replay"
    "${CXX:-c++}" -std=c++17 -shared -fPIC -I"$here/../cpp_inference" -x c++ - \
        -o "$root/$version/replay/librecsys_nve_loader.so" <<'CPP'
#include "nve_loader_plugin.h"
#include <cstring>

extern "C" {
int live = 0;
void* last_loader = nullptr;
void* recsys_nve_loader_create_state(const char* dir, void* loader, int device,
                                     char*, std::size_t) noexcept {
  if (device != 3 || std::strcmp(dir, "/model/1") != 0) return nullptr;
  last_loader = loader;
  ++live;
  return &live;
}
void recsys_nve_loader_destroy_state(void*) noexcept { --live; }
}
CPP
done

for version in unset 26.10 26.05 invalid; do
    NVE_VERSION="$version" python3 - "$root" <<'PY'
import ctypes as c
import os
import sys

root = sys.argv[1]
if os.environ["NVE_VERSION"] == "unset":
    del os.environ["NVE_VERSION"]
version = os.getenv("NVE_VERSION")
hook = c.CDLL(root + "/build/libnve_init_hook.so")
init = hook.triton_pytorch_model_init
init.argtypes = [c.c_char_p, c.c_int]
init.restype = c.c_void_p
bind = hook.triton_pytorch_model_init_loader
bind.argtypes = [c.c_void_p, c.c_void_p, c.c_int]
finish = hook.triton_pytorch_model_fini
finish.argtypes = [c.c_void_p]
finish.restype = None

state = init(b"/model/1", 3)
if version == "invalid":
    assert not state and bind(state, 1, 3) != 0
    finish(state)
    sys.exit(0)

assert state
legacy = version == "26.05"
family = "26.05" if legacy else "default"
plugin = c.CDLL(root + "/" + family + "/replay/librecsys_nve_loader.so", mode=os.RTLD_NOLOAD)
live = c.c_int.in_dll(plugin, "live")
marker = c.c_void_p.in_dll(plugin, "last_loader")
assert live.value == int(legacy) and marker.value is None
for loader in (1, 2):
    assert bind(state, loader, 3) == 0
    assert live.value == (1 if legacy else loader)
    assert marker.value == (None if legacy else loader)
if not legacy:
    assert bind(state, 3, 4) != 0
    assert live.value == 2
finish(state)
assert live.value == 0
PY
done
echo "Triton NVE hook tests passed for both plugin families and error paths."
