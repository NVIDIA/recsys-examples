#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0
# Build the same HSTU wheel for the image and standalone CI artifacts.
set -euo pipefail

docker_dir="$(cd "$(dirname "$0")" && pwd)"
fbgemm="${docker_dir}/../third_party/FBGEMM"
package=fbgemm_gpu/experimental/hstu
if [[ ! -f "$fbgemm/external/cutlass/include/cutlass/cutlass.h" ]]; then
  echo "Initialize third_party/FBGEMM and its CUTLASS submodule first." >&2
  exit 1
fi
mkdir -p "${1:?usage: build_hstu_wheel.sh WHEEL_DIR}"
wheel_dir="$(cd "$1" && pwd)"

# The upstream build generates sources under src/. Keep the checkout clean and
# exclude artifacts from previous builds with different kernel selections.
work="$(mktemp -d)"
trap 'rm -rf -- "$work"' EXIT
mkdir -p "$work/$package"
ln -s "$fbgemm/external" "$work/external"
tar -C "$fbgemm/$package" --exclude=build --exclude=dist --exclude=instantiations \
    --exclude='*.egg-info' --exclude='*.so' -cf - . | tar -C "$work/$package" -xf -
cd "$work/$package"
GIT_CEILING_DIRECTORIES="$work" git apply "$docker_dir/hstu-blackwell.patch"

# 10.0 selects the CuTe package and the portable sm_100 native path for
# exported and contextual attention on both 10.0 and 10.3 devices.
archs="8.0 9.0 10.0"
if [[ "$(uname -m)" == x86_64 ]]; then
  archs+=" 12.0"
fi
# Keep the SM89 instantiations. The host dispatch references them even when
# compiling only for SM100 with HSTU_DISABLE_120 enabled.
# Each CUDA job can use 8-9 GiB of host memory.
HSTU_ARCH_LIST="${HSTU_ARCH_LIST:-$archs}" \
HSTU_DISABLE_86OR89=FALSE \
HSTU_DISABLE_120=TRUE \
HSTU_DISABLE_ARBITRARY=TRUE \
HSTU_DISABLE_LOCAL=TRUE \
HSTU_DISABLE_RAB=TRUE \
HSTU_DISABLE_DRAB=TRUE \
HSTU_DISABLE_FP16="${HSTU_DISABLE_FP16:-TRUE}" \
MAX_JOBS="${HSTU_BUILD_JOBS:-4}" \
python3 -m pip wheel --no-build-isolation --no-deps --wheel-dir "$work" .
python3 "$docker_dir/check_fbgemm_wheel.py" "$work"/fbgemm_gpu_hstu-*.whl
cp "$work"/fbgemm_gpu_hstu-*.whl "$wheel_dir/"
