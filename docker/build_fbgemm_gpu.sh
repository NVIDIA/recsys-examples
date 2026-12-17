#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0
# Run in the isolated FBGEMM build stage of the NGC PyTorch image.
set -Eeuo pipefail

mkdir -p "${1:?usage: build_fbgemm_gpu.sh WHEEL_DIR}"
wheel_dir="$(cd "$1" && pwd)"
readonly fbgemm_tag=v1.8.0
readonly fbgemm_source=/workspace/deps/fbgemm
readonly torch_tensor_body=/usr/local/lib/python3.12/dist-packages/torch/include/ATen/core/TensorBody.h

torch_tensor_body_backup=
backup_ready=false

restore_tensor_body() {
  local exit_status="$1"
  trap - EXIT
  set +e

  if [[ "${backup_ready}" == true ]]; then
    cp -p -- "${torch_tensor_body_backup}" "${torch_tensor_body}" || exit_status=1
    cmp -s -- "${torch_tensor_body_backup}" "${torch_tensor_body}" || exit_status=1
  fi
  if [[ -n "${torch_tensor_body_backup}" ]]; then
    rm -f -- "${torch_tensor_body_backup}" || exit_status=1
  fi

  exit "${exit_status}"
}
trap 'restore_tensor_body "$?"' EXIT

# FBGEMM v1.8 passes -D options through setup.py, which scikit-build 1.x
# forwards to setuptools instead of CMake. Match the last working CI build.
python3 -m pip install --no-cache-dir setuptools-git-versioning==3.2.2 scikit-build==0.19.1
# v1.8.0-rc1 points at the same commit. Fetch only the release tag so
# setuptools-git-versioning always derives 1.8.0.
git clone --recursive --no-tags --depth 1 --branch "${fbgemm_tag}" \
  https://github.com/pytorch/FBGEMM.git "${fbgemm_source}"
test "$(git -C "${fbgemm_source}" rev-parse HEAD)" = \
  99a76f4ed785d2d00579eae5fd45440a1242d657

cd "${fbgemm_source}/fbgemm_gpu"
torch_tensor_body_backup="$(mktemp /tmp/TensorBody.h.fbgemm-build.XXXXXX)"
cp -p -- "${torch_tensor_body}" "${torch_tensor_body_backup}"
backup_ready=true

test "$(grep -Fc 'return at::Tensor(std::forward<Args>(args)...);' "${torch_tensor_body}")" -eq 1
test "$(grep -Fc 'return repr_type(std::forward<Args>(args)...);' "${torch_tensor_body}")" -eq 0
sed -i \
  's@return at::Tensor(std::forward<Args>(args)\.\.\.);@return repr_type(std::forward<Args>(args)...);@' \
  "${torch_tensor_body}"
test "$(grep -Fc 'return at::Tensor(std::forward<Args>(args)...);' "${torch_tensor_body}")" -eq 0
test "$(grep -Fc 'return repr_type(std::forward<Args>(args)...);' "${torch_tensor_body}")" -eq 1

# Use generic 10.0 cubins. The architecture-specific 10.0a cubins in
# the upstream x86_64 wheel cannot be used on GB300 (10.3).
archs="8.0 9.0a 10.0"
if [[ "$(uname -m)" == x86_64 ]]; then
  archs+=" 12.0"
  # Bound the number of concurrent nvcc processes on the x86 CI workers.
  export CMAKE_BUILD_PARALLEL_LEVEL="${FBGEMM_BUILD_JOBS:-12}"
fi
python3 setup.py bdist_wheel --build-target=default --build-variant=cuda \
  --package_channel=release \
  -DTORCH_CUDA_ARCH_LIST="$archs"
cp dist/fbgemm_gpu-1.8.0-*.whl "$wheel_dir/"
