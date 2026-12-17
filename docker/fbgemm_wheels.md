# FBGEMM wheels for the recommender examples

The project image installs two wheels built for its NGC PyTorch base. The
`fbgemm_gpu` wheel provides TorchRec operators, including the prefix sum used
to build jagged offsets. `fbgemm_gpu_hstu` (imported as `hstu`) includes the
Blackwell CuTe DSL package and native attention operators for export and
contextual tokens. The default HSTU build uses BF16 for the native Blackwell path.

Use wheels built from this revision. The original v26.11 HSTU wheel omitted
the Blackwell package and its native CUDA extension targeted Ampere and Hopper.

Both project wheels now contain generic `sm_100` cubins. CUDA can run those cubins on SM100
and GB300 (SM103). Architecture-specific `sm_100a` cubins, such as those in the
upstream `fbgemm_gpu` 1.8.0 cu130 wheel, require SM100.
See [NVIDIA's Blackwell compatibility guide](https://docs.nvidia.com/cuda/blackwell-compatibility-guide/index.html#application-compatibility-on-blackwell-architecture).

## Install

Use the project image directly or install the two wheels for your CPU
architecture in an environment matching the image's PyTorch, CUDA and Python
builds. The default base is `nvcr.io/nvidia/pytorch:26.07-py3` (CUDA 13.3,
Python 3.12). Keep the matching TorchRec and CUTLASS DSL dependencies.
Replace earlier wheels even if they have the same package version.

```bash
python3 -m pip install --no-deps --force-reinstall \
  wheelhouse/fbgemm_gpu-*.whl wheelhouse/fbgemm_gpu_hstu-*.whl
```

## Build or verify a wheel

From the repository root, export the same artifacts used by the image.
Build on a native Linux x86_64 or aarch64 worker with Docker BuildKit.
Neither target needs a GPU or the Triton build.

```bash
git submodule update --init --recursive third_party/FBGEMM
for target in fbgemm_wheel hstu_wheel; do
  docker buildx build -f docker/Dockerfile --target "$target" \
    --output type=local,dest=wheelhouse .
done
```

Both builds use `cuobjdump` to check for generic `sm_100` cubins in the
packaged FBGEMM prefix-sum library and HSTU extension. The HSTU check also
verifies that the CuTe code is present. Recheck a downloaded wheel with
`python3 docker/check_fbgemm_wheel.py path/to/wheel.whl` in the CUDA image.

When building HSTU outside Docker in the matching CUDA development
environment, use `bash docker/build_hstu_wheel.sh wheelhouse`. It applies the
project's Blackwell changes in a temporary directory and leaves the submodule
unchanged. To reduce compiler memory use, lower `HSTU_BUILD_JOBS` (default 4).

With the wheels installed in the project image, exercise the TorchRec prefix
sum and HSTU forward and backward kernels on GB300 from the repository root.

```bash
python3 -m pytest -q examples/hstu/test/hstu_attn/test_fbgemm_hstu_smoke.py
```
