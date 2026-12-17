# HSTU KV-Cache AOTI End-to-End Build and Run Guide

This guide expands the quick workflow in [README.md](./README.md). It follows the current repo layout for exporting `hstu_gr_ranking_kvcache_model`, replaying `export_test_dump`, and serving the exported package with Triton Server.

The default workflow uses the repository's NVE 26.10. To run the legacy
workflow, set `NVE_VERSION=26.05` before export and pass it to the native replay
and Triton processes. See [NVE support](./README.md#nve-support).

## Build

### Step 1: Build and Install Custom Ops Used by HSTU Inference

The HSTU model inference relies on these custom torch ops:

1. DynamicEmb inference ops
2. HSTU runtime ops from the C++ demo build
3. Paged KV-cache ops from `examples/commons`
4. FBGEMM shared libraries
5. KV-cache manager ops from `corelib/recsys_kvcache_manager`

The Python package variants are built and installed by `docker/Dockerfile`. The commands below show the AOTI-oriented torch binding builds that are also performed by the Docker image.

```bash
# DynamicEmb ops
cd ${REPO}/corelib/dynamicemb
mkdir -p torch_binding_build && cd torch_binding_build
cmake .. && make -j

# KV-cache manager ops
cd ${REPO}/corelib/recsys_kvcache_manager/
mkdir -p build && cd build
cmake .. && make -j
```

The HSTU runtime op and paged KV-cache ops from `examples/commons` are built in `inference_aoti/cpp_inference` together with the C++ replay executables in step 3.

Expected outputs:

```text
${REPO}/corelib/dynamicemb/torch_binding_build/inference_emb_ops.so
${REPO}/corelib/recsys_kvcache_manager/build/kvcache_manager_ops.so
```

### Step 2: Run Python Export for KV-Cache AOTI

Run the export workflow from the HSTU directory:

```bash
set -euo pipefail
cd "${HSTU_DIR}"

export NVE_INSTALL_ROOT=/opt/nve
nve_family=default
if [[ "${NVE_VERSION:-}" == 26.05 ]]; then nve_family=26.05; fi
export PYTHONPATH="${NVE_INSTALL_ROOT}/${nve_family}/python:${REPO}/examples:${HSTU_DIR}"
export DYNAMICEMB_OPS_LIB_DIR="${REPO}/corelib/dynamicemb/torch_binding_build"
export KVCACHE_MANAGER_CONFIG_FILE="${KVCACHE_CONFIG}"

python3 inference_aoti/export_inference_gr_ranking_kvcache.py \
  --gin_config_file "${GIN}" \
  --checkpoint_dir "${CKPT}" \
  --max_bs 2 \
  --kvcache_config_file "${KVCACHE_MANAGER_CONFIG_FILE}"
```

`KVCACHE_MANAGER_CONFIG_FILE` must be set before Python starts because the fake
KV-cache ops used by `torch.export` read the YAML config during module import.

This step performs all of the following:

1. Builds the exportable model wrapper for KV-cache inference
2. Exports the model through `torch.export`
3. Produces the packaged KV-cache AOTI archive under `inference_aoti/hstu_gr_ranking_kvcache_model/`
4. Produces replay tensors under `inference_aoti/export_test_dump/`


### Step 3: Build the C++ Replay Executable

```bash
set -euo pipefail

export PATH=/usr/local/cuda/bin:${PATH}
export NVE_INSTALL_ROOT=/opt/nve
export CMAKE_PREFIX_PATH="$(python3 -c 'import os, torch; print(os.path.join(os.path.dirname(torch.__file__), "share", "cmake"))')"

cmake -S "${HSTU_DIR}/inference_aoti/cpp_inference" \
  -B "${HSTU_DIR}/inference_aoti/cpp_inference/build" \
  -DNVE_INSTALL_ROOT="${NVE_INSTALL_ROOT}"
cmake --build "${HSTU_DIR}/inference_aoti/cpp_inference/build" -j 8
cmake --install "${HSTU_DIR}/inference_aoti/cpp_inference/build"
```

Expected outputs:

1. `examples/hstu/inference_aoti/cpp_inference/build/inference_hstu_gr_ranking_kvcache_exported_model`
2. `examples/hstu/inference_aoti/cpp_inference/build/libhstu_cuda_ops_runtime.so`
3. `examples/hstu/inference_aoti/cpp_inference/build/libpaged_kvcache_ops_runtime.so`
4. `/opt/nve/26.05/replay/librecsys_nve_loader.so`
5. `/opt/nve/default/replay/librecsys_nve_loader.so`


### Step 4: Verify with the C++ AOTI Replay

#### Step 4.1: Start the FlexKV Runtime Service

The C++ replay executable demonstrates a deployment scenario where the KV-cache server is separate from the inference process. Configure the runtime in `inference_aoti/kvcache_cpp_runtime.yaml`, then start the FlexKV server:

```bash
cd ${HSTU_DIR}
export FLEXKV_LOG_LEVEL=WARNING
export KVCACHE_MANAGER_CONFIG_FILE=${KVCACHE_CONFIG}
python3 inference_aoti/start_flexkv_server_for_kvcache_cpp.py --config_file ${KVCACHE_MANAGER_CONFIG_FILE} > kv.log 2>&1 &
```

#### Step 4.2: Run the C++ Replay Verification

Run the replay executable against the exported package and dumped tensors:

```bash
${HSTU_DIR}/inference_aoti/cpp_inference/build/inference_hstu_gr_ranking_kvcache_exported_model \
  ${HSTU_DIR}/inference_aoti/hstu_gr_ranking_kvcache_model \
  ${HSTU_DIR}/inference_aoti/export_test_dump
```

The executable will:

1. Register the selected NVE operators and load legacy layers for 26.05
2. Load the AOTI package and bind its marker tensors for default NVE
3. Replay each dumped batch
4. Compare C++ outputs against exported reference tensors
5. Report `max_abs_diff` for each batch

With `KVCACHE_CPP_INSTANCES=2` it replays the batches on two threads, each with
its own CUDA stream and AOTI runner of the one loaded package.

### Step 5: Triton Server Demo for the KV-Cache AOTI Model

This section shows how to deploy the exported AOTI model with Triton Server. It has four major parts:

1. Build the PyTorch backend with the model-init hook required by NVE layer loading.
2. Set up the Triton Server runtime dependencies.
3. Stage the exported AOTI model.
4. Launch Triton with the exported model, custom operator libraries, and FlexKV runtime.

Use one NVE family per server process. The same image supports both families.


#### Step 5.1: Build the Modified Triton PyTorch Backend

The development image builds the patched backend automatically. For a manual
build, apply the same [loader callback patch](../../../docker/triton-pytorch-loader-hook.patch)
to r26.07 so the hook can bind default NVE markers to each new AOTI loader.

In the nvidia pytorch container:

```bash
## pytorch backend with model init hook support ##
python3 -m pip install --upgrade "cmake>=3.31.8"
cp /usr/local/lib/libjpeg.so.62 /usr/local/lib/python3.12/dist-packages/torch/lib/libjpeg.so.62

git clone --branch r26.07 https://github.com/triton-inference-server/pytorch_backend.git
cd pytorch_backend
git apply "${REPO}/docker/triton-pytorch-loader-hook.patch"
mkdir -p build && cd build
cmake \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_INSTALL_PREFIX:PATH="$PWD/install" \
  -DTRITON_PYTORCH_INCLUDE_PATHS="/usr/local/lib/python3.12/dist-packages/torch/include;/usr/local/lib/python3.12/dist-packages/torch/include/torch/csrc/api/include;/opt/pytorch/vision/torchvision/csrc" \
  -DTRITON_PYTORCH_LIB_PATHS="/usr/local/lib/python3.12/dist-packages/torch/lib" \
  -DTRITON_PYTORCH_ENABLE_TORCHVISION=OFF \
  -DTRITON_PYTORCH_NVSHMEM=OFF \
  -DTRITON_BACKEND_REPO_TAG=r26.07 \
  -DTRITON_CORE_REPO_TAG=r26.07 \
  -DTRITON_COMMON_REPO_TAG=r26.07 \
  ..
cmake --build . -j"$(nproc)" --target install


## nve init hook (nve layer loader) used by HSTU aoti model ##
cd ${HSTU_DIR}/inference_aoti/nve_init_hook
cmake -S . -B build -DNVE_INSTALL_ROOT="${NVE_INSTALL_ROOT}"
cmake --build build -j 8
```

Expected backend output:

```text
${PYTORCH_BACKEND}/build/install/backends/pytorch
${HSTU_DIR}/inference_aoti/nve_init_hook/build/libnve_init_hook.so
```

#### Step 5.2: Setup the Triton Server Container

Use `docker/Dockerfile.tritonserver` to copy the patched backend and the
`/opt/nve` tree from step 3. For manual deployment, preserve the same
directory layout for both replay plugins and their matching libraries.

On the host:

```bash
docker run --rm -it \
  --gpus all \
  --ipc=host \
  --network=host \
  --shm-size=8G \
  -p 8000:8000 -p 8001:8001 -p 8002:8002 \
  --tmpfs /tmp:exec \
  --name triton_hstu \
  --env NVE_VERSION \
  nvcr.io/nvidia/tritonserver:26.07-py3
```

Inside the triton server runtime container:

```bash
cp ${PYTORCH_BACKEND}/build/install/backends/pytorch/libtriton_pytorch.so \
  /opt/tritonserver/backends/pytorch/libtriton_pytorch.so
```

Install the runtime dependencies for the KV-cache demo. Use the exact
PyTorch installation from the development image for FlexKV, the backend
and the NVE plugins. The [runtime Dockerfile](../../../docker/Dockerfile.tritonserver)
shows which files to copy.

```bash
apt-get update -y --fix-missing
apt-get install -y libhwloc15 libnuma1 libzmq3-dev liburing-dev libxxhash-dev libssl-dev
apt-get install -y cmake patchelf
pip3 install pandas rich cloudpickle psutil cython
pip3 install 'tritonclient[all]'
```

### Step 5.3: Stage the Exported Model and Libraries for Triton Server

After completing the export flow from Step 2, copy the generated AOTI package into the versioned Triton model directory:

```bash
cd ${HSTU_DIR}
rm -rf inference_aoti/triton_aoti/hstu_gr_ranking_kvcache/1/
cp -apr inference_aoti/hstu_gr_ranking_kvcache_model inference_aoti/triton_aoti/hstu_gr_ranking_kvcache/1
```

This layout is required because Triton expects a versioned model directory under the repository.

The Triton model config must remain aligned with the export contract.
If the export wrapper changes its output contract, update the Triton model config ([triton_aoti/hstu_gr_ranking_kvcache/config.pbtxt](./triton_aoti/hstu_gr_ranking_kvcache/config.pbtxt)) accordingly.

The HSTU AOTI model also expects the following runtime libraries to be visible through `LD_LIBRARY_PATH` and `LD_PRELOAD`:


```text
${HSTU_DIR}/triton_libs
├─── libhstu_cuda_ops_runtime.so
├─── libpaged_kvcache_ops_runtime.so
├─── emb
│    └─── inference_emb_ops.so
├─── recsys_kvcache_manager
│    └─── kvcache_manager_ops.so
├─── hstu_attn
│    └─── fbgemm_gpu_experimental_hstu.so
├─── fbgemm_gpu
│    ├─── fbgemm_gpu_py.so
│    ├─── fbgemm_gpu_sparse_async_cumsum.so
│    └─── ...
├─── lib/...
└─── ...
```

Example LD_PRELOAD value:

```bash
TRITON_LIBS=${HSTU_DIR}/triton_libs
LD_PRELOAD="$TRITON_LIBS/emb/inference_emb_ops.so:$TRITON_LIBS/recsys_kvcache_manager/kvcache_manager_ops.so:$TRITON_LIBS/libhstu_cuda_ops_runtime.so:$TRITON_LIBS/libpaged_kvcache_ops_runtime.so:$TRITON_LIBS/hstu_attn/fbgemm_gpu_experimental_hstu.so:$TRITON_LIBS/fbgemm_gpu/fbgemm_gpu_py.so:$TRITON_LIBS/fbgemm_gpu/fbgemm_gpu_sparse_async_cumsum.so"
```

The libraries are gathered from the NVIDIA PyTorch container used in steps 1-4:

1. `emb/inference_emb_ops.so`: from `${REPO}/corelib/dynamicemb/torch_binding_build`
2. `recsys_kvcache_manager/kvcache_manager_ops.so`: from `${REPO}/corelib/recsys_kvcache_manager/build` or the installed `recsys_kvcache_manager` package
3. `fbgemm_gpu/`: from `/usr/local/lib/python3.12/dist-packages/fbgemm_gpu/`
4. `hstu_attn/`: from `/usr/local/lib/python3.12/dist-packages/hstu/`
5. `/opt/nve/` holds both isolated NVE installations and their replay plugins. The hook selects one at startup.
6. `libhstu_cuda_ops_runtime.so`: from `${HSTU_DIR}/inference_aoti/cpp_inference/build`
7. `libpaged_kvcache_ops_runtime.so`: from `${HSTU_DIR}/inference_aoti/cpp_inference/build`
8. `libpng16.so.16`: from `/usr/lib/x86_64-linux-gnu/`
9. `lib/`: from `/usr/local/lib/`

Before launching Triton, verify the expected critical files exist:

```bash
export TRITON_LIBS=${HSTU_DIR}/triton_libs

test -f ${TRITON_LIBS}/emb/inference_emb_ops.so
test -f ${TRITON_LIBS}/recsys_kvcache_manager/kvcache_manager_ops.so
test -f ${TRITON_LIBS}/libhstu_cuda_ops_runtime.so
test -f ${TRITON_LIBS}/libpaged_kvcache_ops_runtime.so
test -f ${TRITON_LIBS}/hstu_attn/fbgemm_gpu_experimental_hstu.so
test -f ${TRITON_LIBS}/fbgemm_gpu/fbgemm_gpu_py.so
test -f ${TRITON_LIBS}/fbgemm_gpu/fbgemm_gpu_sparse_async_cumsum.so
for family in default 26.05; do
  test -f "/opt/nve/${family}/replay/librecsys_nve_loader.so"
  test -f "/opt/nve/${family}/python/pynve/libnve-common.so"
  test -f "/opt/nve/${family}/python/pynve/libnve-torch-ops.so"
done
```

### Step 5.4: Triton Server AOTI Model Test

The Triton model uses the same KV-cache runtime contract as the native replay executable.

Start the FlexKV server runtime in background:

```bash
cd ${HSTU_DIR}
export FLEXKV_LOG_LEVEL=WARNING
export KVCACHE_MANAGER_CONFIG_FILE=${KVCACHE_CONFIG}
python3 inference_aoti/start_flexkv_server_for_kvcache_cpp.py --config_file ${KVCACHE_MANAGER_CONFIG_FILE} > kvcache_server.log 2>&1 &
```

Check `kvcache_server.log` for the status.

Setup `LD_PRELOAD` and `LD_LIBRARY_PATH` to ensure the required custom ops and runtime libraries are visible to Triton, and start the Triton Server in background:

```bash
cd ${HSTU_DIR}
rm -f triton_server.log
export TRITON_LIBS=${HSTU_DIR}/triton_libs

LD_PRELOAD="$TRITON_LIBS/emb/inference_emb_ops.so:$TRITON_LIBS/recsys_kvcache_manager/kvcache_manager_ops.so:$TRITON_LIBS/libhstu_cuda_ops_runtime.so:$TRITON_LIBS/libpaged_kvcache_ops_runtime.so:$TRITON_LIBS/hstu_attn/fbgemm_gpu_experimental_hstu.so:$TRITON_LIBS/fbgemm_gpu/fbgemm_gpu_py.so:$TRITON_LIBS/fbgemm_gpu/fbgemm_gpu_sparse_async_cumsum.so" \
LD_LIBRARY_PATH="/usr/local/cuda/compat/lib.real:/opt/hpcx/ucc/lib/:/opt/hpcx/ucx/lib/:/usr/local/cuda/compat/lib:/usr/local/nvidia/lib:/usr/local/nvidia/lib64:/usr/local/lib/python3.12/dist-packages/torch/lib/:$TRITON_LIBS/fbgemm_gpu/:$TRITON_LIBS/lib:$TRITON_LIBS" \
tritonserver --model-repository=${HSTU_DIR}/inference_aoti/triton_aoti/ > triton_server.log 2>&1 &
```

Check `triton_server.log` for the status.

Run the request replay client against the dumped tensors:

```bash
cd ${HSTU_DIR}
python3 inference_aoti/test_tritonserver_aoti_hstu_model.py \
  --workflow kv-cache \
  --dump_dir inference_aoti/export_test_dump \
  --url localhost:8000 \
  --model_name hstu_gr_ranking_kvcache \
  --batch_size 2
```

The client sends three disjoint user sets. Each set runs as KV-cache misses
(run 1), then as GPU KV-cache hits (run 2). After all sets, each set runs
again as CPU KV-cache hits (run 3): the other sets have pushed its users out
of the GPU cache, so their histories come back from the FlexKV CPU tier.

- Run 3 needs a CPU tier that holds all three sets and a GPU cache that does
  not. `--skip_cpu_hit_runs` skips it, for example for a GPU-only export.
- Each run starts after a pause (`--settle_seconds`, default 5) so that
  earlier publications to the CPU tier finish. Run 3 relies on it: users with
  a publication in flight stay in the GPU cache.

When `--batch_size` equals the dumped batch size, the client also checks the
measured responses against the exported logits (`max_abs_diff <= 0.0625`).

This request path validates that:

1. Triton can load the exported AOTI package
2. the NVE model-init hook is working
3. the custom operator libraries are visible
4. the KV-cache runtime service is reachable
5. the model input/output contract matches the dumped replay data
6. histories restored from the FlexKV CPU tier (run 3) give the exported logits
