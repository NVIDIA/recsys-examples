# NVE model-init hook for the Triton PyTorch AOTI backend

The HSTU package stores NVE layer definitions in `metadata.json` and embedding
weights in `weights/*.nve` next to `model.pt2`. The hook uses the same
[loader plugins](../cpp_inference/nve_loader_plugin_impl.cu) as native replay.
Choose the same NVE family at export and server startup.

| Server environment | When the hook loads the layers |
| --- | --- |
| `NVE_VERSION` unset or `26.10` | The default plugin registers operators before package load. After load it binds marker tensors to each actual AOTI loader. |
| `NVE_VERSION=26.05` | The legacy plugin registers layer IDs before package load. |

Run one family per process. The plugin locates its own libraries under
`/opt/nve/{default,26.05}/python/pynve`. Keep both directories out of
`LD_LIBRARY_PATH` and remove NVE libraries from `LD_PRELOAD`.

## Build and deploy

Follow the [HSTU AOTI workflow](../README.md#environment) to build both
images. Stock Triton r26.07 invokes `triton_pytorch_model_init` before
constructing the AOTI loader. The repository image applies a
[backend patch](../../../../docker/triton-pytorch-loader-hook.patch) that
also calls `triton_pytorch_model_init_loader` once per new loader. This lets
NVE update the marker constants used by the running graph. A binding failure
fails model load. The backend destroys the loaders before calling
`triton_pytorch_model_fini`, which releases all layer directories and markers.

For a manual build, first install the native replay plugins and build the
patched backend as described in the [setup guide](../guide_to_hstu_aoti_inference_setup.md).
Run these commands from the repository root.

```bash
hook=examples/hstu/inference_aoti/nve_init_hook
cmake -S "$hook" -B "$hook/build" -DNVE_INSTALL_ROOT=/opt/nve
cmake --build "$hook/build" -j 2
```

Set `MODEL_INIT_LIBRARY` in `config.pbtxt` to the absolute path to
`libnve_init_hook.so` as in the [KV-cache model](../triton_aoti/hstu_gr_ranking_kvcache/config.pbtxt).

## Test

`bash examples/hstu/inference_aoti/nve_init_hook/test_hook.sh` builds the hook
and uses test plugins to check both callback orders, per-loader lifetime,
device propagation and error handling on a CPU. For GPU validation, run
[steps 3–5](../README.md#3-export-and-validate-the-kv-cache-aoti-model)
with the default selection, then repeat with `NVE_VERSION=26.05` and fresh
export directories. Check that the replay client verifies the exported logits.
