# HSTU Inference

The ranking workflow also supports a [Transformer dense backbone](transformer.md)
with the same recommendation inputs, embeddings, KV-cache manager and export
entry points. HSTU remains the default.

## Key Features

1. KV Cache Manager

`KVCacheManager` from [`recsys_kvcache_manager`](../../../corelib/recsys_kvcache_manager/README.md) uses GPU memory and host storage for KV-data caches. This reduces KV-data recomputation, and KV-cache-related operations are asynchronous so their overhead can overlap with inference computation.

The GPU KV cache is organized as a paged KV-data table and supports KV-data add/append, lookup, and eviction. When appending new data to the GPU cache, it evicts data from the oldest users according to the LRU policy if there is no empty page. The HSTU attention kernel also accepts KV data from a paged table.

The host KV-data storage supports add/append and lookup. `recsys_kvcache_manager` integrates a `native` backend using pinned host memory only, and a `flexkv` backend based on [`FlexKV`](https://github.com/taco-project/FlexKV/tree/main).

For its API and usage, please see [README.md](../../../corelib/recsys_kvcache_manager/README.md).

2. Asynchronous H2D transfer of host KV data

By using asynchronous data copy on the side CUDA stream, we overlap the host-to-device KV data transfer with HSTU computation layer-wise, to reduce the latency of HSTU inference.
**Note** this feature is only enabled with the `native` backend in the KV-cache manager.

3. Optimization with CUDA graph

We utilize the graph capture and replay support in Torch for convenient CUDA graph optimization on the HSTU layers. This decreases the overhead for kernel launch, especially for input with a small batch size. The input data (hidden states) fed to HSTU layers needs padding to pre-determined batch size and sequence length, due to the requirement of static shape in CUDA graph.

4. Kernel fusion

5. Serving HSTU model with Triton Inference Server Python backend

The Triton path uses the Python backend to load and serve HSTU models. The model consists of a sparse module and a dense module.
With the NVEmbedding backend, the sparse module creates GPU embedding tables or caches for each GPU while sharing the same local parameter-store data. The dense module is served as one instance per GPU. The current Triton dense path uses `forward_nokvcache`; KV-cache inference is available in the standalone Python inference path.

6. [End-to-end C++ inference with Torch Export and AOTInductor](../inference_aoti/README.md)

The dedicated AOTI guide covers model export, native C++ replay, FlexKV-backed
KV cache, and Triton Server deployment.

## How to Setup

1. Install the dependencies for Recsys Examples.

```bash
~$ cd ${WORKING_DIR}
~$ git clone --recursive -b ${TEST_BRANCH} ${TEST_REPO} recsys-examples && cd recsys-examples
~$ docker build \
    --platform linux/amd64 \
    -t recsys-examples:inference \
    -f docker/Dockerfile .
```

## Example: Kuairand-1K

```bash
~$ cd recsys-examples/examples/hstu
~$ export PYTHONPATH=${PYTHONPATH}:$(realpath ../)
~$
~$ # Preprocess the dataset for inference:
~$ python3 ../commons/hstu_data_preprocessor.py --dataset_name "kuairand-1k" --inference
~$
~$ # Run the inference example
~$ python3 ./inference/inference_gr_ranking.py --gin_config_file ./inference/configs/kuairand_1k_inference_ranking.gin --checkpoint_dir ${PATH_TO_CHECKPOINT} --mode eval
```

### Launch and Test the Triton Python Backend

`launch_and_test_triton_python_backend.sh` prepares the HSTU model repository,
starts Triton, waits for the sparse and dense models, and runs the HTTP client
against both the evaluation and training datasets. The server and clients run
in the same container. The script copies only the sparse and dense models into
an isolated temporary Triton repository, so other model directories are not
loaded. When testing finishes, it stops Triton, removes the temporary model
repository, and restores the Gin config and checkpoint `ps_module` directory.

The workflow assumes an image built from this repository's Dockerfile with:

- Triton Server and its Python backend installed under `/opt/tritonserver`.
- `tritonclient[http]` installed in the image.
- The repository available at `/workspace/recsys-examples`.
- One GPU visible in the container, with sufficient shared memory.

The client uses batch size 2, while the server accepts batches up to 8. The
dense model captures CUDA graphs for batch sizes 1, 2, and the configured
maximum of 8; other supported batch sizes use the next available graph bucket.
The client sends one unmeasured warmup batch and then performs three measured
runs for each dataset.

### Input paths

| Input | Default | How to override |
| --- | --- | --- |
| HSTU directory | `/workspace/recsys-examples/examples/hstu` | Set `HSTU_DIR` |
| Checkpoint | `$HSTU_DIR/ckpt/kuairand_1k_ckpt` | Pass argument 1 |
| Preprocessed dataset | `$HSTU_DIR/tmp_data` | Set `DatasetArgs.dataset_path` in the Gin config |
| Server log | `/tmp/hstu-python-backend-tritonserver.log` | Set `SERVER_LOG` |
| Readiness timeout | 300 seconds | Set `READY_TIMEOUT_SECONDS` |

The default checkpoint directory must contain `dynamicemb_module`. The script
uses its `user_id_emb_*` and `video_id_emb_*` files to construct the temporary
`ps_module` layout required by NVEmbedding.

When `DatasetArgs.dataset_path` is not set in
`inference/configs/kuairand_1k_inference_ranking.gin`, the dataset loader uses
`examples/hstu/tmp_data`. Create it from the repository checkout with:

```bash
cd /workspace/recsys-examples/examples/hstu
python3 ../commons/hstu_data_preprocessor.py \
  --dataset_name kuairand-1k \
  --inference
```

Mount or copy the checkpoint at the default location:

```text
/workspace/recsys-examples/examples/hstu/ckpt/kuairand_1k_ckpt
```

Then run the complete test inside the container:

```bash
cd /workspace/recsys-examples/examples/hstu
bash ./inference/launch_and_test_triton_python_backend.sh
```

To use a different checkpoint location, pass it as the only positional
argument:

```bash
bash ./inference/launch_and_test_triton_python_backend.sh \
  /checkpoints/kuairand_1k_ckpt
```

For a non-default repository location, set `HSTU_DIR` as well:

```bash
HSTU_DIR=/opt/recsys-examples/examples/hstu \
  bash /opt/recsys-examples/examples/hstu/inference/launch_and_test_triton_python_backend.sh \
  /checkpoints/kuairand_1k_ckpt
```

Show the path contract without launching Triton:

```bash
bash ./inference/launch_and_test_triton_python_backend.sh --help
```

## FP8 HSTU inference on Hopper

The ranking example accepts the same `MixedPrecisionArgs` Gin settings as
training. To use FP8 for both projections and BF16 for attention, add these
bindings to the inference Gin config.

```gin
NetworkArgs.dtype_str = "bfloat16"
MixedPrecisionArgs.up_projection_precision = "fp8"
MixedPrecisionArgs.down_projection_precision = "fp8"
```

Each projection is independent. Omit either binding to keep that projection
in BF16. FP8 projections require Hopper (SM90) and input and output widths
that are positive multiples of 16. The paged layer quantizes weights once
at initialization and refreshes them in place when loading a checkpoint,
including after CUDA Graph capture. Activations use row-wise scales computed
during normalization on each request.

| Attention | KV cache | CUDA Graph replay |
| --- | --- | --- |
| BF16 (default, mode `-1`) | Supported | Supported |
| FP8 (modes `0` through `5`) | Unsupported | Unsupported |

To run eager FP8 attention, set `MixedPrecisionArgs.attention_quant_mode = 4`
in the Gin config and pass `--disable_kvcache` to `inference_gr_ranking.py`.
FP8 attention requires a head dimension of 64, 128, or 256. Mode 1 also
requires sequence lengths divisible by 16. See [issue #457](https://github.com/NVIDIA/recsys-examples/issues/457)
for FP8 KV-cache support. Export mode rejects both FP8 attention and FP8 projections.

## Consistency Check for Inference

Currently, we use the evaluation metrics results (e.g. AUC) to check the consistency between training and inference.

1. Evaluation metrics from training

- Add evaluation output in training configs. Make sure `max_train_iters` is a multiple of `eval_interval`, and save a checkpoint at the iteration you want to evaluate.

```
# File: examples/hstu/training/configs/
...
TrainerArgs.eval_interval = 50
TrainerArgs.max_train_iters = 550
TrainerArgs.ckpt_save_interval = 550
...
```

- Get eval metrics from training

```
/workspace/recsys-examples/examples/hstu$ PYTHONPATH=${PYTHONPATH}:$(realpath ../) torchrun --nproc_per_node 1 --master_addr localhost --master_port 6000 ./training/pretrain_gr_ranking.py --gin-config-file ./training/configs/kuairand_1k_ranking.gin
... [training output] ...
[eval] [eval 296 users]:
    Metrics.task0.AUC:0.557266
    Metrics.task1.AUC:0.801949
    Metrics.task2.AUC:0.599034
    Metrics.task3.AUC:0.666739
    Metrics.task4.AUC:0.555904
    Metrics.task5.AUC:0.582272
    Metrics.task6.AUC:0.620481
    Metrics.task7.AUC:0.556170
... [training output] ...
```

2. Evaluation metrics from inference

```
/workspace/recsys-examples/examples/hstu$ PYTHONPATH=${PYTHONPATH}:$(realpath ../) python3 ./inference/inference_gr_ranking.py --gin_config_file ./inference/configs/kuairand_1k_inference_ranking.gin --checkpoint_dir ${PATH_TO_CHECKPOINT} --mode eval
... [inference output] ...
[eval]:
    Metrics.task0.AUC:0.556894
    Metrics.task1.AUC:0.802019
    Metrics.task2.AUC:0.599779
    Metrics.task3.AUC:0.666891
    Metrics.task4.AUC:0.559471
    Metrics.task5.AUC:0.580227
    Metrics.task6.AUC:0.620498
    Metrics.task7.AUC:0.556064
... [inference output] ...
```
