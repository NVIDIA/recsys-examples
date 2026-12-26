# DynamicEmb

DynamicEmb is a Python package that provides model-parallel dynamic embedding tables and embedding lookup functionalities for TorchREC, specifically targeting the sparse training aspects of recommendation systems. DynamicEmb uses a GPU-optimized scored hash table backend to store key-value (feature-embedding) pairs in the high-bandwidth memory (HBM) of GPUs as well as in host memory.

The lookup kernel algorithms implemented in DynamicEmb primarily leverage portions of the algorithms from the [EMBark](https://dl.acm.org/doi/abs/10.1145/3640457.3688111) paper (Embedding Optimization for Training Large-scale Deep Learning Recommendation Systems with EMBark).


## Table of Contents

- [Features](#features)
- [Pre-requisites](#pre-requisites)
  - [Version Compatibility](#version-compatibility)
- [Installation](#installation)
- [DynamicEmb APIs](#dynamicemb-apis)
- [Usage Notes](#usage-notes)
  - [DynamicEmb Insertion Behavior Checking Modes](#dynamicemb-insertion-behavior-checking-modes)
- [Getting Started](#getting-started)
- [Future Plans](#future-plans)
- [Acknowledgements](#acknowledgements)

## Features

- **Dynamic Embedding Table Support**: DynamicEmb supports embedding tables backed by hash tables, allowing for optimal utilization of both GPU memory and host memory within the system. Hash tables can accept any specified `indices` type values, unlike static tables which only support index values.

- **Seamless Integration with TorchREC**: DynamicEmb inherits the API from TorchREC, ensuring that its usage is largely consistent with TorchREC. Users can easily modify their existing code to run recommendation system models with dynamic embedding tables alongside TorchREC.
**dynamicemb** provides a high-performance **hash table** to support dynamic embedding and leverages **torchrec** to implement sharding logic on multiple GPUs. This explains why dynamicemb largely reuses the user interface of torchrec while adding some new configuration options related to dynamic embedding.

- **Embedded in RecSys Examples Supporting Generative Recommender (GR) Models**: DynamicEmb is integrated into this repository as an embedding backend for GR models.

- Support for creating dynamic embedding tables within `EmbeddingBagCollection` and `EmbeddingCollection` in TorchREC, allowing for embedding storage and lookup, and enabling coexistence with native Torch embedding tables within Torch models.

- **Pooling Mode Support**: DynamicEmb supports `SUM`, `MEAN`, and `NONE` (sequence) pooling modes with fused CUDA kernels for both forward and backward passes. Tables with different embedding dimensions (mixed-D) are fully supported in pooling mode.

- Support for optimizer types: `EXACT_SGD`,`ADAM`,`EXACT_ADAGRAD`,`EXACT_ROWWISE_ADAGRAD`.

- Support for automatically parallel `dump`/`load` of embedding weights in dynamic embedding tables.


## Pre-requisites

### Version Compatibility

DynamicEmb builds on PyTorch, FBGEMM_GPU, and TorchRec. The project Docker image installs the validated dependency set from `docker/Dockerfile`:

- FBGEMM_GPU `v1.8.0` (the CUDA 13.0 wheel on x86_64)
- TorchRec `v1.8.0-rc1`

For source installs outside the Docker image, make sure a CUDA-enabled PyTorch environment is already installed (refer to [PyTorch documentation](https://pytorch.org/get-started/locally/)), then install compatible FBGEMM_GPU and TorchRec packages.

1. **FBGEMM_GPU**

Please follow the instructions below to build FBGEMM_GPU from source. It may take several minutes.

```bash
# install setup tools
pip install --no-cache setuptools-git-versioning scikit-build
git clone --recursive -b v1.8.0 https://github.com/pytorch/FBGEMM.git fbgemm
cd fbgemm/fbgemm_gpu
# please specify the proper TORCH_CUDA_ARCH_LIST for your ENV
python setup.py install --build-target=default --build-variant=cuda -DTORCH_CUDA_ARCH_LIST="7.5 8.0 9.0"
```

Once the build is done, run `python -c 'import fbgemm_gpu'` to make sure it is installed.

2. **TorchRec**

> torchrec >= v1.2.0; the Docker image currently validates against TorchRec `v1.8.0-rc1`.

Thanks to the torchrec team for their [support](https://github.com/meta-pytorch/torchrec/commit/6aaf1fa72e884642f39c49ef232162fa3772055e), torchrec v1.2.0 added support for custom embedding lookup module.

After FBGEMM_GPU is installed, install TorchRec with:

```bash
# torchrec depends on below 2 libs
pip install --no-deps tensordict orjson
git clone --recursive -b v1.8.0-rc1 https://github.com/meta-pytorch/torchrec.git torchrec
cd torchrec
# with --no-deps to prevent from installing dependencies
pip install --no-deps .
```

Once the install is done, run `python -c 'import torchrec'` to make sure it is installed.

## Installation

To install DynamicEmb, please use the following command:

```bash
python setup.py install
```

It builds DynamicEmb's kernels for the GPU architectures in `DEMB_ARCHS`: by default `75;80;90;100;103;120` (`103` is GB300), less those the CUDA compiler cannot build (sm_103 needs CUDA 12.9 or newer). `TORCH_CUDA_ARCH_LIST` does not apply to them. To build for fewer, for example only GB300:

```bash
DEMB_ARCHS=103 python setup.py install
```

When `pynve` is installed, this command also builds the inference bindings with
CMake and packages their shared libraries. `python setup.py bdist_wheel` includes
the same inference support; the target environment still needs compatible
PyTorch and NVE installations. Without `pynve`, the default is training-only.
Set `DYNAMICEMB_BUILD_INFERENCE=0` to explicitly build training-only, or `1` to
require inference support and fail if NVE is missing.

For standalone CPU Host inference, set `DYNAMICEMB_CPU_ONLY=1` with CPU-only
PyTorch and driverless NVE installed. This builds the CPU inference bindings,
sidecar loader and Host update runtime, without TorchRec, the training extension
or eviction kernels. Both installation and wheel building support this mode.
Separate `build_cpu` and `torch_binding_build_cpu` directories prevent reuse of
CUDA build artifacts. The native builder still needs the CUDA toolkit for NVE
headers; deployment needs CPU-only PyTorch and `cudart`, without a GPU or driver.
See [CPU-only Host build and test](example/host_embedding/CPU_BUILD_AND_TEST.md).

CUDA inference builds need NVE's PyTorch bindings, CMake, NVTX headers (normally
supplied by CUDA), and the repository's recursive NVE submodule checkout. For
external dependency locations, set `NVE_ROOT`, `NVE_LIB_DIR`, or
`NVTX_INCLUDE_DIR` as needed. Set
`TORCH_CUDA_ARCH_LIST` for the deployment GPUs; `CMAKE_CUDA_ARCHITECTURES`
can also be set explicitly for a fresh CMake build without a GPU. The existing
Docker build continues to configure CMake first; `setup.py` reuses its `torch_binding_build` configuration
and incrementally builds the targets. Reconfigure that directory with CMake when
changing dependency paths or GPU architecture targets.

### Training with host-backed tables

For uniform contiguous rows, the training exchange can copy evicted cache rows
into pinned staging buffers and scatter them to their backing rows on the CPU.
The GPU concurrently reads backing rows and gathers the sequence output. The
copy stream queues up to sixteen 8 MiB payload chunks ahead of the CPU. The
exchange uses up to eight threads within the PyTorch intra-op thread budget
and finishes the host writes before returning. Small transfers (under 8 MiB),
mixed-width rows, CUDA graph capture and PyTorch thread budgets below four
use the GPU exchange. Automatic selection enables CPU scatter for rows up to
512 bytes, including their optimizer state. Set `DYNAMICEMB_HOST_WRITEBACK=1` to try
wider uniform rows or `0` to use the GPU exchange throughout. The buffers read
this setting at construction.

In the H100 `TestCaching` benchmark (10 FP32 D128 tables, cache footprint ratio
0.8, eight CPU threads), CPU writeback reduced SGD training from 6.28 to about
4.58 ms/step. Adam rows contain two additional moment vectors. On those
1,536-byte rows the GPU exchange took 9.40 ms/step and CPU writeback took
11.20 ms/step. The automatic width limit reflects these two measured layouts.

Training with an inclusive cache over a single DynamicEmb storage tier uses
placement and requires exclusive access to the deduplicated batch. The built-in
table gate provides this access.
Set `DEMB_DETERMINISM_MODE=1` and call `torch.manual_seed` before constructing
the model to reproduce key order, admission, slot selection and row assignment.
Unset the variable to disable this mode. Its presence enables it even when
set to `0`. Keep the starting layout, input order, RNG usage and prefetch
schedule fixed. Device timestamps reflect real time. Custom admission callbacks
must reproduce their decisions. Ordered placement supports a custom
`score_function` for combined LRU/LFU storage. Each batch shares one device
timestamp. Equal ranks evict in ascending slot order. A callback that depends
on elapsed time may rank keys differently across runs. Floating-point
gradient reductions have their own reproducibility constraints.

Inclusive placement can refill on a separate CUDA stream. Set
`DYNAMICEMB_PREFETCH_REFILL_STREAM=1` before
constructing the tables and pass the consumer's `forward_stream` to `prefetch`
on the producer stream. Forward waits for its batch's values. The next batch
can deduplicate and place keys during the transfer. Flush and erase join the refill.

`DYNAMICEMB_HOST_READ=gpu` selects direct GPU reads. With `cpu`, eligible
reads of at least 8 MiB gather uniform rows into two pinned buffers, transfer
32,768 rows per chunk with H2D, and scatter the dense result to cache slots.
Each reader uses up to 28 physical cores from the intersection of process
affinity and the GPU's local CPUs, independently of PyTorch's intra-op pool.
The default `auto` selects this path for uniform FP32 D128 rows without
optimizer state when four earlier batches are queued, the refill stream and
background host writeback are enabled, and 28 local cores are available.
On-demand forward and Adam use GPU reads in auto mode. CUDA capture, mixed
dimensions and inline PDL gather use the existing GPU path.

For the continuous-training comparison with dense compute, enable
`DYNAMICEMB_BACKGROUND_WRITEBACK=1` and `DYNAMICEMB_HOST_WRITEBACK=1` to
hold victim writeback fixed across both reads and both optimizers.

Set `DYNAMICEMB_HOST_PAGE_POLICY` before constructing host-backed tables.
The default, `system`, follows the Linux policy for anonymous memory.
`base` requests base pages and `thp` requests transparent huge pages before
the backing is touched and registered with CUDA. The mapping retains its
policy through growth. Linux determines actual huge-page coverage.

### Optional: standalone CPU indexing library

This developer target builds only `inference_emb_ops.so`: CPU key-to-row indexing,
registration and export shape inference. It requires CPU-only PyTorch/libtorch,
CMake, a C++ compiler and Make or Ninja. It has no NVE, CUDA toolkit or Python
link dependency.

From `corelib/dynamicemb`:

```bash
cmake -S . -B build_cpu_ops -DDYNAMICEMB_CPU_ONLY=ON
cmake --build build_cpu_ops --target inference_emb_ops --parallel
bash test/test_cpu_only_build.sh build_cpu_ops
```

CMake defaults `DYNAMICEMB_BUILD_PYTHON=OFF` in this mode. It does not build the
full Python package, NVE embedding storage or Host subscriber. For actual
HostLayer construction, lookup, export/replay and updates, use the
[CPU Host build and test guide](example/host_embedding/CPU_BUILD_AND_TEST.md),
whose setup build enables `DYNAMICEMB_BUILD_PYTHON=ON`.

## DynamicEmb APIs

Regarding how to use the DynamicEmb APIs and their parameters, please refer to the [DynamicEmb_APIs.md](./DynamicEmb_APIs.md) file in the same folder as this document.

## Usage Notes

1. Only the following optimizer types are supported: `EXACT_SGD`, `ADAM`, `EXACT_ADAGRAD`,`EXACT_ROWWISE_ADAGRAD`. This behavior is to maintain consistency with TorchREC.
2. A dynamic embedding table is sharded `row-wise`, over every GPU in the TorchREC scope, or `table-row-wise`, over the GPUs of a single node. Ask for the latter with `ShardingType.TABLE_ROW_WISE` in the table's `DynamicEmbParameterConstraints`, or by naming the table in `get_planner`'s `table_row_wise_embedding_table_names`; which node it lands on is chosen by the planner unless you pin it with `node_index`. TorchREC's `table-wise` and `column-wise` are not supported.
3. The allocated memory for dynamic embedding tables may differ slightly from the requested `num_embeddings`. Capacity is aligned through `bucket_capacity` rules in `DynamicEmbTableOptions` (`BUCKET_ALIGNMENT` = 16), and the planner writes the effective per-rank `max_capacity`. With `dist_type="hash_bucket"` the planner also writes `global_capacity`, the whole table's capacity, and keys are placed in buckets of that global layout: a checkpoint then reloads at another world size without losing rows to full buckets (see `docs/global_bucket_layout_design.md`).
4. The lookup process for each dynamic embedding table incurs additional overhead from unique or radix sort operations. Therefore, if you request a large number of small dynamic embedding tables for lookup, the performance will be poor. Since the lookup range of dynamic embedding tables is particularly large (using the entire range of `int64_t`), it is recommended to create one large embedding table and perform a fused lookup for multiple features.
5. Although dynamic embedding tables can be trained together with TorchREC tables, they cannot be fused together for embedding lookup. Therefore, it is recommended to select dynamic embedding tables for all model-parallel tables during training.
6. DynamicEmb supports training with TorchREC's `EmbeddingBagCollection` (pooling mode: SUM/MEAN) and `EmbeddingCollection` (sequence mode). Both modes use fused CUDA kernels for embedding lookup and gradient reduction. Tables with different embedding dimensions are supported in pooling mode.
7. DynamicEmb supports exportable inference embedding collections with configurable indexing and NVE GPU, LinearUVM, or hierarchical storage. Data-backed indexer state is exported as a sidecar, while Redis-backed hierarchical collections use an ephemeral NVHashMap host cache and support incremental load.

   See the [verified example](./example/exportable_embedding/README.md).

8. A table can take a score per key from the input (`DynamicEmbScoreStrategy.PRECISE_CUSTOMIZED`, with a `ScoredKeyedJaggedTensor` as input), for row-wise `EmbeddingCollection` and `EmbeddingBagCollection`. See "Per-key score" in [DynamicEmb_APIs.md](./DynamicEmb_APIs.md).

### DynamicEmb Insertion Behavior Checking Modes

DynamicEmb uses a hashtable as the backend. If the embedding table capacity is small and the number of indices in a single feature is large, it is easy for too many indices to be allocated to the same hash table bucket in one lookup, resulting in the inability to insert indices into the hashtable. DynamicEmb resolves this issue by setting the lookup results of indices that cannot be inserted to 0.

Fortunately, in a hashtable with a large capacity, such insertion failures are very rare and almost never occur. This issue is more frequent in hashtables with small capacities, which can affect training accuracy. Therefore, we do not recommend using dynamic embedding tables for very small embedding tables.

To prevent this behavior from affecting training without user awareness, DynamicEmb provides a safe check mode. Users can set whether to enable safe check when configuring `DynamicEmbTableOptions`. Enabling safe check will add some overhead, but it can provide insights into whether the hash table frequently fails to insert indices. If the number of insertion failures is high and the proportion of affected indices is large, it is recommended to either increase the dynamic embedding capacity or avoid using dynamic embedding tables for small embedding tables.

#### Example

```python
from dynamicemb import DynamicEmbTableOptions, DynamicEmbCheckMode

# Configure the DynamicEmbTableOptions with safe check mode enabled
table_options = DynamicEmbTableOptions(
    safe_check_mode=DynamicEmbCheckMode.WARNING
)

# Use the table_options in your dynamic embedding setup
# ...
```

### Customized Eviction Score

When a dynamic embedding table is full, DynamicEmb evicts keys by a per-key
**score**. Beyond the built-in strategies (`TIMESTAMP`, `STEP`, `LFU`, ...), you
can rank eviction with your own function: configure the compound score strategy
`(TIMESTAMP, LFU)` (which keeps two scores per key — a last-access timestamp and an
access frequency) and pass a `score_function` in `DynamicEmbTableOptions`. The
function receives each key's scores plus the current time and returns a `float64`;
the keys with the **lowest** scores are evicted first. This lets you express, for
example, a time-decayed LFU that keeps keys which are both frequent and recently
used.

```python
import math
from dynamicemb import DynamicEmbScoreStrategy, DynamicEmbTableOptions

def lru_lfu_decay_score(scores, cur_timestamp):
    # scores are in the score_strategy tuple order:
    # scores[0] = last-access timestamp, scores[1] = frequency.
    age_seconds = (cur_timestamp - scores[0]) * 1e-9
    return math.log(max(scores[1], 1)) + age_seconds * math.log(0.9)

table_options = DynamicEmbTableOptions(
    score_strategy=(
        DynamicEmbScoreStrategy.TIMESTAMP,
        DynamicEmbScoreStrategy.LFU,
    ),
    score_function=lru_lfu_decay_score,
)
```

`score_function` requires `numba-cuda` and is supported only for the compound
`(TIMESTAMP, LFU)` strategy. The tuple order also determines the score column order
when dumping to file and how `score_function` indexes `scores`. See the "Customized
eviction via `score_function`" and "Compound (multi-score) strategies and score
order" sections in [DynamicEmb_APIs.md](./DynamicEmb_APIs.md) for details.

## Getting Started

We provide benchmark and unit test code to demonstrate how to use DynamicEmb. Please visit the benchmark and test folders. Below is a pseudocode example demonstrating how to convert TorchREC code to use DynamicEmb.

To get started with DynamicEmb, we highly recommend checking out the [example.py](./example/example.py). It walks you through the entire process of modifying your code and setting up a training script with model parallelism. You can quickly experiment with DynamicEmb and see its benefits in a practical setting.

## Future Plans

1. Continue tracking compatible TorchRec and FBGEMM_GPU releases.
2. Support separation of backward and optimizer update, which is required by some large model frameworks.
3. Add more shard types for dynamic embedding tables, including `table-wise` and `column-wise`.

## Acknowledgements

We would like to thank the Meta team and specially [Huanyu He](https://github.com/TroyGarden) for their support in [TorchRec](https://github.com/pytorch/torchrec).

We also acknowledge the [HierarchicalKV](https://github.com/NVIDIA-Merlin/HierarchicalKV) project, which inspired the scored hash table design used in DynamicEmb.
