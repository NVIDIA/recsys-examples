# NVIDIA RecSys Examples

# Overview
NVIDIA RecSys Examples is a collection of optimized recommender models and components. 

The project is organized into three parts:

## Examples
- [HSTU recommender examples](./examples/hstu/README.md) for large-scale ranking and retrieval training, with [TorchRec](https://github.com/pytorch/torchrec), [Megatron-Core](https://github.com/NVIDIA/Megatron-LM/tree/main/megatron/core), DynamicEmb, training benchmarks, and optimized HSTU attention through `fbgemm_gpu_hstu`
- [HSTU inference](./examples/hstu/inference/README.md) with paged GPU KV cache, asynchronous host KV onload/offload, [Triton Inference Server](https://github.com/triton-inference-server/server), CUDA graph optimization, and C++ deployment with AOTInductor
- [Semantic ID generative recommender examples](./examples/sid_gr/README.md) for SID-GR training and retrieval, including hierarchical semantic-ID prediction, Megatron-Core decoder support, TorchRec jagged tensors, baseline beam generation, and KV-cache `generate_beam_decode()`
- [SID-GR inference](./examples/sid-gr-inference/README.md) for long-context, short-decode, large-beam serving with ContextKV/BeamKV/BeamPath runtime abstractions, continuous batching, CUDA graph replay, HTTP `/generate`, and SGLang comparison benchmarks
- [AI-Search-Plugin](./examples/AI-Search-Plugin/README.md) with opt-in components that speed up RL post-training of search agents (AI search / deep research) on slime and verl
- [Feature-Extractor-Plugin](./examples/Feature-Extractor-Plugin/) for GPU feature extraction: fused expression kernels for Spark on spark-rapids ([batch](./examples/Feature-Extractor-Plugin/batch/README.md)) and GPU window-aggregation and lookup-join operators for Flink ([streaming](./examples/Feature-Extractor-Plugin/streaming/README.md))

## Standalone GPU Libraries
- [DynamicEmb](./corelib/dynamicemb/README.md) for model-parallel dynamic embedding tables with GPU/host hash-table storage, TorchRec `EmbeddingCollection` and `EmbeddingBagCollection` integration, admission and eviction controls, cache/prefetch support, fused pooling/sequence kernels, and Torch-exportable inference embedding tables
- [RecSys KVCache Manager](./corelib/recsys_kvcache_manager/README.md) for user-ID-based KV-cache reuse in generative recommender inference, with paged GPU KV tables, asynchronous onboarding/offloading, native pinned-host storage, FlexKV-backed lower-tier storage, and FlexKV CPU breakdown analysis
- [Beam search decode attention](./corelib/gr_decode_atten/README.md) kernels for SID-GR KV-cache generation, with fused and 3-kernel paths across SM8x, SM90, SM100, and SM120 GPUs

## Agentic Performance Optimization
- [Talos](./corelib/talos/README.md) for end-to-end automated optimization of a PyTorch model: it profiles the real workload, rewrites the hotspots it finds, verifies every change for numerical correctness and measured speedup, and iterates until the gains run out — driven entirely by a coding agent (Claude Code, Codex and others), with no human in the loop

# What's New
- **[2026/12/15]** 🎉v26.11 released!
  - Extends DynamicEmb's [hierarchical communication](./corelib/dynamicemb/DynamicEmb_APIs.md#choosing-communication-for-pooled-embeddings) to row-wise `EmbeddingBagCollection` training. With `use_index_dedup=True`, each requesting rank fetches unique rows and pools its bags locally. In the [SUM and MEAN benchmarks](./corelib/dynamicemb/benchmark/README.md#pooled-communication-sweep), switching from TorchRec all-to-all to hierarchical communication with the same deduplication gave median training step speedups of 2.74×–2.79× on H100 and GB300.
  - Adds [`DynamicEmbReplicaSync`](./corelib/dynamicemb/DynamicEmb_APIs.md#dynamicembreplicasync) for TorchRec 2D sparse parallelism. It synchronizes embeddings and optimizer state by key so replicas can store the same key in different hash slots.
  - Adds [`dist_type="hash_bucket"`](./corelib/dynamicemb/docs/global_bucket_layout_design.md) to keep bucket assignments stable when the GPU count changes. With the same full-size layout, HBM-only and host-only tables can restore checkpoints at a different world size without losing rows to bucket overflow.
  - Restores DynamicEmb [caching with an external parameter server](./corelib/dynamicemb/DynamicEmb_APIs.md#external-storage), extends [background erase by score](./corelib/dynamicemb/DynamicEmb_APIs.md#erase_by_score_async) to host-only tables, and saves 8 bytes per slot in fixed-capacity storage groups that allow eviction.
  - Enables concurrent requests across model instances in the [native KV-cache runtime](./corelib/recsys_kvcache_manager/README.md#native-kv-cache-runtime). The [HSTU AOTInductor example](./examples/hstu/inference_aoti/README.md#kv-cache-runtime-and-request-lifetime) demonstrates multi-instance C++ replay and tests CPU cache hits with Triton and FlexKV.
- **[2026/11/16]** 🎉v26.10 released!
  - Adds a hierarchical input and output dist to DynamicEmb for row-wise sharded `EmbeddingCollection`s (`output_dist="hierarchical"`): keys and rows move over NVLink inside a node and over GPU-initiated InfiniBand (NCCL GIN) between nodes, with each key deduplicated per node. It shortens the DynamicEmb `EmbeddingCollection` benchmark's training step by about 50%–80% against TorchRec's dists, on up to 32 H100 GPUs and on GB300 NVL72. See the [design doc](./corelib/dynamicemb/docs/hier_output_dist.md) and the [benchmark](./corelib/dynamicemb/benchmark/README.md).
  - Extends [DynamicEmb](./corelib/dynamicemb/README.md) with table-row-wise sharding, the FTRL optimizer (with group lasso), FP8 (`float8_e4m3fn`) table storage for row-wise Adagrad, probabilistic admission, per-key scores (`PRECISE_CUSTOMIZED`), and a background erase by score (`erase_by_score_async`) for time-to-live policies. See the [DynamicEmb APIs](./corelib/dynamicemb/DynamicEmb_APIs.md).
  - Makes DynamicEmb's exportable inference embedding collections configurable: each collection picks an indexer (fused identity, linear hash map or bit concatenation) and an NV-Embedding-Cache layer (GPU, LinearUVM, host memory, or a hierarchical GPU cache → host cache → NVHashMap or Redis). Indexer state is exported as sidecars that Python and C++ AOTI runtimes load, Redis-backed tables take incremental updates through an update coordinator, and a CPU-only build serves host-memory tables without a GPU. See the [end-to-end example](./corelib/dynamicemb/example/exportable_embedding/README.md) and the [HostLayer examples](./corelib/dynamicemb/example/host_embedding/README.md).
  - Adds layer-wise FlexKV KV-cache loading to [HSTU inference](./examples/hstu/inference/README.md) and an opt-in [Transformer backbone](./examples/hstu/inference/transformer.md) with FP8 DeepGEMM projections and FlashAttention 4 attention, up to 2.84× faster than its bf16 SDPA reference.
  - Speeds up [SID-GR inference](./examples/sid-gr-inference/README.md) decode with new default kernels contributed by Netflix: beam attention fused with its merge and a fused QK-norm + RoPE on Blackwell (SM10x), plus a vectorized beam-KV write. On B200 they are up to 3.3×, 1.7× and 3.7× faster than the kernels they replace.
  - Adds two examples: [AI-Search-Plugin](./examples/AI-Search-Plugin/README.md) for RL post-training of search agents on slime and verl, and [Feature-Extractor-Plugin](./examples/Feature-Extractor-Plugin/) for GPU feature extraction in Spark and Flink.
  - Moves the container to NGC PyTorch 26.07, with FBGEMM GPU 1.8.0, TorchRec 1.8.0, Triton Inference Server 26.07 and NV-Embedding-Cache 26.10, and builds DynamicEmb for GB300 (`sm_103`) by default.
- **[2026/9/13]** 🎉v26.08 released!
  - Adds [Talos](./corelib/talos/README.md), an agent-driven PyTorch optimization toolkit that profiles real workloads, optimizes one measured hotspot at a time, and independently verifies numerical correctness and end-to-end speedup. The included DIN, DIEN, HSTU, and OneRec workloads show 2.22×–3.29× speedups.
  - Adds DynamicEmb delta replay through `replay_increment()`, completing the `incremental_dump()` pipeline for synchronizing training updates to serving replicas without reloading a full checkpoint. See the [DynamicEmb API guide](./corelib/dynamicemb/DynamicEmb_APIs.md#replay_increment).
  - Adds weighted-SUM support for DynamicEmb-backed TorchRec `EmbeddingBagCollection` in training and evaluation, including mixed-dimension tables and fused forward/backward kernels. See [Weighted EmbeddingBagCollection](./corelib/dynamicemb/DynamicEmb_APIs.md#weighted-embeddingbagcollection).
  - Stores DynamicEmb checkpoints in each table's native `float32`, `float16`, or `bfloat16` precision, reducing checkpoint size for lower-precision tables while preserving compatibility with older float32 checkpoints.
  - Upgrades NV-Embedding-Cache and extends the [HSTU AOTInductor workflow](./examples/hstu/inference_aoti/README.md) with version-aware Python export and native C++ loading.
<details>
<summary>More</summary>

- **[2026/8/10]** 🎉v26.07 released!
  - Adds a `torch.export`-compatible RecSys KVCache backend and an end-to-end [HSTU AOTInductor inference workflow](./examples/hstu/inference_aoti/README.md) with packaged models, native C++ replay, a FlexKV-backed runtime, and Triton Server deployment; also publishes refreshed [AOTI and KV-cache benchmarks](./examples/hstu/inference_aoti/benchmark/README.md).
  - Improves [SID-GR inference](./examples/sid-gr-inference/README.md) with shared decode CUDA-graph memory pools and logits buffers, and adds opt-in, SGLang-compatible weight hot updates from disk or colocated CUDA IPC for slime-style RL workflows. See the [weight hot-update guide](./examples/sid-gr-inference/docs/weight_hot_update.md).
  - Extends [DynamicEmb](./corelib/dynamicemb/README.md) with compound `(TIMESTAMP, LFU)` eviction and optional JIT-compiled custom score functions, enabling policies such as time-decayed LFU.
  - Adds opt-in retention and readback of keys evicted from DynamicEmb's last storage tier through `EvictedItemMode.RETAIN_KEY` and `pop_evicted_keys()`, and upgrades `incremental_dump()` to return structured `DeltaDumpResult` records with keys, values, evicted keys, slot indices, and metadata. See the [DynamicEmb APIs](./corelib/dynamicemb/DynamicEmb_APIs.md).
- **[2026/7/14]** 🎉v26.06 released!
  - Optimizes the RecSys-FlexKV inference path (bulk `slot_mapping` device-to-host copy, vectorized slot expansion, batched onboarding, and SSD tier) and adds a FlexKV inference benchmark covering the three cache-tier hit paths (GPU-hit, host/CPU-hit, and SSD-hit). See [RecSys KVCache Manager](./corelib/recsys_kvcache_manager/README.md) and the [FlexKV CPU breakdown](./corelib/recsys_kvcache_manager/test/FLEXKV_CPU_BREAKDOWN.md).
  - Adds DynamicEmb incremental dump for LFU tables via a compound `LruLfu` score policy, and fixes the padded-buffer optimizer for mixed embedding dimensions and host VMM tensor sizing to avoid virtual-address-space exhaustion. See [DynamicEmb](./corelib/dynamicemb/README.md).
  - Updates FBGEMM for Blackwell HSTU attention and adds phase-selective CUDA-graph benchmark profiling with percentile (P10) reporting and attention heatmaps. See the [HSTU inference benchmark](./examples/hstu/inference/benchmark/README.md).
  - Extends [SID-GR inference](./examples/sid-gr-inference/README.md) with a shared-prefix-length argument and an environment-variable control for GR decode attention.
- **[2026/6/15]** 🎉v26.05 released!
  - Adds a new [SID-GR inference example](./examples/sid-gr-inference/README.md) for large-beam generative retrieval serving and benchmarking.
  - Enables HSTU + DynamicEmb end-to-end training on Blackwell (`sm_100`) and refreshes HSTU benchmark fixes, docs, and training examples.
  - Extends beam-search decode attention to SM8x and improves DynamicEmb, segmented unique, and FlexKV benchmark coverage.
- **[2026/5/20]** 🎉v26.04 released!
  - Refactors the previous async KV-cache manager into a standalone [RecSys KVCache Manager package](corelib/recsys_kvcache_manager/), a new FlexKV backend for multi-node/multi-tier KV storage, LLM-style KV APIs, and updated HSTU inference examples.
  - Introduces a new [beam-search decode attention kernel](./corelib/gr_decode_atten/) and CuTe kernels plus a `generate_beam_decode()` entry point, enabling more efficient KV-cache-based beam generation for the SID-GR model with vectorized masking utilities.
- **[2026/4/14]** 🎉v26.03 released!
  - We added Torch export and AOTInductor packaging for end-to-end HSTU C++ inference. See the [HSTU inference overview](./examples/hstu/inference/README.md) and the [C++ inference guide](./examples/hstu/inference_aoti/guide_to_hstu_aoti_inference_setup.md).
  - We improved DynamicEmb with table fusion and expansion, relaxed embedding-table alignment (no longer power-of-two), and capacity sizing aligned to `bucket_capacity`. See [DynamicEmb](./corelib/dynamicemb/README.md).
  - We added an HSTU end-to-end training benchmark suite with progressive optimizations. See the [HSTU training benchmark](./examples/hstu/training/benchmark/README.md) and [E2E benchmark notes](./examples/hstu/training/benchmark/E2E_BENCHMARK.md).
  - We published HSTU inference benchmark results on B200 in the [HSTU inference benchmark](./examples/hstu/inference/benchmark/README.md).
  - We migrated HSTU attention to `fbgemm_gpu_hstu`, removed the legacy compatibility layer, and improved the training stack (fewer device-to-host syncs in jagged tensor handling, balancer tuning, and debug logging). See [HSTU training setup](./examples/hstu/training/README.md).

- **[2026/2/13]** 🎉v26.01 released!
  - We optimized HSTU KVCacheManager, moving Python-based KV cache management to optimized C++ implementation with asynchronous onload/offload operation and compression support. [Benchmark](https://github.com/NVIDIA/recsys-examples/tree/main/examples/hstu/inference/benchmark#1-end-to-end-inference-performance) shows onload and offload latency can be fully hidden under HSTU inference.
  - We introduced a HSTU training optimization with workload-balanced batch shuffling for data parallel training.
  - We added caching and prefetching support for `EmbeddingBagCollection`.

- **[2026/1/13]** 🎉v25.12 released!
  - Added Triton Inference Server support for HSTU inference. Follow [the HSTU inference Triton example](./examples/hstu/inference/README.md#example-hstu-model-inference-with-triton-inference-server) to try it out.
  - We introduced our first semantic-id retrieval model example. Follow the semantic‑id retrieval (sid_gr) [documentation](https://github.com/NVIDIA/recsys-examples/tree/main/examples/sid_gr) to run it. 

- **[2025/12/10]** 🎉v25.11 released!
  - DynamicEmb supports embedding admission, that decides whether a new feature ID is allowed to create or update an embedding entry in the dynamic embedding table. By controlling admission, the system can prevent very rare or noisy IDs from consuming parameters and optimizer state that bring little training benefit.

- **[2025/11/11]** 🎉v25.10 released!
  - HSTU training example supports sequence parallelism.
  - DynamicEmb supports LRU score checkpointing, gradient clipping.
  - Decouple scaling sequence length from the maximum sequence length limit in HSTU attention and extend HSTU support to the SM89 GPU architecture for training.

- **[2025/10/20]** 🎉v25.09 released!
  - Integrated prefetching and caching into the HSTU training example.
  - DynamicEmb now supports distributed embedding dumping and memory scaling.
  - Added kernel fusion in the HSTU block for inference, including KVCache fixes.
  - HSTU attention now supports FP8 quantization.

- **[2025/9/8]** 🎉v25.08 released!
  - Added cache support for DynamicEmb, enabling seamless hot embedding migration between cache and storage.
  - Released an end-to-end HSTU inference example, demonstrating precision aligned with training.
  - Enabled evaluation mode support for DynamicEmb.

- **[2025/8/1]** 🎉v25.07 released!
  - Released HSTU inference benchmark, including a paged KV-cache HSTU kernel, a KV-cache manager based on TensorRT-LLM, CUDA graph, and other optimizations.
  - Added support for Tensor Parallelism in the HSTU layer.

- **[2025/7/4]** 🎉v25.06 released!
  - DynamicEmb lookup module performance improvements and LFU eviction support.
  - Pipeline support for HSTU example, recompute support for HSTU layer, and customized CUDA ops for jagged tensor concat.

- **[2025/5/29]** 🎉v25.05 released! 
  - Enhancements to DynamicEmb functionality, including support for EmbeddingBagCollection, truncated normal initialization, and initial_accumulator_value for Adagrad.
  - Fusion of operations like layernorm and dropout in the HSTU layer, resulting in about 1.2x end-to-end speedup.
  - Fix convergence issues on the Kuairand dataset.
</details>

For more detailed release notes, please refer to our [releases][releases].

# Get Started
The examples we supported:
- [HSTU recommender examples](./examples/hstu/README.md)
- [HSTU inference](./examples/hstu/inference/README.md) — KV cache, Triton Inference Server, [C++ AOTInductor](./examples/hstu/inference_aoti/guide_to_hstu_aoti_inference_setup.md)
- [SID based generative recommender examples](./examples/sid_gr/README.md)
- [SID-GR inference example](./examples/sid-gr-inference/README.md)

# Benchmarks
- [HSTU inference](./examples/hstu/inference/benchmark/README.md)
- [HSTU training](./examples/hstu/training/benchmark/README.md)
- [Dynamic embedding](./corelib/dynamicemb/benchmark/README.md)

# Contribution Guidelines
Please see our [contributing guidelines](./CONTRIBUTING.md) for details on how to contribute to this project.

# Resources
## Video
- [RecSys Examples 中的训练与推理优化实践](https://www.bilibili.com/video/BV1msMwzpE5B?buvid=638d217658211387f0a20e730604a780&from_spmid=united.player-video-detail.drama-float.0&is_story_h5=false&mid=V%2FD40L0stVy%2BZTgWdpjtGA%3D%3D&plat_id=116&share_from=ugc&share_medium=iphone&share_plat=ios&share_session_id=2DD6CE30-B189-4EEC-9FD4-8BAD6AEFE720&share_source=WEIXIN&share_tag=s_i&spmid=united.player-video-detail.0.0&timestamp=1749773222&unique_k=Sjcfmgy&up_id=1320140761&vd_source=7372540fd02b24a46851135aa003577c)
- [基于CUTLASS 3 的HSTU attention 算子开发与优化](https://www.bilibili.com/video/BV1TsMwzWEzS?buvid=638d217658211387f0a20e730604a780&from_spmid=united.player-video-detail.drama-float.0&is_story_h5=false&mid=V%2FD40L0stVy%2BZTgWdpjtGA%3D%3D&plat_id=116&share_from=ugc&share_medium=iphone&share_plat=ios&share_session_id=2DD6CE30-B189-4EEC-9FD4-8BAD6AEFE720&share_source=WEIXIN&share_tag=s_i&spmid=united.player-video-detail.0.0&timestamp=1749773222&unique_k=Sjcfmgy&up_id=1320140761&vd_source=7372540fd02b24a46851135aa003577c&spm_id_from=333.788.videopod.sections)

## Blog
- [NVIDIA Platform Delivers Lowest Token Cost Enabled by Extreme Co-Design](https://developer.nvidia.com/blog/nvidia-extreme-co-design-delivers-new-mlperf-inference-records/)
- [NVIDIA recsys-examples: 生成式推荐系统大规模训练推理的高效实践（上篇）](https://mp.weixin.qq.com/s/K9xtYC3azAccShpJ3ZxKbg)

# Community
Join our community channels to ask questions, provide feedback, and interact with other users and developers:
- GitHub Issues: For bug reports and feature requests
- [NVIDIA Developer Forums](https://forums.developer.nvidia.com/)

# References
If you use RecSys Examples in your research, please cite:

```
@Manual{,
  title = {RecSys Examples: A collection of recommender system implementations},
  author = {NVIDIA Corporation},
  year = {2024},
  url = {https://github.com/NVIDIA/recsys-examples},
}
```

For more citation information and referenced papers, see [CITATION.md](./CITATION.md).

# License

Unless otherwise noted, recsys-examples is licensed under the
[Apache License, Version 2.0](./LICENSE). See [BSD_NOTICES](./BSD_NOTICES)
for the BSD terms retained for the HSTU Triton examples and training pipeline.
Third-party dependencies retain their own licenses.

[releases]: https://github.com/NVIDIA/recsys-examples/releases
