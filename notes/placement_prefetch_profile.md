# prefetch_with_placement 的 kernel、异步拷贝与 CPU 时间线

测量代码为 `56ceacca`（最近一次实现变更 `18b9f7e3`）。EOS `eos0229`，H100 SXM 80 GB，10 张 FP32 D128 表，cache footprint ratio 0.8，每批 1,048,570 个 sequence 位置，8 个 OpenMP 线程。SGD 和 Adam 各用一块 GPU，绑定到对应的本地 CPU。显式选择 placement（`DEMB_INCLUSIVE_LOOKUP_IMPL=reserve`），无 admitter，forward 内发起 prefetch。主表使用这条路径的默认调度，即辅助 stream、padded 初始化、PDL 关闭、host writeback 为 auto。

先预热完整的 100 批。增长阶段清空两级索引后重放，取第 1–99 批，第 0 批单独排除。稳态重放相同的 100 批。1% 新输入阶段每批替换 10,486 个位置。三种调度轮换，各自覆盖相同的一组 batch ID。计数给出逐批最小–最大，耗时均为每次调用的算术平均，单位 ms。这些是有 Nsight 插桩的耗时。

## 一次调用的代价

| 优化器 | 阶段 | kernel 数 | MemcpyAsync 次数 | 设备 memset 次数 | CPU 函数墙钟 | 提交线程 CPU 时间 | 入口至 CPU/GPU 都完成 | GPU kernel 并集 | 主 exchange kernel |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| SGD | 增长 | 40–64 | 6–18 | 7–11 | 2.418 | 2.359 | 3.203 | 2.567 | 0.629 |
| SGD | 稳态重放 | 53–55 | 16–17 | 10–11 | 3.620 | 3.410 | 3.625 | 3.105 | 2.259 |
| SGD | 1% 新输入 | 60–62 | 18–19 | 10–11 | 6.212 | 4.673 | 6.212 | 3.203 | 2.295 |
| ADAM | 增长 | 42–66 | 6–7 | 7–11 | 1.967 | 1.964 | 4.263 | 3.842 | 1.853 |
| ADAM | 稳态重放 | 53–55 | 4–5 | 10–11 | 1.312 | 1.308 | 8.694 | 8.395 | 7.236 |
| ADAM | 1% 新输入 | 62–64 | 5–6 | 10–11 | 1.614 | 1.604 | 8.809 | 8.447 | 7.413 |

CPU 函数墙钟量到 Python 函数返回，包含提交、等待和 OpenMP scatter。提交线程 CPU 时间来自 `thread_time_ns`，包括该线程忙等及参与 scatter 的时间。worker 线程的 CPU 时间未累加。完成列取函数退出与该函数发出的最后一项 GPU 活动结束两者的较晚者。

SGD 的 1% 新输入阶段第 0 批触发一次 215.744 ms 的 cudaMalloc，函数墙钟达 219.38 ms，已计入均值。为区分偶发分配和常见批次，下表同时列出该阶段的分布。

| 优化器 | 1% 新输入 CPU 墙钟中位数 | 第 95 百分位（nearest rank） | 最大值 | 最大值所在 batch |
| --- | --- | --- | --- | --- |
| SGD | 4.025 | 4.234 | 219.376 | 0 |
| ADAM | 1.601 | 1.633 | 2.337 | 92 |

## 稳态时间线怎么读

**SGD** 平均在入口后 3.620 ms 返回。bulk exchange 持续 2.259 ms。其间有 1.957 ms 同时进行 D2H，有 0.949 ms 同时进行 CPU scatter，其中 0.847 ms 三者同时进行。写回使用独立 CUDA stream，CPU 等待第 i 块完成时，后续块已排入 writer stream。

**Adam** 平均在入口后 1.312 ms 返回，入口至设备工作和函数全部完成为 8.694 ms。主 stream 的 exchange 持续 7.236 ms，和辅助 stream 的 sequence gather 同时在途 7.229 ms。此处尾部主要在 GPU 上，host 已可执行后续代码。

## 稳态的 kernel 分布

| 按发射归属分组 | SGD 次数 | SGD kernel 时间和 | Adam 次数 | Adam kernel 时间和 |
| --- | --- | --- | --- | --- |
| Storage lookup/admit/insert、选出满桶输入、淘汰和恢复 score | 6–8 | 0.127 | 6–8 | 0.132 |
| Cache lookup/insert/evict，含按桶排序、warp lookup、rank、reserve、finish | 18 | 0.517 | 18 | 0.516 |
| 压缩 placement 列表（此配置 4 组 CUB select，各 2 次 launch） | 8 | 0.028 | 8 | 0.028 |
| 行索引、victim 快照和 sequence 掩码等准备 | 7 | 0.090 | 7 | 0.202 |
| 查 victim 是否仍在 storage、解析 row、生成 write_rows | 4 | 0.040 | 4 | 0.040 |
| 生成 exchange 地址排序键、CUB radix sort | 7 | 0.041 | 7 | 0.050 |
| exchange_flat_rows_kernel | 1 | 2.259 | 1 | 7.236 |
| fresh 初始化 | 0 | 0.000 | 0 | 0.000 |
| 本次 prefetch 的 sequence gather | 1 | 0.425 | 1 | 7.426 |
| 写 pending_rows 等收尾 | 1 | 0.003 | 1 | 0.003 |

两种优化器各有 99/100 个稳态默认配置批次发射 53 个 kernel。第 0 批刷新 storage load，bucket_sizes 向 int64 转换并求和，多出 unrolled_elementwise_kernel 和 reduce_kernel，以及 8 B 的异步 D2H。增长期 cache 从较空变为 nearly full、victim 开始出现，kernel 数随批次变化。

按实际 CUDA launch 计数，包含 ATen 和 CUB。各组时间为 kernel 起止时间之和，同时执行的 kernel 分属各组，因此不能把各组耗时相加当作关键路径。PDL 下同理，gather 的 kernel 存活时间可能包含依赖等待。函数之前的 segmented unique、函数返回后 forward 对 backing miss 的第二次 gather、反向传播均在范围外。

## CPU 时间花在哪里

| 优化器 | 阶段 | kernel launch API | memcpy API 合计 | 其中 compact 计数 D2H | 显式同步 API | 其他 CUDA API | CPU scatter 墙钟 | 其余 host 墙钟 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| SGD | 增长 | 0.161 | 1.086 | 1.039 | 0.169 | 0.067 | 0.273 | 0.663 |
| SGD | 稳态重放 | 0.175 | 0.520 | 0.454 | 1.157 | 0.088 | 0.989 | 0.690 |
| SGD | 1% 新输入 | 0.221 | 0.559 | 0.474 | 1.031 | 2.266 | 1.213 | 0.922 |
| ADAM | 增长 | 0.171 | 1.072 | 1.036 | 0.007 | 0.060 | 0.000 | 0.657 |
| ADAM | 稳态重放 | 0.180 | 0.470 | 0.444 | 0.003 | 0.059 | 0.000 | 0.600 |
| ADAM | 1% 新输入 | 0.222 | 0.512 | 0.474 | 0.003 | 0.088 | 0.000 | 0.789 |

除 compact 子列外，同一行各项相加约等于函数墙钟。显式同步包括 `cudaEventSynchronize` 和 `cudaStreamSynchronize`。`cudaStreamWaitEvent` 在设备流中建立依赖，归入其他 CUDA API。scatter 为从进入至退出实际 OpenMP scatter 的区间，包含 worker 协作及等待。其余 host 含 Python、C++、分配器、采集开销和可能的调度间隙，不能全部解释为 Python 计算。

两种优化器在 compact 末尾都调用 `counts.cpu()`。这次小 D2H 的 host API 要等前面的 storage、cache、compaction 执行到可读位置。故 memcpy API 耗时可能明显长于 copy engine 搬运计数本身。SGD 还逐块等待 victim payload 到达 pinned buffer，Adam 的 auto 路径由 SM 直接写回 1,536 B 的 backing 行。

## 设备侧 copy 与重叠

| 优化器 | 阶段 | H2D / D2H / D2D 次数 | D2H MB | D2D MB | D2H DMA 时间 | D2D DMA 时间 | exchange ∩ D2H | exchange ∩ scatter | exchange ∩ D2H ∩ scatter | exchange ∩ init | exchange ∩ gather |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| SGD | 增长 | 0 / 2–14 / 4 | 21.673 | 7.373 | 0.419 | 0.015 | 0.138 | 0.055 | 0.054 | 0.352 | 0.196 |
| SGD | 稳态重放 | 0 / 13–14 / 3 | 85.823 | 6.940 | 1.980 | 0.014 | 1.957 | 0.949 | 0.847 | 0.000 | 0.425 |
| SGD | 1% 新输入 | 0 / 14–15 / 4 | 91.771 | 7.488 | 2.078 | 0.017 | 1.933 | 1.016 | 0.973 | 0.087 | 0.734 |
| ADAM | 增长 | 0 / 2–3 / 4 | 0.000080 | 7.373 | 0.005 | 0.015 | 0.000 | 0.000 | 0.000 | 1.000 | 0.767 |
| ADAM | 稳态重放 | 0 / 1–2 / 3 | 0.000072 | 6.940 | 0.003 | 0.014 | 0.000 | 0.000 | 0.000 | 0.000 | 7.229 |
| ADAM | 1% 新输入 | 0 / 1–2 / 4 | 0.000080 | 7.488 | 0.005 | 0.016 | 0.000 | 0.000 | 0.000 | 0.507 | 4.174 |

稳态 SGD 平均每批分块搬运 83.22 MB victim values，另有 2.60 MB 的行号和 table ID。payload 以 8 MiB 为块，最后一块可更短。Adam 稳态仍有 compact 的小 D2H 和设备内 D2D。两种优化器都在 exchange kernel 里直接读 mapped host backing，这部分流量不会显示为 H2D memcpy。Adam 的 SM 写回也不会显示为 D2H memcpy。MB 按十进制计。

交集列直接取同一批次实际区间相交，再跨批平均。kernel、DMA、scatter 三方相交的时间已包含在两两交集中。Nsight 的 kernel 边界能说明执行区间重叠，无法给出同时占用的 SM 数量或有效带宽。

## 实际时间线

每图为 batch 85 的单次真实记录，横轴从函数入口起算，虚线为 CPU 返回。GPU placement/prep 汇总主 stream 上的小 kernel，init/gather 单列。DMA 显示 CUPTI memcpy 活动，GPU memset 已单列计数，图中省略。CPU memcpy/sync 行分别以蓝、紫色显示 API 墙钟，橙色块为直接测得的 CPU scatter。SGD 和 Adam 使用独立横轴，按各自的刻度阅读。

### 稳态重放

![稳态重放下 SGD 和 Adam 的实测时间线](placement_timeline_steady.png)

### 1% 新输入

![1% 新输入下 SGD 和 Adam 的实测时间线](placement_timeline_churn.png)

### 增长

![增长下 SGD 和 Adam 的实测时间线](placement_timeline_growth.png)

## 开关对照

以下使用同次采集中的 in-place 初始化。side 将 init、gather 排在辅助流，host PDL 在有 fresh 行时等待辅助流初始化完成，再在 producer 流发射 PDL gather。稳态没有 fresh 行。

| 优化器 | 阶段 | side / host PDL kernel 数 | side / host PDL CPU 墙钟 | side / host PDL 入口至完成 | side / host PDL exchange ∩ gather |
| --- | --- | --- | --- | --- | --- |
| SGD | 增长 | 35–59 / 35–59 | 2.327 / 2.897 | 3.338 / 3.481 | 0.024 / 0.020 |
| SGD | 稳态重放 | 53 / 53 | 3.613 / 3.528 | 3.621 / 3.542 | 0.425 / 2.261 |
| SGD | 1% 新输入 | 57 / 57 | 3.960 / 4.007 | 3.961 / 4.007 | 0.743 / 2.237 |
| ADAM | 增长 | 35–59 / 35–59 | 1.827 / 2.909 | 4.259 / 4.295 | 0.713 / 0.718 |
| ADAM | 稳态重放 | 53 / 53 | 1.296 / 1.215 | 8.685 / 8.442 | 7.213 / 7.179 |
| ADAM | 1% 新输入 | 57 / 57 | 1.461 / 1.595 | 8.859 / 8.910 | 3.250 / 7.362 |

## 复核方式

EOS 作业 `6898408`，数据目录 `/lustre/fsw/coreai_devtech_all/jiashuy/placement-timeline-20261217a/out`。使用 `git archive` 导出的提交，额外标记函数、victim 查找、每块 D2H 发射、事件等待及 CPU scatter。带标记的扩展与本次快照逐目录比对过 `src`、`include` 和 `setup.py`，原生插桩位于 host_writeback。按函数 NVTX 内发射线程的 CUDA API、同进程 CUPTI correlation ID 归属设备活动，因此函数返回后才执行完的 kernel 也计入。每个配置校验每批 memcpy API 数与实际 copy 活动数一致。

本机复核材料在 [采集和分析目录](../experiments/placement_profile/) 中，包括逐批指标、时钟、Nsight 原始报告和 SQLite。


## 双 stream + PDL 的实际依赖

此处测量当前实现的 DYNAMICEMB_SEQUENCE_PDL=1、DYNAMICEMB_INPLACE_FRESH=1、DYNAMICEMB_PDL_COMBINED_WAIT=host。使用原有同步 host 写回，表中单位为 ms/批。

1. 主流先保存 cache victim，再记录辅助流依赖的事件。主流完成 victim 的 storage 查找，排序并发射 bulk exchange。exchange 在 kernel 开头触发 programmatic launch completion。
2. 有 fresh 时，host 在 bulk 入队后向辅助流发射 in-place 初始化，记录 ready 事件，并在 CPU 上同步该事件。随后向**主流**发射 PDL gather，同时收集 hit 和 fresh；稳态没有初始化，直接发 gather。依赖 backing 填回的输出留给后续 forward gather。
3. PDL gather 在末尾执行 cudaGridDependencySynchronize。trace 中 gather 与 exchange 高度重叠说明它们同时在途，其中可能含 gather 尾部等待；单凭区间不能推算有效访存重叠。SGD 随后还向 writer stream 提交 victim D2H 并在 host scatter。这里“两流”指计算流，SGD 的 writer 是另一条传输流。

| 优化器 | 阶段 | CPU 等 init | exchange | init ∩ exchange | gather ∩ exchange | D2H ∩ exchange | CPU scatter | CPU 返回 | 入口至完成 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| SGD | 增长 | 0.586 | 0.535 | 0.492 | 0.020 | 0.017 | 0.277 | 2.897 | 3.481 |
| SGD | 稳态 | 0.000 | 2.262 | 0.000 | 2.261 | 1.969 | 1.002 | 3.528 | 3.542 |
| SGD | 1% 新输入 | 0.056 | 2.338 | 0.063 | 2.237 | 2.039 | 1.225 | 4.007 | 4.007 |
| ADAM | 增长 | 1.074 | 1.719 | 0.972 | 0.718 | 0.000 | 0.000 | 2.909 | 4.295 |
| ADAM | 稳态 | 0.000 | 7.180 | 0.000 | 7.179 | 0.000 | 0.000 | 1.215 | 8.442 |
| ADAM | 1% 新输入 | 0.123 | 7.502 | 0.116 | 7.362 | 0.000 | 0.000 | 1.595 | 8.910 |

增长期 SGD 的 init 与 exchange 重叠 0.492 ms，等 init 完成后 gather 与 exchange 只剩 0.020 ms 交集。稳态 SGD 的 gather 与 exchange 重叠 2.261 ms，Adam 重叠 7.179 ms。两条路径在增长期让 CPU 等待 init 的成本明显大于稳态。

![主流、辅助流、CPU 和 D2H 的 PDL 时间线](placement_timeline_dual_stream_pdl.png)

## 后台写回实验

在同一台 H100 上，以 DYNAMICEMB_BACKGROUND_WRITEBACK=1 实验模式比较两种调度。每个计时块连续运行 100 批，只在块边界 drain 后台任务并同步 GPU。每种调度和开关组合先预热 100 批（含 worker 和 OpenMP 线程），再正逆交替跑四轮。未开启 Nsight 的连续训练时间包含最后的 drain，按 100 批摊销；增长包含清空索引后的第 0 批。side 和 host PDL 均使用 in-place 初始化，SGD 每行 512 B。

训练线程已有的 producer event 保证 worker 看到完整的 victim 快照和写回行号。每个 backing 对象最多有一份写回在途。单个 worker 提交分块 D2H、等待事件并调用 OpenMP scatter；原生调用释放 Python GIL。使用同一 backing 的下一次值访问、扩容或 flush 会先 join，申请长期持有的 tensor、指针表或 flat view 会先 join 并切回同步写回。默认开关关闭。

| 阶段 | 调度 | prefetch 主线程 ms 同步 → 后台 | 下一次 backing join ms/批 | 连续训练 ms/批 同步 → 后台 | 相对变化 |
|---|---|---:|---:|---:|---:|
| 稳态 | side | 3.507 → 1.284 | 0.022 | 4.760 → 4.612 | -3.1% |
| 稳态 | host | 3.416 → 1.228 | 0.023 | 4.702 → 4.596 | -2.2% |
| 1% 新输入 | side | 3.845 → 1.425 | 0.023 | 5.090 → 4.860 | -4.5% |
| 1% 新输入 | host | 3.813 → 1.487 | 0.024 | 5.026 → 4.847 | -3.6% |
| 增长 | side | 2.149 → 1.655 | 0.016 | 4.170 → 3.998 | -4.1% |
| 增长 | host | 2.685 → 2.208 | 0.016 | 4.249 → 3.972 | -6.5% |

join 列是调用线程在 Future.result() 中的墙钟（含已完成任务的检查，以及块末最后一次 drain）。负百分比表示每批耗时下降。四轮为同机配对测量，可结合原始分轮结果判断波动。

另一次 Nsight Systems 采集使用每配置 100 个连续训练批，统计中间 98 批。worker 在 prefetch 返回后继续执行，也可跨入下一批 prefetch。表中两组重叠时间直接取实际 trace 区间交集。

| 阶段 | 调度 | worker 总时长 | worker 在本批 prefetch 返回之后 | worker 与下批 prefetch 重叠 | 下批 join | exchange ∩ victim D2H 同步 → 后台 |
|---|---|---:|---:|---:|---:|---:|
| steady | side | 2.353 | 2.276 | 0.010 | 0.007 | 1.969 → 1.961 |
| steady | host | 2.295 | 2.236 | 0.000 | 0.007 | 1.995 → 1.978 |
| churn | side | 2.399 | 2.319 | 0.000 | 0.007 | 2.035 → 2.020 |
| churn | host | 2.349 | 2.258 | 0.000 | 0.008 | 2.014 → 2.007 |

在完整训练循环中，下一批进入 placement 之前还有 op:segmented_unique。该路径将 table_offsets 搬至主机以获得 total_unique 和逐表长度。CPU 提前提交下一批后，较早抵达这个同步点。以下为这个 NVTX 范围内训练线程的显式同步 API 时间（同次 trace，ms/批）。

| 阶段 | 调度 | 同步写回 | 后台写回 |
|---|---|---:|---:|
| steady | side | 0.473 | 2.526 |
| steady | host | 0.509 | 2.552 |
| churn | side | 0.396 | 2.516 |
| churn | host | 0.363 | 2.373 |

针对 cache/storage placement、跨 stream 写回、紧接着读回刚淘汰的行、扩容、导出与错误传播等场景，EOS 运行 141 项测试全部通过。性能数字为 D128 SGD；本次后台开关沿用原有 host-writeback 资格判断，默认配置的 D128 Adam 仍由 GPU 写回。

![连续两批的后台写回与 PDL 时间线](placement_background_pdl.png)

EOS 作业 6898408，独立实验目录 /lustre/fsw/coreai_devtech_all/jiashuy/placement-writeback-20261217a。 [逐批采样与 Nsight 报告](../experiments/background_writeback/out/)。


## 合并 placement 分类与 exchange 输入生成

对照为 `8711530a` 的 placement 路径。新实现复用 cache 的发布 kernel，每个 128 线程 block 同时统计 miss、fresh、backfill、rejected、victim。随后一次前缀和给每个 block 分配各列表的写入位置。读取全批计数后，按实际长度分配输出，单个 kernel 按原输入顺序写出 exchange 和初始化所需的行号、key、table ID。forward 自己发起 prefetch 时，这个 kernel 同时写出可提前 gather 和仍需等待 backing 的两组 slot。显式 prefetch 将 embedding 读取留给 forward。backfill 仅返回是否存在。

以约 43.3 万个 unique key、关闭准入和指标记录为例，旧 compact 为四组位置各预留整批长度，合计约 13.9 MB。新实现为每个 block 保存一个打包计数和五个偏移，约 0.16 MB，最终行数组按实际长度另外分配。这两个数按张量形状计算，仅比较列表构造的中间存储。

### 连续训练实测

EOS H100 SXM，10 张 FP32 D128 表，cache footprint ratio 0.8，每批 1,048,570 个 sequence 位置。选择 reserve placement、in-place fresh，开启后台写回，SGD 使用 host worker，Adam 在 GPU 写回。每种调度预热完整 100 批。旧、新 Python 路径在同一进程运行，各调用对应的原生 op。每个配置按 AB/BA 交替四轮，每轮 100 批，计时包含 embedding forward、backward、轮末 GPU 同步和后台写回完成。增长阶段每轮先清空两级索引。显式 prefetch 用独立 stream，当批 forward 等其就绪。下列为未开启 Nsight 时的算术平均，单位 ms/批。

| 优化器 | 调度 | 稳态训练 旧 → 新 | 缩短 | 稳态 prefetch CPU 墙钟 旧 → 新 | 增长训练 旧 → 新 | 缩短 |
|---|---|---:|---:|---:|---:|---:|
| SGD | forward 双 stream | 4.671 → 4.527 | 3.08% | 1.330 → 1.153 | 4.022 → 3.875 | 3.65% |
| SGD | forward 双 stream + PDL | 4.651 → 4.525 | 2.71% | 1.260 → 1.101 | 4.068 → 3.805 | 6.45% |
| SGD | 显式 prefetch | 4.809 → 4.703 | 2.21% | 1.193 → 1.089 | 3.515 → 3.447 | 1.93% |
| ADAM | forward 双 stream | 9.479 → 9.310 | 1.78% | 1.192 → 1.059 | 5.499 → 5.316 | 3.32% |
| ADAM | forward 双 stream + PDL | 9.228 → 9.116 | 1.22% | 1.138 → 1.007 | 5.330 → 5.076 | 4.78% |
| ADAM | 显式 prefetch | 9.394 → 9.272 | 1.30% | 1.124 → 1.005 | 4.946 → 4.881 | 1.32% |

使用 placement 的默认初始化和写回设置复测，关闭 in-place fresh、PDL 和后台写回。forward 内发起 prefetch，仍按相同规则交替四轮，每轮 100 批。

| 优化器 | 稳态整步 旧 → 新，ms/批 | 缩短 | 增长整步 旧 → 新，ms/批 | 缩短 |
|---|---:|---:|---:|---:|
| SGD | 4.688 → 4.579 | 2.33% | 3.964 → 3.791 | 4.36% |
| ADAM | 9.416 → 9.249 | 1.78% | 5.369 → 5.235 | 2.50% |

### 放在 dense 前反向旁边

同一组输入，每个样本拼接十张表的 embedding，接 BF16 全连接 1280→512、ReLU、全连接 512→128。loss 的梯度实际传回 embedding，dense 参数也执行 SGD 更新。当前批 embedding forward 完成后，独立流可以开始下一批显式 prefetch。主流先排入当前批 dense 前反向，再提交下一批 prefetch 和当前批 embedding backward。最多提前一批。下表计入全部训练工作，表中优化器指 embedding 的优化器。

| 优化器 | 含 dense 的整步墙钟 旧 → 新，ms/批 | 缩短 | 四轮配对各省多少 ms/批 |
|---|---:|---:|---|
| SGD | 6.782 → 6.623 | 2.35% | 0.178, 0.163, 0.144, 0.153 |
| ADAM | 11.518 → 11.295 | 1.93% | 0.177, 0.215, 0.232, 0.267 |

### Kernel 与 D2H

Nsight Systems 独立采集稳态的 100 批。按 prefetch 函数范围内调用线程发射的 CUDA API 关联 GPU 活动，包含该线程向辅助流发射的 kernel。表中 kernel 数列为逐批范围。计数 D2H 的 host 时间包含等待上游 GPU 工作到达该拷贝的时间，按关联的 memcpy 与同范围显式同步 API 的墙钟之和统计。

| 优化器 | 调度 | prefetch kernel/批 旧 → 新 | 分类计数 D2H/批 旧 → 新 | 计数 D2H 的 host 时间 旧 → 新，µs |
|---|---|---:|---:|---:|
| SGD | forward 双 stream | 53 → 39 | 1 → 1 | 633.6 → 550.8 |
| SGD | forward 双 stream + PDL | 53 → 39 | 1 → 1 | 495.6 → 560.5 |
| SGD | 显式 prefetch | 49 → 38 | 1 → 1 | 510.3 → 566.1 |
| ADAM | forward 双 stream | 53 → 39 | 1 → 1 | 681.4 → 584.7 |
| ADAM | forward 双 stream + PDL | 53 → 39 | 1 → 1 | 534.8 → 584.9 |
| ADAM | 显式 prefetch | 49 → 38 | 1 → 1 | 540.6 → 586.6 |

100 批中两种优化器的 kernel 数变化一致。forward 内两种调度每批的 D2D memcpy 由 3 次降到 0 次，共省去约 6.94 MB。显式 prefetch 由 1 次降到 0 次。新前缀和实测约 7.8–7.9 µs，生成行和序列索引的 kernel 为 13.1–14.7 µs。显式 prefetch 和 PDL 场景下，CPU 在计数拷贝处的等待反而有所增加，但整个 prefetch 的 CPU 墙钟下降。单个同步 API 的耗时取决于 host 何时发出它。

普通批次保留一次 placement 控制计数的 D2H。host 用这些计数按实际长度分配后续 tensor，并在 cache 放不下整批时立即抛错。该统计范围排除 prefetch 之前的 segmented unique，也将 SGD 的 victim payload D2H 与控制计数分开。密集模型一节使用指定的 MLP 和单 GPU，生产模型的通信、算子组合和下一批就绪时间都会改变整步收益。

对于启用 retain 或下一级存储的混合 victim 批次，单独构造一半 victim 仍在 storage 的输入，固定查找结果，核对输出 key、table ID 和送往下一级的 value 后，用 Nsight 重复采集八次。exchange 的去向判断和结果收集从 **3 次 D2H 减为 1 次**。storage 淘汰部分成功、部分失败时，已有的 `n_full - n_failed` 给出了准确长度，保留有效 victim 的额外 D2H 从 **1 次减为 0 次**。两个数字分别按各自代码范围统计。

最终源码在 EOS 重新构建后，placement、跨 stream、拒绝与回写、admission、retain 相关测试共 178 项通过。跨 block 的回归覆盖空批、尾块、超过 256 个 block、uint64 高位 key，以及 padded 和 in-place 两种初始化输入。EOS 作业 `6898408`，实验目录 `/lustre/fsw/coreai_devtech_all/jiashuy/placement-compact-20261217a/out`。
