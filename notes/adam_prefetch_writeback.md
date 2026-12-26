# Adam victim 写回、prefetch 隐藏的延迟与 H2D 分块

含 dense 的连续训练中，Adam 即使在 forward 内才加载，也从后台分块写回获益：4 KiB 为 12.443 → 11.648 ms/批，THP 为 12.437 → 11.738 ms/批。固定后台写回，再使用深度 5，分别降到 8.465 和 8.838 ms/批。4 KiB 的同步分块写回为 13.696 ms/批。

深度 5 下，两个页策略的 80 个稳态样本在 forward 到达时均已就绪；按需时 forward 尚需等待 7.397 和 7.476 ms/批。4 KiB 的 bulk exchange 与其他批 dense/反向的 GPU kernel 实际重叠 3.301 ms/批。减少的 forward 等待、实际执行重叠、训练墙钟收益分别计量。

读侧 16 MiB 等块和渐增块都让首个 H2D 更早开始。4 KiB 的三种块大小训练墙钟为 8.612、8.610、8.635 ms/批，THP 以 48 MiB 等块均值最低。保留 48 MiB 等块作为本实验对照。

EOS eos0034，H100 SXM 80 GB，代码 66ef60e4，10 张 FP32 D128 Adam 表，cache footprint ratio 0.8，每批 1,048,570 个 sequence 位置。端到端结果来自同配置四轮、每轮连续 500 批的墙钟均值，含队列填充、末尾排空及后台写回。100 批输入循环五次，已预热，同一页策略内使用同一模型、轮换配置顺序。工作负载包含 embedding forward、两层 BF16 dense、dense 反向及参数更新、embedding 反向。

## 固定 GPU 直读 backing，改变写回和调度

按需组只调用生产 forward，保留内部 placement 和 sequence 快速路径。显式组独立 metadata、value 和 forward 流，forward 消费时等待。深度 1 提交本批后立即进入 forward；深度 5 开始先提交 P1…P5，然后每完成一次 B 的提交补一个 prefetch。GPU 直写通过 exchange 写 mapped backing；8 MiB D2H 组通过后台线程把 embedding、m、v 一起写回。另在按需组测相同 D2H 分块、关闭后台线程。

| backing 页 | 调度 | GPU 直写 ms/批 | 后台分块 ms/批 | 写回耗时变化 | 相同调度，分块同步写回 ms/批 |
|---|---|---:|---:|---:|---:|
| 4 KiB | forward 内按需加载 | 12.443 | 11.648 | -6.4% | 13.696 |
| 4 KiB | 显式，深度 1 | 10.605 | 8.366 | -21.1% | — |
| 4 KiB | 显式，滚动深度 5 | 9.561 | 8.465 | -11.5% | — |
| 请求 2 MiB THP | forward 内按需加载 | 12.437 | 11.738 | -5.6% | 14.122 |
| 请求 2 MiB THP | 显式，深度 1 | 9.505 | 8.885 | -6.5% | — |
| 请求 2 MiB THP | 显式，滚动深度 5 | 9.497 | 8.838 | -6.9% | — |

4 KiB、深度 1、GPU 直写的四次 500 批分别为 13.712、9.548、9.588、9.572 ms/批。表中保留首轮。

![实际执行时间线，对比按需及滚动预取、两种写回](adam_prefetch_execution.png)

图中 CPU submit 是训练线程的提交区间，GPU 行是 kernel 实际执行区间，D2H 是 DMA 实际活动区间，CPU write scatter 是 CPU 写回函数的实际执行区间，CPU writer wait 是训练线程等待后台 future 的墙钟。P/F 标注为从 1 开始的批号。每个面板的零点是 F50 提交的第一个 GPU kernel 开始执行的时刻。

## 仓库原始 TestCaching，无外部 prefetch、无 dense

直接轮换调用 benchmark_train_eval，保留其每批 CUDA synchronize、预生成反向梯度和原始 CUDA event 指标。每组 4 × 100 批，train 为 embedding forward + backward 的事件时间。每轮结束清空 pending 后台写回。

| 页 | 写回 | forward ms | backward ms | train ms | train 各轮范围 ms |
|---|---|---:|---:|---:|---:|
| 4 KiB | auto | 8.370 | 0.990 | 9.360 | 9.346–9.399 |
| 4 KiB | chunk | 8.091 | 1.008 | 9.099 | 8.995–9.371 |
| 4 KiB | sync | 9.689 | 1.434 | 11.123 | 11.114–11.140 |
| 请求 2 MiB THP | auto | 8.415 | 0.992 | 9.407 | 9.382–9.440 |
| 请求 2 MiB THP | chunk | 8.586 | 1.008 | 9.593 | 9.487–9.874 |
| 请求 2 MiB THP | sync | 10.130 | 1.114 | 11.244 | 11.222–11.270 |

### 固定为按需 forward，独立切换 dense 和逐批设备同步

THP 页策略，GPU 4，四轮各 200 批。这组均报告训练墙钟并排空后台写回。两种写回交替运行；无 dense 时直接向 embedding 传入预生成的梯度。

| Dense | 每批 cuda synchronize | GPU 直写 ms/批 | 后台分块 ms/批 | 耗时变化 |
|---|---|---:|---:|---:|
| 无 | 无 | 9.304 | 9.869 | +6.1% |
| 无 | 有 | 9.378 | 10.267 | +9.5% |
| 有 | 无 | 12.507 | 11.793 | -5.7% |
| 有 | 有 | 12.436 | 12.034 | -3.2% |

仓库原始无 dense 框架在本节点 4 KiB 页时，后台分块相对 GPU 直写约快 2.8%；THP 时约慢 2.0%。两种页策略下，同步分块都最慢。固定 THP 的交叉实验把 dense 和逐批同步独立切换，比较时请在同一行读取两种写回的差。


## 延迟隐藏的三种量法

独立的 100 批 profile 取第 11–90 批的均值。准备区间从该批 placement 开始的 CUDA event 到 metadata 和 value 均就绪。按需组取内部 _prefetch 的起止 event，包含该路径提前做的 sequence 工作。这个区间包含 value 流排队，尤其在 GPU 直写时可能跨越很多已发射但仍在执行的 batch；滚动深度约束的是尚未消费的 Python prefetch 状态个数。提前完成的部分是该区间中落在 forward 入口 event 前的时长。F 尚需等待取 max(ready − F入口, 0)，它也可能包含等待准备启动的时间；F→输出为同一计算流上的总耗时，包括主机发射引起的空档。实际跨批计算重叠取本批 exchange 与其他批 dense、dense 反向和 embedding 反向的 CUPTI GPU kernel 区间交集，区间先取并。

| 页 | 调度 | 写回 | 准备区间 ms | F 前已完成 ms | F 尚需等待 ms | F 到输出 ms | 到 F 已就绪 / 80 | exchange ms | 与其他批计算实叠 ms |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| 4 KiB | forward 内按需加载 | auto | 8.208 | 0.000 | 8.211 | 8.322 | 0 | 6.572 | 0.000 |
| 4 KiB | 显式，深度 1 | auto | 153.935 | 152.115 | 1.820 | 2.161 | 1 | 8.367 | 5.709 |
| 4 KiB | 显式，滚动深度 5 | auto | 148.963 | 147.634 | 1.329 | 1.740 | 23 | 8.481 | 5.905 |
| 4 KiB | forward 内按需加载 | chunk | 7.394 | 0.000 | 7.397 | 7.512 | 0 | 5.517 | 0.000 |
| 4 KiB | 显式，深度 1 | chunk | 13.096 | 10.757 | 2.340 | 2.724 | 0 | 5.948 | 2.712 |
| 4 KiB | 显式，滚动深度 5 | chunk | 13.084 | 13.084 | 0.000 | 0.673 | 80 | 6.080 | 3.301 |
| 4 KiB | forward 内按需加载 | sync | 10.133 | 0.000 | 10.136 | 10.451 | 0 | 5.525 | 0.000 |
| 请求 2 MiB THP | forward 内按需加载 | auto | 8.206 | 0.000 | 8.208 | 8.319 | 0 | 6.576 | 0.000 |
| 请求 2 MiB THP | 显式，深度 1 | auto | 152.036 | 150.364 | 1.672 | 2.012 | 0 | 8.354 | 5.831 |
| 请求 2 MiB THP | 显式，滚动深度 5 | auto | 153.125 | 151.614 | 1.512 | 1.885 | 20 | 8.498 | 5.906 |
| 请求 2 MiB THP | forward 内按需加载 | chunk | 7.473 | 0.000 | 7.476 | 7.591 | 0 | 5.696 | 0.000 |
| 请求 2 MiB THP | 显式，深度 1 | chunk | 14.369 | 10.033 | 4.336 | 4.697 | 0 | 5.827 | 1.118 |
| 请求 2 MiB THP | 显式，滚动深度 5 | chunk | 13.494 | 13.494 | 0.000 | 0.677 | 80 | 6.146 | 3.174 |
| 请求 2 MiB THP | forward 内按需加载 | sync | 10.602 | 0.000 | 10.605 | 10.910 | 0 | 5.706 | 0.000 |

![每一批的准备、forward 到达、dense 和反向](adam_prefetch_readiness.png)

图中三角是当前批 forward 到达主流，绿色竖线是该批数据就绪。图中只画批 50 至 53，统计表取中间 80 批。耗时为 elapsed，阶段之间的空白同样属于实际调度。

## Victim 写回本身隐藏在哪里

下表取第 11–90 批，D2H 只计 victim payload。各交集独立计算，同一纳秒可以同时处于 DMA、GPU exchange 和 CPU scatter，不能将各列相加。计算包含 dense、dense backward 和 embedding backward 的实际 GPU kernel；autograd 在自己的 CPU 线程上给训练 CUDA stream 发射的 kernel 也计入。

| 页 | 调度 | 写回 | D2H 活动 ms | 与本批 exchange 实叠 ms | 与训练计算实叠 ms | 与 CPU scatter 实叠 ms |
|---|---|---|---:|---:|---:|---:|
| 4 KiB | forward 内按需加载 | sync | 6.480 | 4.042 | 0.000 | 3.141 |
| 4 KiB | forward 内按需加载 | chunk | 6.540 | 3.999 | 2.291 | 3.178 |
| 4 KiB | 显式，深度 1 | chunk | 6.442 | 4.212 | 3.791 | 3.426 |
| 4 KiB | 显式，滚动深度 5 | chunk | 6.325 | 4.169 | 4.351 | 3.447 |
| 请求 2 MiB THP | forward 内按需加载 | sync | 6.882 | 4.068 | 0.000 | 2.051 |
| 请求 2 MiB THP | forward 内按需加载 | chunk | 7.322 | 4.036 | 3.010 | 1.980 |
| 请求 2 MiB THP | 显式，深度 1 | chunk | 7.235 | 3.926 | 3.432 | 2.179 |
| 请求 2 MiB THP | 显式，滚动深度 5 | chunk | 7.123 | 4.236 | 4.649 | 2.301 |

![同步写回、后台写回和滚动 prefetch 下的 victim D2H、CPU scatter 及 GPU 计算](adam_victim_writeback_overlap.png)

## 固定后台 victim 分块写回，调整 CPU 读 backing 的 H2D 块

此组在同节点另一 NUMA socket / GPU 单独配对。读路径固定 28 个本地物理核、无地址排序、单次 GPU scatter。48 MiB 等块、16 MiB 等块、8/16/32/48 MiB 渐增三组都逐块发起 CPU callback 和 H2D，每块向下取整到整行，达到 48 MiB 后保持此大小。对照列为同轮 GPU 直读。

| 页 | 读策略 | 四轮 500 批均值 ms | 各轮范围 ms | 首次 H2D 等待 ms | 块间空档 ms | H2D 活动 ms | 首块 CPU 开始至 scatter 结束 ms | H2D 次数/批 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 4 KiB | GPU 直读 | 8.496 | 8.483–8.511 | — | — | — | — | — |
| 4 KiB | 48 MiB | 8.612 | 8.549–8.735 | 0.765 | 0.024 | 5.935 | 7.204 | 5.000 |
| 4 KiB | 16 MiB | 8.610 | 8.502–8.723 | 0.274 | 0.084 | 6.112 | 6.940 | 15.000 |
| 4 KiB | 8 → 16 → 32 → 48 MiB | 8.635 | 8.559–8.720 | 0.167 | 0.306 | 6.098 | 7.028 | 7.000 |
| 请求 2 MiB THP | GPU 直读 | 8.738 | 8.731–8.750 | — | — | — | — | — |
| 请求 2 MiB THP | 48 MiB | 8.987 | 8.723–9.761 | 0.743 | 0.039 | 6.031 | 7.158 | 5.000 |
| 请求 2 MiB THP | 16 MiB | 9.289 | 9.080–9.458 | 0.243 | 0.085 | 6.308 | 6.975 | 15.000 |
| 请求 2 MiB THP | 8 → 16 → 32 → 48 MiB | 9.268 | 8.783–9.722 | 0.149 | 0.345 | 6.173 | 7.008 | 7.000 |

![CPU 收集、H2D、scatter 及并发 victim 写回](adam_prefetch_h2d_chunks.png)

## 校验与复现

每个组合单独运行 100 批校验。逐位比对采样的 forward 输出和 cache，及每批采样 victim 写回的完整 Adam 行。滚动深度 5 额外检查相邻批共享 key 的更新可见；CPU 收集路径对照直接从 backing 读取的整行。计时和 Nsight 采样分别运行。THP 是对 Linux 的页策略请求。

脚本与本地原始结果位于 experiments/adam_demand，out 中包含 SQLite、各轮 JSON、日志、Nsight Systems 报告。调度对照使用 GPU 4，分块对照使用 GPU 0。只在同一 GPU、同一页的配对数据内作因果比较。
