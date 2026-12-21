# GPU 直读 backing 与 CPU 分块回填的配对对照

同一独立回填流下，SGD 深度 5 选择 CPU 分块读，4 KiB 与 THP 的单步耗时分别下降 9.9% 和 6.2%。按需 SGD 以及两种调度下的 Adam 选择 GPU 直读。4 KiB 页的 Adam 深度 5 保持 GPU 直读，原 prefetch 流的 9.071 ms/批降到独立回填流的 8.681 ms/批。

EOS eos0034，H100 SXM 80 GB。SGD 使用 GPU 0，Adam 使用 GPU 4，每个优化器的两种读法在同一张卡、同一 NUMA 域和同一组输入上轮换。10 张 FP32 D128 表，cache footprint ratio 0.8，每批 1,048,570 个 sequence 位置。读写传完整的 embedding 和 optimizer state，SGD 每行 512 B，Adam 每行 1,536 B。victim 在所有组合中都通过后台线程、8 MiB 分块 D2H 写回。THP 指请求 2 MiB 透明大页，实际覆盖率由内核决定。

计时包含 embedding forward、两层 BF16 dense、dense 反向和参数更新、embedding 反向、队列填充以及末尾 GPU 与后台写回排空。每组预热后将相同的 100 批输入循环五次，计四轮 500 批训练墙钟均值。深度 5 先提交 P1…P5，每提交一批 backward，就补一批 prefetch。

## 正式实现

每行只切换 backing 读法，调度、页策略和 victim 写回保持相同。百分数是 CPU 相对 GPU 的单步耗时变化。

| 优化器 | 页策略 | 调用及调度 | GPU 直读 ms/批 | CPU 分块 ms/批 | 耗时变化 | 四轮中 CPU 更快 |
|---|---|---|---:|---:|---:|---:|
| SGD | 4 KiB | 按需 forward | 7.394 | 7.725 | +4.5% | 0/4 |
| SGD | 4 KiB | 深度 5，原 prefetch 流 | 5.869 | 5.572 | -5.1% | 4/4 |
| SGD | 4 KiB | 深度 5，独立回填流 | 5.540 | 4.994 | -9.9% | 4/4 |
| SGD | THP | 按需 forward | 7.528 | 7.859 | +4.4% | 0/4 |
| SGD | THP | 深度 5，原 prefetch 流 | 5.916 | 5.589 | -5.5% | 4/4 |
| SGD | THP | 深度 5，独立回填流 | 5.593 | 5.248 | -6.2% | 4/4 |
| Adam | 4 KiB | 按需 forward | 11.663 | 13.319 | +14.2% | 0/4 |
| Adam | 4 KiB | 深度 5，原 prefetch 流 | 9.071 | 9.581 | +5.6% | 0/4 |
| Adam | 4 KiB | 深度 5，独立回填流 | 8.681 | 9.741 | +12.2% | 0/4 |
| Adam | THP | 按需 forward | 11.808 | 13.496 | +14.3% | 0/4 |
| Adam | THP | 深度 5，原 prefetch 流 | 9.559 | 9.854 | +3.1% | 0/4 |
| Adam | THP | 深度 5，独立回填流 | 8.741 | 10.324 | +18.1% | 0/4 |

## 实验实现的配对对照

合入前使用实验读路径，CPU 读使用 28 个本地物理核，32,768 行一块、不排序、一次 scatter。GPU 直读使用现有 exchange。实验路径为整批准备 pinned 空间，正式路径复用两个 pinned 块。实验版 Adam 的 4 KiB 首轮与同节点编译短暂重叠，正式版四轮单独计时。版本间的差值没有做单因素归因。

| 优化器 | 页策略 | 按需 GPU | 按需 CPU | 深度 5 GPU | 深度 5 CPU |
|---|---|---:|---:|---:|---:|
| SGD | 4 KiB | 7.414 | 7.416 | 5.571 | 5.049 |
| SGD | THP | 7.469 | 7.582 | 5.595 | 5.225 |
| Adam | 4 KiB | 11.614 | 13.075 | 8.702 | 9.128 |
| Adam | THP | 11.912 | 12.999 | 8.808 | 8.862 |

## 自动选择与数据校验

在模型构造前设置 DYNAMICEMB_HOST_READ=auto、DYNAMICEMB_PREFETCH_REFILL_STREAM=1、DYNAMICEMB_BACKGROUND_WRITEBACK=1 和 DYNAMICEMB_HOST_WRITEBACK=1。通过正常的 model.prefetch / model(...) 调用，计时阶段使用仓库自身的调度、事件和读路径。下表为最终构建独立两轮 500 批均值，CPU 调用次数取独立 100 批校验。

| 优化器 | 页策略 | 调用 | 强制 GPU ms/批 | 强制 CPU ms/批 | auto ms/批 | auto 的 CPU 调用 |
|---|---|---|---:|---:|---:|---:|
| SGD | 4 KiB | 按需 | 7.382 | 7.757 | 7.390 | 0/100 |
| SGD | 4 KiB | 深度 5 | 5.547 | 5.002 | 5.003 | 96/100 |
| SGD | THP | 按需 | 7.558 | 7.938 | 7.562 | 0/100 |
| SGD | THP | 深度 5 | 5.595 | 5.306 | 5.297 | 96/100 |
| Adam | 4 KiB | 按需 | 11.688 | 13.489 | 11.706 | 0/100 |
| Adam | 4 KiB | 深度 5 | 8.716 | 9.843 | 8.725 | 0/100 |
| Adam | THP | 按需 | 11.802 | 13.543 | 11.811 | 0/100 |
| Adam | THP | 深度 5 | 8.779 | 10.445 | 8.788 | 0/100 |

正式路径与最终 auto 校验共逐位核对 780,197,537 次完整 backing 行搬运、785,088 次采样 victim 行写回，以及 7,252,952 个相邻批共享的 sequence 位置。另核对 forward 输出、采样共享 key 在前一批 backward 后的值及梯度有限性。计时轮关闭这些校验。

最终构建通过 216 个 GPU 单元及回归测试，涵盖固定和可扩容 HBM cache、负行跳过、最后一个不满的块、backing 扩容、混合 fresh/命中行、forward 与 flush 消费和跨流 erase 排序。

## 路径与复现

代码基于 66ef60e4。使用 DEMB_INCLUSIVE_LOOKUP_IMPL=reserve、DYNAMICEMB_STORAGE_LOOKUP_IMPL=shared32_skip_zero_unlocked、DYNAMICEMB_INPLACE_FRESH=1。比较读法时指定 DYNAMICEMB_HOST_READ=gpu 或 cpu，原调度关闭 DYNAMICEMB_PREFETCH_REFILL_STREAM。独立回填流依赖当前批 victim 快照，按批记录完成事件。forward 消费相应批时等待，flush 和 erase 等待已提交的读写。

CPU 路径先在 GPU 生成源、目标地址。CPU 无排序并行收集，循环复用两个 pinned 块，H2D 将每块拷到连续的 GPU 暂存，最后一个 kernel scatter 回 cache。GPU 暂存容纳本批全部有效行。扩容时刷新地址表，fresh 行由初始化路径单独处理。

本地复现实验在 experiments/backing_read，out 中保留逐轮 JSON、pytest 与构建日志。远端运行目录为 /lustre/fsw/coreai_devtech_all/jiashuy/backing-read-20261218c。
