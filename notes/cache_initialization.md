# Cache 新行原地初始化的性能对照与移除原因

2026-12-26 · EOS H100 80 GB · 对照版本 `ed84b82e` · [当前预取流程](inclusive_prefetch_implementation_plan.md)

**本地 inclusive 路径统一先生成 padded 行，再写入 cache。** 原地初始化减少了 kernel 数量，也降低了 Adam 增长期的临时显存峰值，但 SGD 增长期在两组配置中都慢约 5%。Adam 在 INDIRECT + THP、每批替换 1% 输入时，两次独立测试分别慢 8.30% 和 7.59%。稳态重放没有新行，两个实现都跳过初始化。

## 实现与保留的依赖

这里的 fresh 指 cache 未命中、需要为新准入的 key 创建值的行。已有 backing 值的行由 exchange 回填。cache 命中且重新准入的 key 继续使用 cache 中的最新值。

- [保留的实现](../corelib/dynamicemb/dynamicemb/lookup/inclusive_cache_path.py)由 compact 输出目标槽、key 和表 ID。`create_initialized_rows` 生成包含 embedding 和优化器状态的临时行，`store_from_padded` 将它们写到目标槽。没有 fresh 行时跳过这两步。
- 旧实验仅支持 FP32、内置 NORMAL 和 SGD 或 Adam。compact 输出唯一输入中的位置。一个 CUDA kernel 间接取得表 ID 和目标槽，直接写入 embedding，并在 Adam 下清零两组状态。移除了该 kernel、绑定、`DYNAMICEMB_INPLACE_FRESH` 和专用的 `exchange → init → gather` PDL 链。旧的 `DYNAMICEMB_PDL_COMBINED_WAIT=chain` 不再选择专用调度。
- [调度器](../corelib/dynamicemb/dynamicemb/lookup/prefetch_executor.py)保留双流和可选的 exchange 与 gather 之间的 PDL。覆盖旧槽前先保存 victim 的值和优化器状态。辅助流可在 exchange 期间初始化新行。提前 gather 必须等新行写完，只收集命中和新初始化的行。依赖 backing 的行要等回填完成。显式 prefetch 不提前 gather。

## 每批 embedding 前后向耗时

箭头左侧为 padded，右侧为原地初始化。单位为 ms，括号内为原地相对 padded 的耗时变化，正值表示变慢。

| 寻址和页策略 | 优化器 | 增长期 | 稳态重放 | 每批 1% 新输入 |
|---|---|---|---|---|
| AUTO（SLOT），系统默认页 | SGD | 3.763 → 3.953（+5.04%） | 6.795 → 6.759（−0.53%） | 7.285 → 7.171（−1.57%） |
| AUTO（SLOT），系统默认页 | Adam | 5.469 → 5.373（−1.76%） | 13.165 → 13.149（−0.12%） | 14.424 → 14.362（−0.43%） |
| INDIRECT，请求 THP | SGD | 3.596 → 3.778（+5.06%） | 4.397 → 4.409（+0.26%） | 4.666 → 4.631（−0.75%） |
| INDIRECT，请求 THP | Adam | 5.042 → 5.113（+1.42%） | 10.170 → 10.140（−0.30%） | 9.910 → 10.732（+8.30%） |

在同一卡上重建 INDIRECT + THP 的 Adam 模型复测，1% 新输入为 9.890 → 10.640 ms。两次实验合计 8 对均变慢，每对增加 704–851 µs。两套配置的寻址、页策略和 GPU 同时变化，只能在每一行内比较两种初始化方式。

## Kernel 数量和临时显存

独立采集 Nsight Systems，按 NVTX 发射范围及 CUDA correlation ID 统计每批 kernel，包含 ATen、CUB 和 autograd 工作线程，排除 memcpy 和 memset。初始化时间是 `op:initialize_cache_rows` 内各 kernel 的 GPU 耗时之和，可能与其他工作重叠。增长期每批平均约 193,421 行需要初始化，1% 新输入阶段为 10,486 行。

| 配置 | 阶段 | 新行/批 | 初始化 kernel | inclusive kernel | 整步 kernel | 初始化 µs |
| --- | --- | --- | --- | --- | --- | --- |
| AUTO SGD | 增长 | 193421 | 3 → 1 | 25–45 → 23–43 | 41–61 → 39–59 | 351.2 → 611.3 |
| AUTO SGD | 稳态重放 | 0 | 0 → 0 | 38 → 38 | 54 → 54 | 0.0 → 0.0 |
| AUTO SGD | 1% 新输入 | 10486 | 3 → 1 | 43 → 41 | 59 → 57 | 250.1 → 135.6 |
| AUTO Adam | 增长 | 193421 | 5 → 1 | 27–47 → 23–43 | 43–63 → 39–59 | 786.3 → 598.6 |
| AUTO Adam | 稳态重放 | 0 | 0 → 0 | 38 → 38 | 54 → 54 | 0.0 → 0.0 |
| AUTO Adam | 1% 新输入 | 10486 | 5 → 1 | 45 → 41 | 61 → 57 | 137.0 → 40.6 |
| INDIRECT + THP SGD | 增长 | 193421 | 3 → 1 | 25–46 → 23–44 | 41–62 → 39–60 | 325.4 → 597.9 |
| INDIRECT + THP SGD | 稳态重放 | 0 | 0 → 0 | 39 → 39 | 55 → 55 | 0.0 → 0.0 |
| INDIRECT + THP SGD | 1% 新输入 | 10486 | 3 → 1 | 44 → 42 | 60 → 58 | 49.8 → 63.7 |
| INDIRECT + THP Adam | 增长 | 193421 | 5 → 1 | 27–48 → 23–44 | 43–64 → 39–60 | 844.9 → 687.8 |
| INDIRECT + THP Adam | 稳态重放 | 0 | 0 → 0 | 39 → 39 | 55 → 55 | 0.0 → 0.0 |
| INDIRECT + THP Adam | 1% 新输入 | 10486 | 5 → 1 | 46 → 42 | 62 → 58 | 253.8 → 40.1 |

SGD 的三个 kernel 分别生成行号、执行 NORMAL 初始化、写入 cache。Adam 还要按表读取维度并清零优化器状态。原地实现将这些工作合并为一个 kernel，仍需执行 compact。两个 NORMAL kernel 均为每个线程块 1,024 个线程，每线程寄存器从 43 增至 52。仅凭寄存器数无法确定瓶颈。

单独初始化 196,608 个随机且互异的目标槽，SGD 为 316 → 348 µs，Adam 为 577 → 378 µs。每组连续执行 40 次取 CUDA event 均值，再取 4 组的中位数。该测试不含 compact、exchange 和 gather。

增长期 PyTorch 张量显存相对阶段起点的峰值增量（含首批），SGD 为 815.5 → 815.5 MiB，Adam 为 1,204.5 → 815.5 MiB。**Adam 节省了 389 MiB**。此处排除了常驻模型、非 PyTorch 分配和主机内存。

## 为什么减少发射次数后仍会变慢

**SGD 增长初期，初始化推迟了 gather。** AUTO 的第 1–60 批中，初始化从 345 增至 670 µs。以 exchange 主 kernel 起点为基准，辅助流 gather 的平均启动时间从 +405 推到 +695 µs。gather 自身仍约 844 µs，两流都完成的时间推迟了 289 µs。同一区间的无插桩前后向从 2.859 增至 3.147 ms。此时尚无 victim，exchange 运行时间不能全部计作 PCIe 传输时间。

**Adam 有时会出现另一种时序，gather 提前而主流排序推迟。** 图中两次运行分别以生成地址排序键的首个 GPU kernel 为零点，只显示前 1 ms。

![AUTO Adam 每批 1% 新输入的第 11 批，辅助流提前 gather 时主流的排序和 exchange 延后](adam_init_exchange.svg)

padded 路径在 101 µs 启动 exchange 主 kernel，187 µs 启动 gather。原地路径在 57 µs 就启动 gather。CPU 已提交第一轮 CUB Onesweep，但它到 778 µs 才在 GPU 上启动，随后 exchange 主 kernel 在 836 µs 启动。

统计该阶段从地址准备开始到 exchange 主 kernel 启动超过 300 µs 的批次，AUTO 为 0 → 64 批，INDIRECT + THP 为 0 → 4 批，各 99 批。后者在 Nsight Systems 下整步只慢约 0.04 ms。采集会改变时序，这个案例说明了调度风险，仍无法解释无插桩测试中 7.59%–8.30% 的全部退化。

## 测试方法与后续重试

- 复用 `TestCaching` 的建表和幂律输入。10 张表，D128，FP32 NORMAL，未池化，无准入器。每批 1,048,570 个位置，平均 433,723 个唯一 key。cache 按 100 批去重占用量的 80% 配置。使用 forward 内联预取和默认双流，关闭 PDL。未测显式预取和 dense。
- 预热后仅切换 `buffers._inplace_fresh`。A 为 padded，B 为原地，按 ABBA BAAB 交替。每轮排空并清空两级索引，使用相同模型、输入和梯度，未回滚随机数状态和 Adam 步数。增长、重放、每 100 个位置替换 1 个新 key 各 100 批。CUDA event 计时，每批反向后同步。模型创建、清空及输入替换均不计时。
- 每阶段统一统计下标 1–99，每种实现 4 轮共 396 批，取算术平均。INDIRECT + THP 的 SGD 在 1% 新输入阶段有一批 291.737 ms 的首批长尾。计入所有首批会将该项改为 5.383 → 4.630 ms。Adam 独立复测也有 240.380 ms 的首批长尾，计入时该项为 10.466 → 10.641 ms。
- 再次尝试时，可从 `ed84b82e` 查阅 `initialize_normal_cache_rows_kernel` 和对应的随机数、混合维度、Adam 状态测试。先验证 victim 快照、状态清零、随机数推进和 gather 的读取顺序，再分别复测初始化、整步、临时显存和两流完成时间。若评估 PDL 或显式预取，需另做配对测试。

## 移除后的验证

EOS H100 重新编译训练扩展，13 组 pytest 共 933 项通过（含普通和确定性模式的重复覆盖）。确认旧 CUDA 绑定已移除，compact 返回新行的真实 cache 槽、key 和表 ID。用延迟写入测试覆盖 `host`、`event`、`before` 三种等待方式、空和非空 exchange、维度 7 和 128，检查 gather 对命中行、新行和待回填行的处理。另在 PDL 开关两种状态下验证 Adam 脏行快照。以上性能数字均来自删除前的配对实验。
