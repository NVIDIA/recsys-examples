# DynamicEmb 训练路径代码审查

2026-12-18 · `refactor-training-path` · HEAD `66ef60e4`

比较基线为本地 `origin/main`（`b0345f96`）与 HEAD 的共同祖先 `bb2569c9`，分支侧共 52 个提交。另看了当前工作区的 host read、refill stream 与相关测试。下文行号取自本次工作区，路径相对于 `corelib/dynamicemb/`。未改实现。

**2026-12-21 复核**。以下四项仍能在当前代码或测试入口中定位，均已纳入[七阶段计划](table_execution_design.md#rollout)，尚待实现和验证。先补标准回归入口，再处理输出所有权、失败状态和排空。新增问题见[当前评审结论](table_execution_design.md#review-status)。性能结论限于已有实验对应的配置。

## 合入前优先处理

### P1 · 阶段 2 · 同一批有两个输出目标时，分层分发可能读到未写入的数据

- `dynamicemb/batched_dynamicemb_tables.py:1465–1494` 允许显式传入 `sequence_output`，没有排除已安装 `output_alloc` 的情况。自动预取在 1370–1375 行有此保护。
- `dynamicemb/batched_dynamicemb_function.py:1628–1659` 先调用分配器，随后在 direct 且 dtype 匹配时改用 `sequence_output`，丢弃分配器提供的目标和行映射。1671–1672、1724–1732 行的 backward 也失去了该映射。
- `dynamicemb/shard/hier_output_dist.py:854–862,892–909` 中，分配器会推进 `_rows_taken`，最终输出直接读取共享窗口。若两个入口同时生效，窗口对应的切片没有被写入。常规分层调用没有主动传入第二个缓冲区，风险限于组合使用。
- **当前设计** 保留两个入口，显式 prefetch 入队前拒绝冲突。forward 统一决定输出目标和行映射，分层分配器只在窗口可用时调用一次。
- **验证** 用非恒等行映射和预填 NaN 的共享窗口，检查输出、梯度和分配器游标。若选择拒绝，断言队列、pin 和游标均未变化。

### P1 · 阶段 3、4 · placement 失败后实例仍能继续读写

- `dynamicemb/lookup/inclusive_placement.py:85–93,125–151,191–195,252–265` 先更新 backing 索引，再放置 cache 和搬运值。cache 拒绝只回滚 cache 预留，见 `src/table_operation/inclusive_placement.cu:922–955`。
- 现有 `test/unit_tests/test_cache_refused_insert.py:257–312` 明确检查了异常后新 key 仍在 backing 索引中，且物理行原先存放 victim 的值。注入写入失败时 pin 也仍然存在。该测试在异常处结束。
- 如果上层捕获异常后减小 batch 重试，或异常处理阶段调用 dump，可能把旧值当作新 key 的值读出或保存。当前报错文字要求停止训练，但实例没有强制这一约束。
- **建议** 在已开始修改表且无法回滚的异常上标记实例失效，后续 prefetch、forward、flush、dump 明确拒绝并保留首个错误。覆盖异步写回错误。无需为正常批次增加全表快照。
- **验证** 在现有两种故障注入后分别尝试重试、eval 和 dump，确认不会读出半完成的数据。另测参数校验失败后实例仍可用。

### P2 · 阶段 2 · 提供的序列缓冲区可能被静默忽略，同时增加显存峰值

- `dynamicemb/batched_dynamicemb_tables.py:1475–1494` 承诺 forward 填充缓冲区，只校验设备、形状和步长。`dynamicemb/batched_dynamicemb_function.py:1548–1556,1633–1667` 只在 direct 且 dtype 相同时使用它。只要一条 key 被拒绝准入，整批就改走普通 gather。表与输出精度不同、没有 slot counter 或传入缓冲区 dtype 不匹配时也会绕过它。
- 这个问题也影响未显式传参的普通训练。会在 1368–1388 行提前申请整批输出，但两条预填路径都要求 `admitter is None`（`lookup/inclusive_cache_path.py:541–545`、`lookup/inclusive_placement.py:160–164`）。一旦有拒绝，旧输出仍由 prefetch state 持有，forward 又申请同形状输出。1,048,576 个 FP32 D128 位置会额外占用 **512 MiB**，未含 unique 临时张量。
- **建议** 把“最终写到哪里”和“哪些行能提前填”拆开。所有支持的 gather 复用同一目标，对不支持的 dtype、stride、pooling 等组合提前报错。内部提前分配只在能预填时进行。普通 gather 对带行间距的输出需单独验证，不能直接假设它支持任意 stride。
- **验证** 对全命中、部分拒绝、全拒绝、精度转换和错误 dtype 分别检查输出地址、哨兵内容和结果。比较 `max_memory_allocated`，避免只看平均延迟。

### P2 · 阶段 1 · 标准回归脚本遗漏三份关键测试

`test/unit_test.sh:2–44` 已加入 sorted lookup 和 ranked victims，但它和 `test/unit_tests/table_operation/test_table_operation.sh` 的显式列表没有覆盖以下文件。

| 文件（相对 `test/unit_tests/`） | 关键覆盖 |
|---|---|
| `test_storage_eviction_under_cache.py` | 同批换行、Adam 状态、缓存回填、load 后 reset、flush 和更新排序 |
| `table_operation/test_inclusive_placement.py` | 满桶、回收槽、计数与拒绝、victim 保留 |
| `table_operation/test_storage_lookup_groups.py` | 负载阈值、碰撞、探测边界、并发更新 |

建议第一份加入 fwd_bwd，后两份加入 table operation 脚本。用标准入口日志确认这三份文件各执行一次。单独运行 pytest 成功不能证明标准入口会覆盖它们。

## 接口和设计

1. **reset 的前置条件已纳入阶段 5。** `batched_dynamicemb_tables.py:1179–1191` 先 flush 再重置无外部层的 inclusive cache。保留这次 flush 有必要，因为 cache 可能持有唯一有效的值。但 gate 只排序已提交的操作，`scored_hashtable.py:1911–1932` 清零 pin 时旧批次仍可能持有槽号。[当前维护约定](table_execution_design.md#maintenance)要求有 cache 时先排空，检查队列和主机侧未完成批次，再等待已提交的工作。覆盖 prefetch 后 reset、forward 后 backward 前 reset。上层 `batched_dynamicemb_compute_kernel.py:413,549` 的 `purge()` 也要测量排空和全量写回成本。
2. **分离查表契约和实现选择。** `types.py:396–416` 为 Cache.lookup 增加 `pin`、`exclusive_unique`。旧调用方可以省略它们，旧实现收到新关键字可能抛 TypeError。pin 是调用者必须释放的资源，排他更新是内部优化条件。建议为训练提供明确的带 pin 操作，排他更新由持有 gate 的内部路径选择。若 Cache 只支持内建实现，明确记录这一边界即可。
3. **统一策略选择位置。** `lookup/inclusive_cache_path.py:116–246` 和 `lookup/inclusive_placement.py:44–119` 分别识别具体 admitter、私有 counter 和环境变量，`state/mixed_dim_buffers.py:147–205,291–341` 又在构造时读取另一组开关。建议构造时解析固定选项，每批只传动态条件，如读取行数、队列深度、捕获状态。让策略返回选择及回退原因，保留现有环境变量作为兼容入口。对未知值统一校验。
4. **缩短跨模块调用链。** `batched_dynamicemb_function.py` 延迟导入 inclusive 路径，后者反向导入 `SequencePrefetch` 和初始化函数，placement 又反向取 `_table_layout`。建议把共享输入、布局和初始化助手下沉到 lookup 的公共模块。在 Python 边界用具名结果封装 `cache_place_and_prepare_rows` 的嵌套元组，保留原生批量调用，避免增加逐行 Python 操作。将等待就绪与 `record_stream` 的分配器生命周期职责区分清楚。

## 性能判断

以下为工作区 [backing 读路径实验](backing_read_dispatch.md) 的正式实现配对数据。H100、10 张 FP32 D128 表、4 KiB 页、固定后台 victim 写回，包含 dense 训练和末尾排空。每行比较同一调度下的两种读法。没有重跑 benchmark。

| 场景 | GPU 直读 ms/批 | CPU 分块读 ms/批 | CPU 耗时变化 |
|---|---:|---:|---:|
| SGD 按需 | 7.394 | 7.725 | +4.5% |
| SGD 深度 5，独立回填流 | 5.540 | 4.994 | −9.9% |
| Adam 按需 | 11.663 | 13.319 | +14.2% |
| Adam 深度 5，独立回填流 | 8.681 | 9.741 | +12.2% |

**保留窄范围 auto。** 这些数字支持在该 SGD 深预取场景下选 CPU。它们不能代表整个分支相对 main 的收益。独立回填流和后台写回默认均关闭。无准入器时还需显式选择 reserve 才走此 placement。读与写要分别评估，见 [Adam 写回对照](adam_prefetch_writeback.md)。

- **工作区 · 多卡 CPU 争用待测。** `dynamicemb/state/host_read.py:23–44` 总取 affinity 与 GPU 本地核交集中的最后 28 个物理核。同 NUMA 域内共享 affinity 的多个 rank 会选到相同的核。建议比较单卡和 8 卡、共享和分割 affinity，记录每 rank 选核、吞吐、p95 和 CPU 利用率。当前没有多卡回退实测。
- **工作区 · 分块没有限制 GPU 暂存峰值。** `src/state/host_read.cpp:140–143,188–196` 扩容会等待上一轮完成，按 32,768 行向上取整并保留整批 GPU stage。以 1,048,576 条有效 FP32 D128 读取为例，stage 512 MiB，设备地址 16 MiB，另有 32 MiB pinned 数据和 8 MiB pinned 地址。建议测突发大批后的常驻开销，再决定是否需要预算上限或回退。
- **已提交 · 小批和高命中场景待测。** `scored_hashtable.py:1138–1186` 采样负载，`inclusive_placement.cu:1207–1209` 回读计数，`key_value_table.py:1979–1982` 在保留淘汰键或有外部层且存在 victim 时还要读回命中数。建议比较基线、分支默认和显式 reserve 的小批全命中、增长与稳定淘汰场景，分开记录 CPU 等待和端到端耗时。不能仅凭同步点数量判断回退。

## 工作区完整性与验证范围

- 当前 `src/module_bind.cu:30,50` 已引用新绑定，`src/state/host_writeback.cpp:12` 已包含新头文件。配套的 `dynamicemb/state/host_read.py`、`src/state/host_read.cpp`、`host_read.h`、`host_read_kernels.cu`、`host_row_copy.h` 在本次检查时仍未跟踪。只带 tracked diff 会缺文件。交付前应从干净副本构建并导入扩展。
- 已检查分支及工作区差异，32 个变更或新增 Python 文件通过 AST 解析。提取当前 forward 的输出选择分支，用模拟分配器验证 direct、非 direct、dtype 不匹配和目标冲突四种控制流。没有执行 CUDA kernel、分布式测试或新性能实验。
- 当前环境未找到可用的 Cursor CLI 或审查集成。这份记录来自独立代码审查。所有修复及新增测试均为建议。
