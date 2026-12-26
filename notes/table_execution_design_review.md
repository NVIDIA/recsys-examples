# TableExecution 第一轮评审跟踪

2026-12-21 · `refactor-training-path` · `66ef60e4` 加本地独立回填流和 CPU 读取修改

**第一轮的主要设计问题已写入草案，代码仍待实现和验证。** 当前仍需决定的事项集中在[设计文档第 8 节](table_execution_design.md#review-status)，复现过程见[第二轮评审](table_execution_design_review_v2.md)。本页保留第一轮问题的依据和回归要求，阶段编号与[七阶段实施计划](table_execution_design.md#rollout)一致。

## 已纳入设计的意见

| 主题 | 当前草案的处理 | 实现时如何验收 |
|---|---|---|
| 无 pin 的在途批次 | [第 4.1–4.3 节](table_execution_design.md#drain)明确一个训练提交方，维护与训练串行发起。主机计数覆盖入队、出队和最后一次写回提交。no-grad 在最后一次读取和必要的 unpin 提交后结束 | 阶段 3–5。在 host-only 上执行 F1 → load/replay → B1。维护在改表前拒绝，B1 后重试成功。另测队列未消费、丢弃图和跨流释放 |
| 同一 ctx 多次 backward | [第 4.3.1 节](table_execution_design.md#backward)采用表层一次更新、分层通信可重复反向。撤回首轮“再次取得 pin 后继续更新”的建议 | 阶段 2。拆分[原分层用例](../corelib/dynamicemb/test/unit_tests/test_hier_dist.py#L1917)，逐次检查通信梯度。表层第二次进入在裁剪和更新前拒绝，核实主表与 overflow 计数、步数、Adam 状态。阶段 3、4 再核对批次计数与 drain |
| 失败实例与最后一个 writer | [第 4.3 节](table_execution_design.md#L188)明确保存首错、阻止旧队列和旧 ctx 继续写表。实例和模型都提供 drain | 阶段 3、4。在[放置失败](../corelib/dynamicemb/test/unit_tests/test_cache_refused_insert.py#L257)和[异步写回失败](../corelib/dynamicemb/test/unit_tests/test_mixed_dim_buffers.py#L574)后检查重试、eval、旧 backward、flush、dump 和显式收尾。正常全命中批次无需等待 writer |
| 输出归属和重复分配 | [第 5 节](table_execution_design.md#L289)规定显式 `sequence_output` 与 `output_alloc` 互斥。forward 统一决定目标与行映射，内部仅在能预填时提前分配 | 阶段 2。入队前拒绝冲突，队列和分配器游标不变。验证非恒等行映射、部分拒绝、精度转换、输出地址和显存峰值 |
| 普通跨流 ready 和更新顺序 | [第 3 节](table_execution_design.md#L114)和[调度表](table_execution_design.md#L298)明确普通 placement 复用本次退出事件。无事件 guard 和跨训练流的 B1 → F2 由上层交接，覆盖按需预取的第一次读 | 阶段 3。延迟 P1 时 F1 等 P1，延迟 P2 时 F1 不等 P2。共享 key 分别测按需和显式 F2 |
| 快路径选择 | [接口草案](table_execution_design.md#L348)改为显式传递独占访问和有序回填能力，未知 guard 保守回退 | 阶段 1、3。对照迁移前后的 reserve、refill 和无锁路径选择，避免包装 gate 后静默退化 |
| 快照、维护与 erase | [第 4.4 节](table_execution_design.md#maintenance)覆盖 dump、export、load 的 admission counter 和 replay 全过程。排空时在锁外等所有 erase handle。单独 flush 只汇合已提交工作 | 阶段 5。多 rank 冲突时一致退出，不消费 retained 列表。将[多表指标用例](../corelib/dynamicemb/test/test_batched_dynamic_embedding_tables_v2.py#L3785)的只读步骤改用 no-grad，另测在途 reset 被拒绝 |
| HBM-direct 跨代释放 | [第 4.5 节](table_execution_design.md#growth)和[释放接口](table_execution_design.md#L343)要求在同一次 map 保护内重查 slot 并提交 unpin，避免反向拿锁 | 阶段 6。no-grad 和正常 backward 各跨一次 rehash，核实新表引用计数、物理行和另一批的 pin |
| 测试与性能基线 | [第 6 节](table_execution_design.md#rollout)列出三份遗漏测试、未跟踪的 host read 源码、同卡配对和内存峰值 | 阶段 1、7。标准入口日志确认三份测试各运行一次，保留实际选路记录。另测小批全命中与部分拒绝 |

## 仍需区分的情况

- **同一 ctx 与不同 ctx**。第一轮用模拟计数器观察到同一 ctx 重复释放时 pin 从 1 降到 0 再到 −1。新草案通过拒绝第二次表层 backward 处理。两个不同 ctx 的[整行写回冲突](table_execution_design_review_v2.md#generic)仍需另定规则。
- **已修改表与已接管批次**。首错策略已覆盖修改后的失败。若批次已出队或 backward 已置位，即使尚未写表，也可能无法重试。见[接管后的异常](table_execution_design_review_v2.md#batch-failure)。
- **表级维护与上层文件操作**。表级检查已写入草案，仍须在 [HSTU 保存入口](table_execution_design_review_v2.md#checkpoint)保证旧目录安全。

[分支代码审查](refactor_training_path_review.md)保留源码位置、性能数据与独立事项，包括公开 Cache 接口兼容性、多卡 CPU affinity 和 GPU 暂存容量。第一轮仅做静态核对和 Python 控制流模拟，未运行真实 autograd、GPU 或多 rank 实验。
