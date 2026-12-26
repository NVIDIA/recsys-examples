# TableExecution 第二轮设计评审

2026-12-21 · `refactor-training-path` · `66ef60e4` 加当前工作区。见[设计稿中的当前评审结论](table_execution_design.md#review-status)、[第一轮跟踪](table_execution_design_review.md)和[分支代码审查](refactor_training_path_review.md)。

**建议接受分层排空方案，先补清三个正确性边界。** 可以先做阶段 1 的基线和阶段 2 的独立修复。阶段 3 前定下 generic 连续 forward 和异常退出的行为，阶段 5 前把检查延伸到 HSTU 文件操作与训练结束。以下是待决定事项的依据与验收建议。

<a id="generic"></a>

## P1 · 两个不同的 ctx 仍会互相覆盖更新

[第 114、200、205 行](table_execution_design.md#L200) 允许 F1 → F2 → B1 → B2，并将单次更新限制用于所有后端。每个 ctx 只进入一次 backward 能防止重复释放，却不能保证不同 ctx 的两次更新都生效。

在 host-only 上，[find](../corelib/dynamicemb/dynamicemb/key_value_table.py#L563) 为每次 forward [分配独立副本](../corelib/dynamicemb/dynamicemb/state/mixed_dim_buffers.py#L409)，含 embedding 和优化器状态。[generic backward](../corelib/dynamicemb/dynamicemb/batched_dynamicemb_function.py#L1764) 先在这份副本上计算，再[按 key 查当前行并整行覆盖](../corelib/dynamicemb/dynamicemb/batched_dynamicemb_function.py#L1499)。只给写回加锁或等到 drain 都无法恢复丢掉的更新。这个风险在当前实现里已经存在。

用同一已存在的 key，初值 10，SGD 学习率 1，固定两批梯度分别为 1、2。提取源码中的 `_generic_forward_path`、`backward` 和 `write_back_generic`，用内存中的单行存储和标量 SGD 模拟底层算子，结果如下。

| 顺序 | 最终值 | 两次更新都生效时 |
|---|---:|---:|
| F1 → B1 → F2 → B2 | 7 | 7 |
| F1 → F2 → B1 → B2 | 8 | 7 |
| F1 → F2 → B2 → B1 | 9 | 7 |

**建议** 在支持矩阵中区分原地更新与整行快照写回。若首版保留 generic 当前算法，限制每个此类实例同时只有一个待更新的 grad forward。在第二次 forward 出队或按需 placement 前拒绝，保留显式预取队列，仍允许 P2 提前提交。此限制也会影响不同 key 的并行调用，需明确兼容性代价。若要保留多 forward，需在受保护的更新区间针对最新行和优化器状态计算，并定义 key 被擦除后重新插入的语义。避免给 cache 和 HBM-direct 热路径新增全表等待。

**验收** 用同 key 和不同 key，覆盖两种 backward 顺序与合并 loss。检查 SGD 最终值、Adam 的 m/v、步数和 drain。若选择拒绝，验证 B1 后重试 F2 消费的是原来的 P2。

<a id="checkpoint"></a>

## P1 · checkpoint 的检查必须早于上层删除文件

[第 177、250、365 行](table_execution_design.md#L250) 要求冲突时无部分写入，示例依赖维护入口内部检查。实际 [HSTU save_ckpts](../examples/hstu/training/trainer/training.py#L106) 在 rank 0 先删除同名目录、重建目录，再进入 barrier。[checkpoint.save](../examples/commons/checkpoint/checkpoint.py#L65) 还要创建子目录才会调用 DynamicEmbDump。即使每一步都已消费，最后一个 writer 也可能在此时报错。仅在 DynamicEmbDump 内检查会丢掉已有快照。模拟这两层函数并在 DynamicEmbDump 注入失败，确认了上述调用顺序。

**建议** 由最外层保存入口暂停提交。所有 rank 先执行本地模型预检和收尾，捕获本地异常，在 checkpoint 参与组统一判断成功后才允许任何目录变动。内部 dump 复用本次排空结果。模型级一致决策和[表分片组的 barrier](../corelib/dynamicemb/dynamicemb/batched_dynamicemb_tables.py#L1847) 要分开，尤其是不同节点表数不同的 TWRW。无本地目标表的 rank 仍参加外层决策。若还要保证写文件途中失败时旧快照可用，可写到新目录，所有分片和 dense 文件成功后再发布。

**验收** 在目标目录预置有效快照，分别让非零 rank 有未消费批次或最后一个 writer 失败。所有 rank 都应返回失败，旧文件内容不变且可加载。再测 checkpoint 与 eval 同步到期，只保存一次。当前[保存判断](../examples/hstu/training/trainer/training.py#L185) 位于 progress 之前，分段后应移到唯一的边界处理处。

<a id="batch-failure"></a>

## P1 · 批次出队后失败可能永远无法排空

[第 184–188、212–221 行](table_execution_design.md#L184) 定义正常结束、可重试错误和修改后的首错，但还需覆盖已失去推进机会的批次。两个具体窗口如下。

- [forward 先出队](../corelib/dynamicemb/dynamicemb/batched_dynamicemb_tables.py#L1389)，随后 [output_alloc 或 gather](../corelib/dynamicemb/dynamicemb/batched_dynamicemb_function.py#L1628) 抛错。调用者没有拿到能执行 backward 的输出，队列也已失去原批次。
- 草案先置 `backward_started=True`，随后 [contiguous、裁剪或归约](../corelib/dynamicemb/dynamicemb/batched_dynamicemb_function.py#L1702) 可能在 optimizer.step 前抛错。此时没有更新，但第二次进入已经被拒绝。

**建议** 明确可重试的分界点。接管前校验失败时保持队列和计数不变。接管后若无法完整还原批次、pin 和分配器游标，首版直接保存首错并转入失败收尾，即使 optimizer 尚未写表。失败状态下优先报告首错，不能由“仍缺 backward”覆盖。对已经成功完成的 ctx 再次调用 backward，继续按草案单独拒绝，健康实例不受影响。

**验收** 对分配器、gather、梯度归约分别注入异常，检查 drain 可结束并报告原始异常，后续训练和导出不会读取半完成状态。模型包含多个实例时，仍应收尾其他实例已提交的后台工作。

## P2 · 阶段 5 的上层调用与阶段 7 的性能验收

| 位置 | 需要补充的约定 |
|---|---|
| [训练终点](table_execution_design.md#L163) | 把训练终点列为分段边界是合理的。若该步不保存也不导出，仍需显式执行一次模型 drain 并协调各 rank 的结果。[Ranking](../examples/hstu/training/pretrain_gr_ranking.py#L207) 和 [Retrieval](../examples/hstu/training/pretrain_gr_retrieval.py#L170) 目前只调用[分层通信 quiesce](../corelib/dynamicemb/dynamicemb/shard/hier_output_dist.py#L1005)。它没有读取 [writer Future](../corelib/dynamicemb/dynamicemb/state/mixed_dim_buffers.py#L214) 的异常。测试关闭定期保存、最后一批写回失败，验证训练报告失败且各 rank 一致清理。 |
| [恢复后的下一批](table_execution_design.md#L377) | 区分同一进程分段继续训练和新进程加载。当前 [checkpoint](../examples/commons/checkpoint/checkpoint.py#L78) 只显式保存模型和优化器，[训练循环](../examples/hstu/training/trainer/training.py#L167) 重新创建输入迭代器并从 0 计步。若承诺精确续训，需定义 completed_steps、数据顺序与游标、随机状态及适用的 admission counter 如何保存恢复。若本次仅保证表快照一致，验收可用固定的第 N+1 批比较恢复结果，将自动恢复数据位置单列。 |
| [性能对照](table_execution_design.md#L380) | 增加短段、单批尾段、checkpoint 与 eval 相邻的对照。拆分 pipeline 重新填充、表 drain 与文件 I/O 耗时，并报告相同总步数的墙钟。普通训练另保留小批全命中与部分拒绝用例，避免平均吞吐掩盖开销。 |

**验证范围** 静态核对设计、源码和现有测试，运行上述两项隔离 Python 模拟。文件操作均由内存模拟，没有删除或创建 checkpoint。未执行真实 autograd、CUDA、多 rank 测试或性能实验。
