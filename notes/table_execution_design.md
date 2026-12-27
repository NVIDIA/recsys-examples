# DynamicEmb 训练依赖与并行调度重构方案

**实现与评审记录 · 2026-12-27**。重构前性能基线为 `53bdb299`，含独立回填流和 CPU 读 backing。工作区用 `tables.exclusive_access()` 和 `DynamicEmbExclusiveAccess(model, pg=None)` 统一管理维护前的等待和作用域内的独占访问。原设计中的用例和伪代码保留作对照，实际实现差异及测试范围见[验证记录](table_execution_validation.md)。见[第二轮评审决策与验收](#review-status)和[已纳入设计的意见](table_execution_design_review.md)。

**上层 pipeline 负责跑完批次，DynamicEmb 负责确认批次已消费、等待表内异步工作完成并报告错误。** 每个 `BatchedDynamicEmbeddingTablesV2` 实例持有一个 [`TableRuntime`](../corelib/dynamicemb/dynamicemb/state/table_runtime.py)（原名 `TableExecution`），每批持有自己的 `PrefetchState.batch_ready`。正常训练中 forward 只等待自己消费的批次。保留当前 kernel 发射顺序，不在每步训练后排空。

## 评审决策

| 设计决策 | 建议 | 取舍 |
|---|---|---|
| 谁来排空 | 上层停止进新批，继续执行已接收批次。进入独占作用域时 检查尚未消费的批次，等待已提交的工作 | 尚缺 forward 或 backward 时立即报错，避免阻塞唯一能推进训练的线程 |
| 维护前是否统一排空 | reset、dump、export、incremental dump、load、replay 复用同一套排空检查。flush 保留独立语义 | HSTU 周期性 checkpoint 要先调整输入分段，才能启用严格检查 |
| 同一 forward 能否再次更新 | [表层只允许一次更新，分层通信可重复反向](#backward) | 现有端到端重复反向用例拆成通信复用和表层拒绝两项，随实现同步更新兼容性说明 |
| 调度放在哪里 | 将公共锁和事件移出 `async_erase.py`，由实例级调度器组合表访问、值更新和回填 | 每个入口都需要说明自己访问的资源，erase worker 只管理扫描 |
| 下一批何时可开始 | 连续使用同一回填流的 reserve 路径可以提前做下一批 metadata。每批单独发布 ready | 全命中批次也必须继承此前回填的依赖 |
| expand 在哪里等待 | 在实际改变 map 或映射前建立相应依赖。初版保留物理扩容时的设备同步 | 稳态无需为潜在扩容等待，真实扩容仍可能阻塞无关计算 |

建议先审阅[排空接口和调用时序](#drain)、[维护操作约定](#maintenance)与[实施和验收顺序](#rollout)。底层依赖见第 2、3 节，[扩容](#growth)和[组件边界](#components)单独说明。

## 1. 调度器需要区分的状态

| 问题 | 现有机制 | 能保证什么 |
|---|---|---|
| 哪个线程能改表或提交下一段 kernel | `FairLock` 和表访问区间 | 提交顺序、表对象和 generation 的一致性 |
| 是否还有批次需要上层推进 | `runtime.num_queued_batches` 和 `runtime.num_active_batches` | 覆盖从入队到最后一次读写提交的整个区间，包括没有 pin 的 generic 路径 |
| GPU 何时能读结果 | 同流顺序、CUDA event、算子内部 PDL | 已提交的 GPU 工作有序，跨流只等指定的完成点 |
| 一个 slot 还属于哪一批 | cache 或 storage 的 ref counter | 未释放的 slot 不能被淘汰。共享同一 slot 的批次仍要处理值更新的先后关系 |
| 地址和内容何时能再次使用 | 张量强引用、`record_stream`、后台写回 Future、VMM 所有者 | 分别负责对象存活、分配器复用、CPU scatter 完成、映射存活 |

下文用 P、X、F、D、B 分别表示 prefetch、exchange、embedding forward、dense 和 embedding backward，数字代表批次。假设 P1 把 key K 放在 cache 的 slot 7。P2 查到 K 可以立即增加引用计数。此时可能仍在回填 slot 7，之后 B1 还会更新它。F2 若要读到更新后的结果，既要等回填，也要遵守调用者指定的 B1 → F2 顺序。引用计数只保护 slot 归属。

## 2. 单批执行图

下图是 reserve 路径的逻辑依赖。分叉表示没有数据依赖，具体发射顺序还受流、CPU 和算子实现约束。

```mermaid
flowchart TD
  U["输入就绪 → unique、频率、table IDs、scores"] --> G["检查容量，必要时扩容"]
  M0["上一批表元数据完成"] --> G
  G --> S["storage lookup、score、admission、插入和淘汰"]
  S --> C["cache lookup、pin、插入和淘汰、准备行索引"]
  C --> V["保存 victim 的完整旧值"]
  C --> T["查 victim 在当前 storage 中的 write_rows"]
  C --> R["筛选需要从 backing 读的行"]
  V --> I["初始化 fresh slots"]
  V --> X["回填 cache"]
  R --> X
  Q["之前的 backing I/O 有序，地址有效"] --> X
  V --> W["victim 写回"]
  T --> W
  Q --> W
  S --> E["保留 storage 淘汰记录"]
  T --> E2["按需保留已离开 storage 的 cache victim"]
  C --> H["cache hit slots"]
  H --> F["forward 读取实际所需的值"]
  I --> F
  X --> F
  F --> D["dense → dense backward → embedding 梯度归约"]
  D --> B["优化器更新 → 释放 pin"]
  W --> Q2["下一次有冲突的 backing 访问或 remap"]
```

- **必须先保存 victim，再覆盖 slot。** cache 发布新 key 早于 value 就绪。victim 目标查询依赖本批 storage 更新及 cache 淘汰结果，逻辑上可与保存旧值并行。当前 `_exchange_with_storage` 先准备 write_rows，再提交整个 exchange。保持这项顺序作为第一次重构的基线。
- **fresh 与 backing 回填目标互斥。** reserve 路径中 fresh 在 cache 初始化，重新准入的 cache hit 继续持有原值。cache 淘汰或 flush 才需要向仍存在的 storage 行写回。storage key 的存在不能证明 backing 已有最新值。
- **按需 forward** 可以在 victim 快照后启动辅助流初始化和 hit/fresh gather，或在同流使用 PDL。同精度且全部准入的普通 sequence 可直写最终输出。pooling、类型转换和部分拒绝先按 unique 行收集，拒绝行在 fresh 初始化之后单独初始化。forward 只补回填行，再按需展开或池化。PDL 触发点只能提前启动独立部分，不能当成整个 exchange 完成。
- **显式 prefetch** 不提前读取 hit 到 sequence 或 unique 缓冲区。F 负责读取它们，允许早先批次的 backward 在此之前更新。拒绝准入的行由 F 发起初始化。对于本地 inclusive cache，F 在 fresh 所用的辅助流上提交这项工作，等待该流后再消费结果。这样 P2 的 fresh 与 F1 的拒绝行即使共用 cuRAND 状态，也按提交顺序取随机数。F1 无需等待 P2 的独立回填事件。输出 buffer 和行映射由一个调用方拥有。
- **辅助工作** 中，retained、metrics、占用率更新不产生 forward 所需的值，但后续元数据操作、pop 和 dump 要看到一致的结果。retained 本身可能触发主机读取计数。初版仍把它们计入本批元数据完成点。

### 目前会阻塞 CPU 的位置

| 位置 | 等待原因 | 调度约束 |
|---|---|---|
| `segmented_unique` | 将每表范围拷回 CPU 并同步当前流，决定有效长度 | 避免把上一批耗时的回填排在这次同步前 |
| `cache_place_and_prepare_rows` | `work_counts.cpu()` 决定输出长度和拒绝状态 | 它会等所在流此前的依赖，不能把全表读写等待放在入口 |
| `collect_table_sizes_for_state` 和扩容确认 | 估算要求确认时才读取容量信息，NO_EVICTION 还会读取已分配行数 | 修改区独立回填路径在 gate 内调用阻塞版本，flag 关闭时直接返回 |
| `_row_io_view`、`grow_to`、`flush_cache` | 等上一份后台 CPU 写回 Future | 初版保留 backing 粒度的等待。仅做 metadata 和 cache hit 时无需等待 |
| `HostRowReader.reserve`、VMM 扩容、部分 PDL 准备路径 | 等旧缓冲、旧映射或 fresh 初始化 | 跟踪每种等待的触发次数和耗时，区分扩容期与稳态 |

## 3. 跨批和跨 stream 的完成点

| 名称 | 含义 | 消费者 |
|---|---|---|
| `metadata_done` | 已完成 map、score、pin、victim 快照及目标解析等生产流工作。当前实现还包含初始化辅助流的汇合 | 同一回填流的下一次兼容 placement |
| `batch_ready` | 当前批依赖的 metadata、fresh 和所有必要的 cache 回填完成 | 对应批次的 forward、普通表访问 |
| `update_done` | 已提交的 optimizer 写 cache value 完成 | 需要读取更新结果的其他流、flush、旧路径 backfill |
| `backing_written` | 后台 D2H 与 CPU scatter 完成，或对应 GPU 写入已被正确排序 | 下一次 backing 的读写、导出、重新映射 |
| `pins_released` | 该批已发出并完成引用计数递减 | 淘汰选择、破坏性维护、需要搬移 slot 的操作 |

这些是语义边界。沿用同流 FIFO、已有 gate event、ref counter 和 Future。无需给每个名称每批分配一个 event。`TableAccessGate._last_access` 和该批 `PrefetchState.batch_ready` 在独立回填场景共用同一个 CUDA event，后台 CPU 写回有自己的 Future。

```mermaid
flowchart LR
  subgraph P["prefetch 流"]
    P1["P1 placement 和快照"] --> P2["P2 placement 和快照"] --> P3["P3 placement 和快照"]
  end
  subgraph R["回填流"]
    X1["X1"] --> A1["ready 1"] --> X2["X2"] --> A2["ready 2"]
  end
  subgraph F["训练流，按顺序消费"]
    F1["F1"] --> D1["D1 → D1 backward"] --> B1["B1 更新与 unpin"] --> F2["F2"]
  end
  P1 --> X1
  P2 --> X2
  A1 --> F1
  A2 --> F2
  P1 --> W1["后台 writer 1"]
  W1 -->|"触及 backing 前"| X2
```

**必须保留的跨批条件**

1. P2 的 metadata 可越过 X1，前提是它只用已经固定的索引和独立的 value 目标。R 严格按批排队。旧批的 cache slots 由 pin 保护。后续批可以重用 storage 的逻辑行号，对相同物理行进行读写仍要遵守 backing I/O 顺序。
2. P2 全 hit 或零 miss 也要继承此前回填的依赖。P1 新插入 K，P2 命中 K，即使 P2 自己没有搬运，F2 也不能提前读未填好的 slot。不同回填流、切换到普通路径、未知回调都走完整依赖。
3. F1 只等自己那一批的 ready。不能在 F1 到来时等待最新一次 P5 的 event。需要 B1 → F2 的训练由同一训练流保证顺序。跨训练流由上层在第一次读值前显式交接已提交的 update，按需 forward 要在进入内部 prefetch 前完成交接，覆盖提前 gather。原地更新路径允许先连续 forward 再 backward，不能要求 F2 等一个尚未提交的 B1。
4. 正常训练在 optimizer 完成后 unpin，no-grad 在最后一次读取后 unpin。空队列只代表预取状态已取走，autograd ctx 仍可能持有 pin。
5. GPU 直读、CPU gather、GPU 直写和 CPU scatter 是读、写两个维度。CUDA event 只能覆盖已在依赖链上的工作。后台线程可能尚未提交 D2H，必须保留 Future 的完成与异常语义。

## 4. 排空、维护与扩容

<a id="drain"></a>

### 4.1 排空训练流水线与独占访问

以同一实例上的一次维护为例。上层保留批次及训练循环的控制权。初版支持一个训练提交方与现有异步 erase、reader、writer 并行，调用方串行发起维护和训练。多条 CUDA stream 仍可并行。维护期间不要从另一个线程提交训练、推理或新的 erase。

| 接口 | 谁调用 | 成功时保证什么 |
|---|---|---|
| 上层的有限输入段，或可选的 `pipeline.drain()` | 训练循环 | 停止读取新输入，按原顺序跑完已经接收的批次，交付每一步的结果。上层处理 loss、指标、步数和 scheduler |
| `with tables.exclusive_access():` | 使用单个 DynamicEmb 模块的调用方 | 该实例无待消费批次、无待提交更新，先前提交的 GPU 工作与 CPU 后台任务已完成，异步错误已检查 |
| `with DynamicEmbExclusiveAccess(model, pg=None):` | 包含多个分片模块的模型 | 复用 dump 的模块发现逻辑，按实例去重并先检查本 rank 的全部模块，再收尾。默认只负责本 rank。显式传入 `pg` 时，组内所有 rank 共同确认成功，含无本地表的 rank |
| 已有 `tables.flush()` | 需要读取 backing 最新值的调用方 | 按现有缓存策略写回有效数据。允许存在后续待消费批次。进入独占作用域不写回所有驻留 cache 行，也不清空 cache |

`prefetch()` 每次提交一批，forward 按序消费。进入独占作用域只等待已提交的工作，不代跑 forward 或 backward，不清队列，不推进 score 或 optimizer step。下文的 drain 指进入作用域时的排空检查。退出作用域后上层可以继续提交。

单次 dump、load、reset、export、增量导出与回放自动进入作用域。需要先处理文件目录或组合操作时，调用方可以显式使用 `with`。同一模型和进程组的嵌套调用复用预检，空表 rank 同样参与外层投票。作用域内保持模型结构、调用线程与 CUDA stream 不变，允许 eval 读取，拒绝训练、prefetch 与新的异步 erase。退出时释放 gate，不承诺回滚已写文件或已修改的表。

```mermaid
sequenceDiagram
    participant T as 训练循环
    participant P as 上层 pipeline
    participant E as DynamicEmb
    participant W as GPU 和后台线程
    Note over T,W: 已提交 P1、P2、P3，已执行 F1、B1
    T->>P: 停止接收新输入
    loop 剩余的第 2、3 批
        P->>E: 执行 F 和 B
        E->>W: 提交更新和 unpin
        P-->>T: 返回本步结果，照常记账
    end
    T->>E: 请求维护，内部执行 drain
    E->>E: 检查队列和未完成批次
    E->>W: 等待 erase、后台写回和设备工作
    W-->>E: 完成或报告错误
    E->>E: 成功后执行维护，按需 flush
    E-->>T: 返回结果
    T->>P: 恢复进新批
```

如果在 B1 后进入 `tables.exclusive_access()`，P2、P3 仍在队列中，应立即报告尚有两批需要 forward。即使 GPU 已完全空闲，这两批也只有上层能推进。

### 4.2 HSTU 如何在指定 step 保存 checkpoint

重构前的 [HSTU 训练循环](../examples/hstu/training/trainer/training.py#L185) 在两次 `progress()` 之间保存 checkpoint。[预取 pipeline](../examples/commons/pipeline/train_pipeline.py#L993) 在 B1 前已经提交 P2，还可能为后续批次启动输入分发。原 [DynamicEmbDump](../corelib/dynamicemb/dynamicemb/dump_load.py#L148) 的设备同步可以等已发出的 kernel，无法补上 F2、B2。快照可能包含 P2 更新的 score 和准入状态，而 embedding 只更新到 B1。

**定期维护优先用有限输入段。** 复用 [HSTU 评估前的排空方式](../examples/hstu/training/trainer/training.py#L274)，每段在下一个 checkpoint、评估、增量导出或训练终点中最早的那个 step 截止。只给这段输入，启用 `execute_all_batches=True`，持续调用 `progress()` 直到 `StopIteration`。所有 rank 采用相同的边界和操作顺序。以第 1000 步为例，保存前不让第 1001 批进入 pipeline。

```python
# 训练循环伪代码。train_iter 为持续使用的输入迭代器。
for boundary in maintenance_steps:
    segment = islice(train_iter, boundary - completed_steps)
    while True:
        try:
            result = pipeline.progress(segment)
        except StopIteration:
            break
        account_for_step(result)
        completed_steps += 1
    check_boundary_on_all_ranks(completed_steps, boundary)
    with DynamicEmbExclusiveAccess(model, pg=dist.group.WORLD):
        if boundary in checkpoint_steps:
            save_checkpoint(model, completed_steps)
        if boundary in evaluation_steps:
            model.eval()
    if boundary in evaluation_steps:
        evaluate_and_drain(model)
```

**临时维护允许实际步数后移。** 可选的上层 `pipeline.drain()` 迭代返回剩余每一步的结果。若请求时已完成 1000 步且又接收两批，应按实际完成的 1002 步保存。不能直接清队列，也不能把这两步从日志和学习率计划中漏掉。首版先接入定期分段，无需改动 TorchRec 公共接口。

### 4.3 实例内部的完成条件

1. **主机检查。** 成功提交 placement 后登记一个未完成批次，覆盖显式和按需 prefetch。出队时把同一个标记交给 forward 和 autograd ctx。no-grad 在最后一次读取和必要的 unpin 提交后结束，grad 在 optimizer 更新、generic 写回及必要的 unpin 提交后结束。队列长度只用于区分尚缺 forward 的批次。host-only 没有 pin，仍需登记。正常路径只用主机状态，避免扫描 GPU ref counter 或新增 D2H。
2. **拒绝未完成的调用。** 实例健康时，仍有排队批次或待提交更新就报告各自数量，表和队列保持原状。例子是 `F1 → drain → B1`，第一次 drain 应失败，B1 后重试可成功。丢弃仍需 backward 的图时，首版保守拒绝维护，提示仅做读取时使用 no-grad。暂不通过 GC 自动解 pin，显式取消属于后续独立议题。
3. **收尾后台工作。** 在不持有表锁或 value 锁时等待此前提交的所有 [erase handle](../corelib/dynamicemb/dynamicemb/async_erase.py#L56)。单个 worker 仍要逐块拿表锁。增加对未完成 handle 和早期失败的跟踪，避免只等最后一项而漏掉首错。再等待各 backing 持有的 [writer Future](../corelib/dynamicemb/dynamicemb/state/mixed_dim_buffers.py#L214)。CPU 可能尚未发起 D2H，单次设备同步覆盖不了这部分工作。
4. **等待设备完成。** 确认后台任务不会再提交该轮工作后，首版允许使用 `torch.cuda.synchronize(device=table_device)`，覆盖 placement、独立 refill、已汇合的 CPU reader 回填、辅助流、optimizer 更新和 unpin。模型级调用按设备合并等待。该做法可能等待同设备的无关任务，仅在低频排空时使用。后续再验证能否缩小到相关 event。
5. **错误和资源。** 参数错误或维护冲突允许重试。表已被修改后发生的放置、初始化、exchange 或异步写回失败，实例保存首错并拒绝后续训练、旧队列消费、旧 ctx 更新和导出。失败实例的 drain 仍尽力收尾已提交任务，保留资源至安全释放，最终抛出首错。它不能把已失效的实例恢复为可训练状态。

**记录首错的时机。** `TableRuntime.guard_submission()` 默认从进入时开始记录异常。包含只读准备步骤时，使用 `deferred=True`，在首次可能改变状态的操作之前调用 `submission.begin()`。此后即使抛出的是参数异常或中断，也会保留首错。同一次提交内无法退回可重试阶段。

| 操作 | 允许在同一实例上重试 | 开始记录首错的时机 |
|---|---|---|
| Prefetch | 请求校验、去重、进入表访问区失败 | 尝试扩容之前。保护覆盖 placement、退出访问区、发布完成事件和构造批次状态，入队和更新分数也受保护 |
| Forward | 没有提前 gather 时，流交接失败会保留队首，调用者应使用同一批输入重试 | 取出队首之前。已有提前 gather 的结果时，从流交接开始保护，避免重试时读取其他 backward 更新前的值 |
| Backward | 重复调用在更新之前被拒绝，原实例仍可处理其他批次 | 首次接管该 ctx 之前 |
| Flush | 取得表和 cache value 访问权限之前失败 | 调用写回之前 |
| Load | 内置 storage 在首个分片的元数据和文件校验失败时保留原有表和 optimizer 参数 | 写入 optimizer 参数或表状态之前。一个 V2 实例的同一次 load 覆盖全部分片、逻辑表和 counter。外部 storage 只提供整体 load 接口，调用前开始保护 |

这里的重试只涉及 DynamicEmb 实例的逻辑状态，前提是 CUDA 上下文和底层资源仍可用。排空不会回滚已提交的写入。

<a id="backward"></a>

#### 4.3.1 表更新只允许一次，分层通信保留重复反向测试

**拟定接口约定。** 每次 `DynamicEmbeddingFunction.forward` 产生的 autograd ctx 最多进入一次表层 backward。限制按 ctx 生效，同一个模块、同一个 key 的不同 forward 各自独立。分层输出通信仍支持复用同一份反向计划。此项变更需要同时调整测试与公开文档，当前代码尚未实施。

| 调用顺序 | 预期行为 |
|---|---|
| F1 → B1，第一次带 `retain_graph=True` | 正常更新并按原路径释放 pin。保留计算图不延长表中 slot 的保护时间 |
| 同一 F1 → B1 → B1，或两个 loss 分别反传到同一 F1 | 第二次进入该 ctx 立即抛出 `RuntimeError`。多个 loss 需要一次表更新时先合并 loss 再反传 |
| F1 → F2 → B1 → B2，或两个 forward 的 loss 相加后一次反传 | 仅原地更新路径支持。每个 ctx 各更新一次、各自完成记账。共享 key 仍由未结束批次保护 |
| 仅对分层输出通信做两次反向 | 两次都应返回正确的 lookup 梯度，均不进入表更新 |

**为何要拆开验证。** [现有用例](../corelib/dynamicemb/test/unit_tests/test_hier_dist.py#L1917) 对同一个 loss 调用两次 backward。[两套模型](../corelib/dynamicemb/test/unit_tests/test_hier_dist.py#L1006) 都使用 DynamicEmb 表，区别在于通信实现。[表比较](../corelib/dynamicemb/test/unit_tests/test_hier_dist.py#L963) 只导出 key 和 embedding。两边同时重复扣减 pin 仍可能通过比较。对一个仅被本批引用的 slot，当前代码会从 1 减到 0，再减到 −1。若 slot 在两次反向之间被复用，旧 ctx 还可能写到其他 key 的行。只加拒绝检查会让原测试在 ref 分支的第二次 backward 就中断。

**表层修改。** 在 forward 初始化 ctx 的一次性标记，在 [backward 入口](../corelib/dynamicemb/dynamicemb/batched_dynamicemb_function.py#L1698) 先检查并置位，覆盖 cache、HBM-direct 和无 pin 的 generic 路径。沿用单一训练提交方假设，不增加 GPU 同步。

```python
# DynamicEmbeddingFunction.forward
ctx.backward_started = False

# DynamicEmbeddingFunction.backward
if ctx.backward_started:
    raise RuntimeError(
        "DynamicEmb supports only one backward per table forward. "
        "Combine losses before calling backward."
    )
ctx.backward_started = True
# 继续已有的梯度处理、优化器更新、释放 pin 和批次记账
```

检查早于梯度裁剪、归约、`optimizer.step()`、更新和 unpin。重复调用本身不使健康实例失效，不重复结束批次。首次更新若已部分修改表后失败，仍走首错处理，禁止重试。表层检查只能保护本 ctx，外层通信、dense 梯度或其他模块可能已执行，不能承诺整张图回滚。

**回归拆成两项，随表层改动一起交付。**

1. **分层通信测试。** 仅在 [`run_orders`](../corelib/dynamicemb/test/unit_tests/test_hier_dist.py#L1821) 的重复反向场景中，让 ref 和 hier 的 [`Probe`](../corelib/dynamicemb/test/unit_tests/test_hier_dist.py#L781) 在 lookup 输出处截断表层计算图。保持模型处于训练模式，仅用 `torch.no_grad()` 包住原 lookup，让表走[读完即释放 pin 的路径](../corelib/dynamicemb/dynamicemb/batched_dynamicemb_tables.py#L1407)。退出该作用域后用 `out.detach().requires_grad_(True)` 作为通信输入，保留行映射和梯度 hook。直接对带梯度的 lookup 输出 detach 会遗留无人释放的 pin。不得对整个模型使用 no-grad 或切到 eval，否则失去待测分层反向路径。
2. **表层拒绝测试。** 使用真实 grad forward 和同一 loss，第一次 `backward(retain_graph=True)` 后保存状态，第二次断言抛出预期异常。与单次更新对照核实首次结果，逐项比较拒绝前后的 embedding、Adam 的 m、v 和步数、主表与 overflow 引用计数及未完成批次数。覆盖 SGD、Adam、共享 key、无 pin 路径，以及第一次释放后槽位被复用的情形。验证另一批仍能正常 backward，最终 drain 成功。

通信测试保留原来的两次 backward 和后续正常训练 step。每次都单独复制 hook 收到的梯度，按 key 比对 ref 与 hier，断言 hook 被调用两次且实际走了分层算子。避免只检查第二次结果或把叶子张量累加后的 `.grad` 当成单次梯度。验证通信反向没有修改表或留下 pin，保留其他调用顺序的端到端覆盖。

**兼容性说明。** 实施时同步更新 [分层设计第 7.4 节](../corelib/dynamicemb/docs/hier_output_dist.md#L1063)和[支持矩阵](../corelib/dynamicemb/docs/hier_output_dist.md#L3004)，注明 `retain_graph` 保留的是 [输出通信的反向计划](../corelib/dynamicemb/dynamicemb/shard/hier_output_dist.py#L940)。在 [DynamicEmb API 文档](../corelib/dynamicemb/DynamicEmb_APIs.md) 给出表层一次更新的限制和合并 loss 的示例。

<a id="maintenance"></a>

### 4.4 维护操作约定

下表为拟议行为。调用方先完成上层排空，维护入口内部统一执行表级排空检查。调用方可在修改外部状态前显式进入独占作用域，确认最后一批的异步任务成功完成。

| 操作 | 要求排空 | 排空后的行为或独立依赖 |
|---|---|---|
| `reset_cache_states` / TorchRec `purge` | 有 cache 时需要 | 保留各缓存策略的持久化约定。inclusive 无外部存储时先 flush，再清空 slot 和 ref counter。旧批次不能继续持有这些 slot |
| `dump` | 需要 | 允许训练期间定期保存。flush 后保持表稳定，覆盖所有表的 key、value、score、可选 optimizer 和 admission counter 的导出 |
| `export_keys_values` | 需要 | flush 后完成全部分块读取。现有 [Retrieval 评估](../examples/hstu/training/trainer/training.py#L70) 已在评估迭代器耗尽后导出 |
| `incremental_dump` | 需要 | 完成更新后再确定阈值边界、导出行并消费 retained 列表。若 P2 已更新 timestamp 而 B2 尚未更新 value，提前推进阈值可能漏掉 B2 的变化 |
| `load` | 需要 | 覆盖权重、score、优化器、驻留 cache 刷新、内部扩容及 admission counter 恢复。保持与 TorchRec 加载钩子的调用顺序兼容 |
| `replay_increment` | 目标实例需要 | 独占验证、按需 flush、复核、写入与缓存失效全过程。允许[推理副本更新](../corelib/dynamicemb/example/example.py#L1184)和[带优化器的恢复](../corelib/dynamicemb/test/unit_tests/incremental_dump/test_replay_increment.py#L375)。目标不能同时执行推理或训练。持续接收增量的副本不得独立写入 |
| `flush` | 无需整条流水线排空 | 在表和 value 访问顺序内等 refill、已提交更新及 writer，写回仍有有效目标的 cache 行。无需等待未来的 backward |
| 正常 expand、分块 erase | 无需 | 继续按 map、映射和已提交的表操作建立依赖。不能从 placement 内递归调用 drain |
| eval、`pop_*` | 各自按需等待 | eval 先读 cache，miss 再读 backing，跨流读完交回完成点。pop 等列表生产者并保护主机列表。保留进入 eval 和单独 pop 前先等 erase 的约定 |

**维护覆盖整个操作。** 由上层暂停提交直至维护结束。公共入口先检查所有相关实例，再执行内部操作。分布式入口要在创建文件、消费 retained 列表、改写表和进入后续 collective 之前，在相应参与组内达成一致。任一 rank 报告冲突或收尾错误，所有参与 rank 一起退出，避免其他 rank 留在 barrier。模型级和模块级入口共用内部实现，已排空的维护上下文直接调用内部 flush、扩容等操作，避免重复同步和递归获取非重入锁。恢复训练前发布维护完成事件，后续跨流访问须等待它。

裸指针和外部保留的 view 可能绕过调度。沿用公开后关闭后台写回的策略，跨 remap 不得复用旧 view。销毁时收尾已发出的 GPU 和 CPU 工作。

<a id="growth"></a>

### 4.5 扩容按实际改动分级

| 操作 | 可能失效的对象 | 推荐处理 |
|---|---|---|
| 容量估算、计数确认 | 估算值可能过期 | 使用有序的 bucket sizes、row counters 和本批 unique 数。无增长时不等待 refill 和 writer |
| 只 rehash，`use_rows_=True` | hash slot、map 指针、ref counter 所在位置 | 完成旧 map 用户的提交和依赖，迁移 key、score、row、pin、reclaimed 状态，发布新 generation。已冻结物理 row 的旧 exchange 可继续，前提是映射和行内容的访问顺序稳定 |
| 只扩 value 行数 | 行上限、view、reader 描述符 | 检查实际是否需要新映射。NO_EVICTION 可以只增长行数。旧地址即使保持稳定也要更新行界限 |
| host 映射扩容 | CPU 地址、CUDA 地址、已生成的地址数组、写回目的地 | 禁止新任务捕获旧地址，等旧映射的 GPU 用户、CPU gather 和 writer 完成，才可 unregister、mremap、重新注册和发布 |
| HBM VMM 追加映射 | 容量和可访问范围 | 当前在原虚拟地址尾部追加页。初版保留现有同步，待覆盖全部访问入口后再单独评估缩小等待范围 |
| row 跟随 slot 迁移的 rehash | slot 与 value row 都可能改变 | 按 value 迁移处理。若活跃批次还保存旧 row，须先排空或显式转换所有引用 |

现状中 `_expand_tables_impl` 可以同时做 rehash 和 value 增长，NO_EVICTION 则分开检查。训练 prefetch、普通 storage load、HybridStorage load 都能触发扩容。应在 `state/expansion.py` 的实际变更处统一建立依赖，覆盖全部入口。常规 inclusive 训练的 cache 创建时 init capacity 等于 max capacity，主要扩容对象是 backing。

**当前的保护和局限。** `MixedDimBuffers.grow_to` 先等 writer、失效 reader，再进入 `extend`。host 和 device 的 Python 包装均调用 `torch.cuda.synchronize()`。它会连带等待同设备上的无关工作，且依赖调用线程当前设备。HostVMM 可能用 `MREMAP_MAYMOVE` 改掉地址。给某条流排一个 wait 并不能阻止 CPU 立即执行 unregister。初版应保留物理扩容的同步兜底，明确绑定目标设备。只有所有可能持有旧地址的访问都纳入跟踪后，才考虑用特定事件的主机等待替换它。

**跨代的两类引用。** inclusive 缓存路径的 batch 保存 cache slot，storage rehash 保持 backing row 时无需重查 cache。HBM-direct 则由 storage 持有 pin，旧批次如果跨过 rehash，现有 `refresh_slots_after_rehash` 会重新定位 slot。跨流还需保证新 map 构建完成，旧 map 的 unpin 与迁移互相有序。仅比较 Python generation 无法建立 CUDA 执行顺序。建议把定位和 unpin 放入同一次受保护的 map 访问，在 rehash 前收集已提交的旧代释放。此处是需要专项验证的跨流风险。

<a id="components"></a>

## 5. 模块边界

| 拟议位置 | 职责 |
|---|---|
| `dynamicemb/state/table_access.py` | 迁出 `FairLock`、普通 `TableAccessGate`、`table_section`。提供公平提交、同设备 event 排序、异常退出时记录已经提交的工作。兼容旧导入和自定义 guard |
| `dynamicemb/state/table_runtime.py` | 每个表模块一个 `TableRuntime`。持有 `table_gate` 和 `cache_backward_gate`，管理 prefetch 队列、活跃批次计数、异步 erase、写回等待、独占访问和首错状态。`wait_for_table_work` 等待本地任务，`propagate_rank_errors` 在进入下一阶段前传播错误 |
| `batched_dynamicemb_tables.py` 与模型级入口 | 暴露 `tables.exclusive_access()` 与 `DynamicEmbExclusiveAccess(model, pg=None)`。通过只读属性 `module.runtime` 取得调度器，单表和模型入口共用 `exclusive_table_access`。训练循环保留进批和计步权 |
| `dynamicemb/state/exchange.py` | `ExchangePlan` 持有回填和写回所需的索引、有效读取数和 victim 快照 |
| `dynamicemb/lookup/prefetch_executor.py` | `PrefetchExecutor` 按依赖调度行交换、初始化和 sequence 或 unique 行的读取。表访问保护负责发布本批的完成事件 |
| `dynamicemb/state/mixed_dim_buffers.py` 与 native I/O | 持有实际映射和 view、读写实现、复用缓冲与 writer Future。地址变更刷新描述符。底层直接调用仍通过同一 I/O 对象落实等待，避免双份 Future |
| `dynamicemb/state/expansion.py` | 计算增长计划、区分重哈希和映射增长、在变更边界调用调度器。计数和扩容策略仍由这里管理 |
| `dynamicemb/async_erase.py` | 保留 worker、handle、流选择和扫描调度。只取得每块的访问上下文，移除对 prefetch 流和读写策略的了解 |

`TableRuntime` 按 FIFO 持有预取的 `PrefetchState`，每份状态各自保存 `offsets`、`reverse_indices` 和 `batch_ready`。forward 用 `peek_prefetch()` 检查输入尺寸，随后 `consume_prefetch()` 在消费流上完成 `wait_on` 和 `record_stream`，成功后才出队并增加活跃批次数。显式预取在交接失败时可以重试。按需预取若已提前 gather，失败则记录首错，防止重用旧值。no-grad 在读完并提交 unpin 后结束批次，训练在 backward 提交更新后结束。forward 将 runtime 单独传给 autograd，避免队列中的状态反向持有 runtime。

V2 创建本地 storage 后，为每个 tier 登记 `buffers.wait_for_writeback`。回调在等待时读取最新的 Future。扩容会更新 buffer 内部的地址，保留同一个 buffer 对象。没有本地 storage 的外部服务无需登记。排空时先等所有后台任务，再按设备同步，最后在进程组内传播失败。

**序列输出单独处理。** 显式 prefetch 不分配输出。forward 统一确定目标和行映射，在分层通信窗口内调用一次 `output_alloc`，backward 沿用该映射。仅在可预填时提前申请内部输出。`ExchangePlan` 仅描述行交换。`GatherPlan` 携带可读槽位和目标，省略 `reverse_indices` 时按 unique 顺序读取。部分拒绝或转换精度时，forward 仍按约定写入外部输出。

### 调度器保存的状态和交接规则

模型实例保存最近的 metadata、完整 GPU 表访问和 value 更新完成点，以及前一次使用的回填流。每批只持有自己的 ready 和已有的 slot、row 等张量。每组 backing 映射持有一个 writer Future 和可复用的 reader。把 map generation 与 buffer 映射版本分开，前者决定是否重查 slot，后者决定是否重建地址和边界描述符。

| 当前请求 | 进入时 | 退出时 |
|---|---|---|
| 同一有序回填流的 reserve placement | 在生产流等前次 metadata。容量检查若发现物理增长，在覆盖旧地址前升级为映射维护 | 生产流记录 metadata。回填流排在前次回填之后，等本批所需的输入，结束时汇合本批生产流并记录 ready。即使没有新 exchange 也继承该流的完成顺序 |
| 普通 placement、退出独立回填路径、erase chunk | 等上次完整 GPU 表访问。实际读写 backing 时再接入 writer 依赖 | 当前流记录完成，普通 placement 复用本次退出事件作为本批 ready。无事件的外部 guard 由调用方负责跨流交接 |
| 新启用或切换独立回填流 | 等上次完整 GPU 表访问 | 新流汇合本批生产流，记录新的 ready，后续同流批次才可提前执行 metadata |
| forward、backward | forward 等自己的 ready。本地 inclusive cache 的原地更新通过 `cache_backward_gate` 排序 | 更新完成点在 optimizer 之后。unpin 提交晚于最后一次读写，slot 迁移还要等旧代 pin 操作 |
| 映射维护 | 在表锁内停止发布旧描述符，等待旧映射相关工作真正完成。不能在 GPU 上排一个 wait 后就让 CPU 改地址 | 更新映射版本、ptrs、reader、writeback tables 和 row limits，新用户等发布完成 |

`TableRuntime` 按实际的 `StorageLayout` 创建 gate。所有布局都有 `table_gate`。只有 `local_inclusive` 使用独立的 `cache_backward_gate`，其他布局调用这个接口时直接进入上下文，不创建额外的 CUDA 事件。

| 调用 | 访问顺序 |
|---|---|
| `runtime.table_access()` | 使用 `table_gate`。prefetch 可传入有序回填流，erase worker 逐块直接获取同一个 gate |
| `runtime.cache_backward_gate()` | 为被 pin 的 cache 行提交 optimizer 更新，允许与后续 placement 并行 |
| `runtime.table_access(include_cache_backward=True)` | flush 和 eval 先取得表访问权，再等待 cache 更新。退出时反序释放。读取完整值时不能使用仅等待 metadata 的回填路径 |
| `DynamicEmbExclusiveAccess` | 在 gate 外完成后台等待，再获取各表的独占访问权。嵌套的表操作复用已有保护。单个 rank 进入失败时，其他 rank 也会退出并释放已取得的 gate |

### 已提交代码和修改区分别迁移什么

| 当前实现 | 目标 |
|---|---|
| 已提交的 `_table_gate`、`cache.value_gate` 和 erase 分块 guard | 保留公平性和分块粒度，移到公共访问组件。erase 继续管理每次扫描的 generation 和在途块数 |
| 已提交的 `sequence_exchange`、`gather_sequence_hits`、PDL 调用和后台 writeback | 由 exchange 执行器组织快照后的分叉与汇合，底层保留 native 发射约束和对映射的强引用 |
| 修改区的 `refill_stream` 跨层传参、`_last_metadata`、`_last_access` 和 `batch_ready` | 归入实例调度和每批 ready，取消在 `async_erase.py` 里做 placement 专用判断 |
| 修改区的 CPU 读、GPU 直读选择和 `pending_prefetches >= 4` | 归入 exchange 策略。队列长度用于性能选路，正确性由依赖关系和 pin 决定 |

### 接口草案

以下伪代码描述调用方和调度器的职责。已有入口继续由 `BatchedDynamicEmbeddingTablesV2` 暴露。计划中的张量沿用 placement 的结果，避免为组装计划新增整批复制。

```python
inputs = prepare_unique(batch)
with execution.placement(mode) as step:
    growth = storage.plan_growth(inputs.sizes)
    if growth.required:
        step.apply_growth(storage, growth)
    placement = lookup_admit_insert(inputs)
    plan = prepare_exchange(placement)
    step.submit_exchange(plan)
    record_evictions_and_metrics(placement)
state.ready = step.ready

# 在实际消费流上
state.ready.wait_on(forward_stream)
state.record_stream(forward_stream)
output = gather(state)
```

| 拟议的内部入口 | 调用位置 | 负责的交接 |
|---|---|---|
| `execution.placement(mode)` | `dynamicemb_prefetch` | 选择前序依赖，持有本次提交权，退出时发布本批 ready |
| `step.apply_growth(storage, growth)` | 容量检查确认需要增长后 | 复用当前表锁，按 map 和映射的实际变化升级等待 |
| `step.submit_exchange(plan)` | reserve 路径准备好快照和行索引后 | 将工作提交到选定的流，并保证临时张量存活到最后一次使用 |
| `state.ready.wait_on(stream)` | forward 从队列取出对应状态后 | 只在实际消费流建立本批依赖 |
| `execution.optimizer_update()` | backward 的 fused update 或 generic 写回 | 排序值更新与维护读取。最后一次写回和必要的 unpin 提交后才结束批次 |
| `execution.release_pins()` | backward 和 no-grad forward | HBM-direct 在同一次 map 保护内重查和提交 unpin。先退出 value 访问再取得 map 保护，避免反向拿锁 |
| `execution.erase_chunk()` | erase 每次扫描一个块时 | 在持锁期间取得当前 map 和 generation，允许下一块前插入训练任务 |
| `wait_for_table_work(modules)` | 单表或模型级收尾 | 检查未完成批次，在表锁外等后台提交方，按设备等待并传播首错 |
| `execution.flush()`、`execution.exclusive_access()` | 独立 flush 和需要排空的维护入口 | 前者汇合已提交的访问，后者复用排空结果并保护整个维护区间 |

- 进入 placement 时显式传递独占访问与有序 refill 的能力，输入唯一性仍由去重路径保证。替换现有两处 `isinstance(table_gate, TableAccessGate)` 判定，避免包装后误关快路径。未知 guard 保守回退。普通 gate 仍适用于 separate、external、NINE 和 generic。旧 separate 路径可能在 exchange 后才插入 storage，并通过 value gate 做 backfill，不能直接复用 reserve 的放行条件。
- 退出 placement 时，无论是否有 exchange，都把相应依赖发布给下一批。将 gate 的锁交给同一上下文中的扩容逻辑，避免递归获取非重入公平锁。多锁顺序固定为表访问 → value 访问，CPU writer 完成不反向申请这两个锁。
- Native 层继续负责 CUDA stream 上的 chunk、copy、scatter、PDL 连续发射和资源上限。外层只管理算子之间的交接，保留 CUDA stream capture 和不支持 PDL 时的回退。
- 错误发生在已修改表之后时，记录首个错误，保留仍被异步操作使用的资源，后续训练和导出稳定报错。后台写回错误在下一次依赖它的访问或显式收尾时传播。保留 cache 放置失败即停止训练的语义。

<a id="rollout"></a>

## 6. 分阶段实施计划与验收

先把现有调用方迁到安全边界，再把排空设为默认前置条件。正确性修复、调度迁移和性能调优分开提交。下表都是计划中的验收项。

| 阶段 | 改动范围 | 通过条件 |
|---|---|---|
| 1. 固定基线 | 保存当前工作区及未跟踪的 host read 源码，记录实际路径和时间线。标准回归加入 `test_storage_eviction_under_cache.py`、`test_inclusive_placement.py`、`test_storage_lookup_groups.py` | 三份测试各运行一次。记录普通流、独立 refill、reserve、无锁选择及现有 checkpoint 的队列状态 |
| 2. 分开交付行为变更 | 输出所有权单独提交。表层一次更新检查、[两项回归](#backward)和兼容性说明一并提交 | 非恒等映射、部分拒绝、dtype 转换、输出地址和峰值显存正确。通信两次反向均正确，表层第二次反向在修改前拒绝，下一步训练正常。批次记账与 drain 断言在阶段 3、4 接入 |
| 3. 迁移调度和首错处理 | 迁出公共 gate，接入 `TableExecution`、每批 ready 和主机批次计数。分离消费等待与 `record_stream` | 延迟 X1 时 P2 全命中正确，延迟 X2 时 F1 可先完成。覆盖普通跨流、切换回填流、外部 guard、B1 → F2 与 no-grad。注入 cache 拒绝和初始化失败，旧 ctx、eval、重试和 dump 都能观察首错 |
| 4. 提供显式独占作用域 | 先提供实例和模型级 API，暂不强制改变现有维护调用点 | 通过下方排空用例。最后一批的 writer 失败无须下一次 backing 访问也会在 drain 抛出 |
| 5. 接入上层与维护 | HSTU 先按 checkpoint 和 eval 边界分段，再启用维护入口统一预检。调整[只读指标测试](../corelib/dynamicemb/test/test_batched_dynamic_embedding_tables_v2.py#L3785)使用 no-grad，另测在途 reset 被拒绝 | 验证指定步保存、恢复后的下一批、导出和增量阈值。多 rank 任一方冲突时一致退出，无部分写入或 barrier 挂起 |
| 6. 拆分 exchange 与扩容 | 分两次迁移。先提取具名计划和结果，保留发射顺序。再分开容量决策、map 迁移和物理增长 | 延迟 P1 读取并让 P2 复用 backing 行，比对 embedding 与 Adam 的 m、v。覆盖只换 map、只增 value、同时增长、load 扩容和跨代 unpin |
| 7. EOS 配对验收 | 各阶段分别测稳态开销和排空耗时。固定输入、读写策略、CPU 亲和性和训练顺序 | P2 metadata 仍可与 X1 并行，F1 只等本批。稳态无新增设备同步、D2H 计数读取或每批 drain。记录 CPU 等待、event 数、GPU 暂存和 pinned 内存峰值 |

### 排空专项用例

| 输入与时序 | 期望结果 |
|---|---|
| 空实例、连续两次 drain、之后继续训练 | 无副作用，不清 cache，不推进 score 和 optimizer step |
| P1、P2、P3、F1、B1、drain | 立即报告两批尚未消费。继续完成 F2、B2、F3、B3 后成功，输出和更新次数与无维护对照一致 |
| host-only F1 之后、B1 之前请求 load 或 replay | 即使没有 pin 也在修改前拒绝，B1 后重试通过。未做 backward 就丢弃图时给出可定位的错误 |
| 延迟独立 refill、CPU gather、writer、跨流 unpin 和多个 erase | drain 等到真实完成，不持锁阻塞 erase，不漏掉较早任务的异常。失败后无半成品导出 |
| 固定第 1000 步保存，另测临时请求时已多接收两批 | 分别在第 1000、1002 步完成维护。核对样本顺序、scheduler、指标、恢复位置和各 rank 步数 |
| P2 更新 timestamp，B2 尚未更新 value | 增量导出预检失败且不推进阈值、不消费 retained 列表。B2 完成后导出并在副本核对新值 |

**性能对照。** 用当前工作区作为重构前对照，分别覆盖增长期和稳态、按需和深度 1、5、SGD 与 Adam、4 KiB 与 THP。连续训练含 dense、两个 backward 和末尾排空。历史数据用于校验量级，验收时以同卡配对差值和逐轮波动判断回退。[已有配对记录](backing_read_dispatch.md)

| EOS H100，FP32 D128，4 KiB，深度 5 | 固定读法，四轮各 500 批 | 最终构建 auto，两轮各 500 批 |
|---|---:|---:|
| SGD，独立回填流 | CPU 分块 4.994 ms/批 | 5.003 ms/批 |
| Adam，独立回填流 | GPU 直读 8.681 ms/批 | 8.725 ms/批 |

**后续单独验证的优化。** 放宽纯 key erase 等待、改变 victim 查询与快照的先后顺序、缩小物理扩容的同步范围。每项都要能用单独的实验说明收益和安全条件。

## 7. 对照源码

| 审阅主题 | 工作区入口 |
|---|---|
| 提交顺序和 erase 换代 | [TableAccessGate](../corelib/dynamicemb/dynamicemb/state/table_access.py#L99) · [分块扫描](../corelib/dynamicemb/dynamicemb/state/erase.py#L85) |
| 预取、提交与消费 | [dynamicemb_prefetch](../corelib/dynamicemb/dynamicemb/batched_dynamicemb_function.py#L1001) · [reserve placement](../corelib/dynamicemb/dynamicemb/lookup/inclusive_placement.py#L69) · [取出状态](../corelib/dynamicemb/dynamicemb/batched_dynamicemb_tables.py#L1389) |
| 读写与序列输出 | [victim 解析](../corelib/dynamicemb/dynamicemb/key_value_table.py#L1932) · [PrefetchExecutor](../corelib/dynamicemb/dynamicemb/lookup/prefetch_executor.py) · [后台写回](../corelib/dynamicemb/dynamicemb/state/mixed_dim_buffers.py#L214) |
| 扩容与映射 | [容量决策](../corelib/dynamicemb/dynamicemb/state/expansion.py#L375) · [rehash](../corelib/dynamicemb/dynamicemb/state/expansion.py#L37) · [grow_to](../corelib/dynamicemb/dynamicemb/state/mixed_dim_buffers.py#L370) · [HostVMM 扩容](../corelib/dynamicemb/src/vmm_tensor.cu#L488) |
| pin 和维护 | [跨代重查](../corelib/dynamicemb/dynamicemb/batched_dynamicemb_function.py#L275) · [释放 pin](../corelib/dynamicemb/dynamicemb/batched_dynamicemb_function.py#L1465) · [flush 和 reset](../corelib/dynamicemb/dynamicemb/batched_dynamicemb_tables.py#L1174) |

<a id="review-status"></a>

## 8. 第二轮评审决策与验收

**保留两层排空和每批独立 ready，采纳以下六项。** 本节的限制优先于前文示例。具体复现见[第二轮评审](table_execution_design_review_v2.md)。

| 优先级 | 时点 | 问题 | 决策与验收 |
|---|---|---|---|
| P1 | 阶段 3 前 | [generic 连续 forward](table_execution_design_review_v2.md#generic) · 第 4.3.1 节允许不同 ctx 各更新一次。host-only 两次读取同一 key 的副本后，后写回的整行会覆盖前一次更新 | cache 和 HBM-direct 在更新有序时支持多个 ctx。host-only、HybridStorage 和 external-only 每实例只允许一个待写回的 forward。在下次训练态 forward 取队首或启动按需预取前拒绝，包括可能改表的 no-grad 调用，即使 key 不相交。允许 P2 提前预取，B1 后重试 F2，验证 SGD 和 Adam 两次更新 |
| P1 | 阶段 2 | [批次接管后失败](table_execution_design_review_v2.md#batch-failure) · forward 已出队或 backward 已置位，后续异常可能让批次再也无法完成 | 接管前校验失败可重试。接管后无法还原时立即记录首错。收尾所有实例的已提交工作，首错优先于未消费提示。对分配器、gather 和归约注入异常，确保 drain 返回原始错误 |
| P1 | 阶段 5 前 | [HSTU 保存入口](table_execution_design_review_v2.md#checkpoint) · 第 4.4 节要求预检先于文件操作，当前上层会在调用 DynamicEmbDump 前删除同名目录 | 最外层保存入口先收尾再汇总所有参与 rank 的结果，包括没有本地表的 rank。成功后才能改动目录，同步到期的 checkpoint 和 eval 共用一次边界处理。任一 rank 冲突或写回失败时，已有快照保持可加载 |
| P2 | 阶段 5 | 训练终点恰好没有保存或导出任务 | 在通信 quiesce 前显式执行模型级 drain，验证最后一次写回失败在各 rank 一致报告 |
| P2 | 阶段 5 | “恢复后的下一批”涵盖的状态尚不明确 | 只承诺已保存的表状态和同进程分段连续性。用固定第 N+1 批核对加载结果。新进程自动恢复游标、随机状态和未选择保存的 admission counter 不在本次范围 |
| P2 | 阶段 7 | 分段带来的重新填充开销可能被稳态均值掩盖 | 加入短段、单批尾段和保存与评估相邻的场景，分别记录重新填充、排空、文件 I/O 和总耗时 |

第一轮关于无 pin 批次、同一 ctx 重复反向、输出归属、首错传播和跨流交接的意见已落实在工作区，已验证的用例和剩余范围见[验证记录](table_execution_validation.md)。表层同一 ctx 只允许一次 backward，分层通信可重复反向。该约定与上表中两个不同 ctx 的共享 key 更新分开验收。
