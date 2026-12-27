# DynamicEmb inclusive prefetch 实施计划

2026-12-26 · 代码与验证基线 `e3c1bd27` · [用户 key 的取值范围](#reserved-keys) · [评审结论和回归](#review-results) · [实施前评审存档](#implementation-review)

本地 inclusive 训练统一使用 placement。`957f54bf` 移除了本地 reference 回退，旧的 `separate` 开关不再用于切换后端。带外部 PS 的 inclusive、NINE、HBM-direct 和 generic 仍有各自的执行路径。[早期评审](inclusive_prefetch_production_review.md)和 [EOS 历史数据](inclusive_prefetch_validation.md)中的默认路径以相应提交为准。

- **保护本批 key**。storage 在选择 victim 时保护本批命中和已安置的行。cache 持有最新的 embedding 和优化器状态。仅在 cache 驻留的 key 无法保证在 flush、reset 或重载后恢复。
- **禁止淘汰**。扩容只能降低全表负载，无法保证每个桶都有空位。`NO_EVICTION` 禁止替换旧 key，扩容后仍无法安置的已准入项会在 cache 安置前触发异常。实例记录首错，不重试或回滚已完成的写入。
- **流水线排空**。沿用 [TableRuntime](table_execution_design.md)。上层负责停止投递、消费预取并完成反向，维护入口负责检查在途状态和等待已提交的工作。

## 1. 一批数据如何执行

```text
BatchedDynamicEmbeddingTablesV2._prefetch
  └─ dynamicemb_prefetch
      ├─ 校验独占访问，选择 refill stream，去重并归约频率和分数
      └─ TableRuntime.guard_submission + 表访问保护
          ├─ 按需扩容
          ├─ prefetch_inclusive_cache_path
          │   ├─ prepare_admission → get_placement_score_arg
          │   ├─ place_inclusive_keys
          │   │   ├─ storage_key_placement → cache_key_placement
          │   │   └─ 等待计数 → compact_placement_results → 检查拒绝数
          │   ├─ 按需保存 victim、解析写回行
          │   ├─ 有插入时调用 PrefetchExecutor.submit(exchange, initialization, gather)
          │   └─ PlacementResult.record_changes
          └─ 发布 batch_ready
  └─ PrefetchState 入队 → forward 等待本批 → backward 更新并释放 pin
```

[入口](../corelib/dynamicemb/dynamicemb/lookup/prefetch.py)在扩容前检查访问许可。缺少独占许可时直接报错。显式 prefetch 不提前 gather，只有 forward 内联预取才可提前写 sequence 输出或 unique embeddings。无梯度 forward 在读取结束后释放 pin。

### 本地 inclusive 的逐 key 行为

| Cache | Storage | 准入结果 | 当前 batch 使用的值 | 后续操作 |
|---|---|---|---|---|
| 命中 | 命中 | 无需准入 | cache 最新值 | pin 一次，storage score 更新一次 |
| 命中 | 未命中 | 通过 | cache 最新值及完整优化器状态 | 尝试恢复 backing 成员关系，禁止重新初始化 |
| 命中 | 未命中 | 拒绝 | cache 最新值 | 仍 pin 并保留原值，后续遇到该 key 可重新准入 |
| 未命中 | 命中 | 无需准入 | backing 完整行 | 先保存将被覆盖的 cache victim，再回填 |
| 未命中 | 未命中 | 通过 | 新初始化的行 | 初始化 embedding 并重置优化器状态，尝试安置到两层 |
| 未命中 | 未命中 | 拒绝 | forward 使用未准入初始化器 | 返回 unique 位置，无 cache slot 和 pin |

无准入器时，有效的新 key 视为通过。允许淘汰的表可能暂时只有 cache 行。`Full` 记录首次探测无空位，最后是否安置成功要结合返回行号判断。cache 无法放置本批必需的 key 时，立即终止本批并封锁实例。禁止继续写入新值或自动重试。

### 索引和数值的依赖

1. [准入](../corelib/dynamicemb/dynamicemb/lookup/admission.py)为本批准备 `AdmissionPlan`。自定义准入先只读探测 storage，只把 miss 交给回调。[本地 inclusive 路径](../corelib/dynamicemb/dynamicemb/lookup/inclusive_cache_path.py)根据准入结果准备评分参数，再调用 storage 安置更新命中分数、处理准入、插入和允许的淘汰。
2. [Cache 安置](../corelib/dynamicemb/src/table_operation/placement/README.md)先 pin 命中并为新 key 保留 slot。发布索引时，slot 仍可能保存旧值。Python 等待计数后生成搬运列表并检查拒绝数。
3. 覆盖 slot 前保存 victim 的完整值，按最新 storage 成员关系解析写回行。回填与初始化写入互斥的 slot。全 cache hit 时，即使没有读取任务，仍须处理 storage 重新准入和统计。

## 2. 模块边界

| 模块 | 职责 |
|---|---|
| [lookup](../corelib/dynamicemb/dynamicemb/lookup) | 组织去重、准入、安置和搬运。[embedding_batch.py](../corelib/dynamicemb/dynamicemb/lookup/embedding_batch.py) 用 `EmbeddingBatch` 描述输入，用 `BatchPlacement` 关联 slot、物理行及未准入位置，反向只保留定位信息 |
| [lookup/output.py](../corelib/dynamicemb/dynamicemb/lookup/output.py) | 管理输出规格、提前分配、按 slot 读取、sequence gather 和 pooling |
| [lookup/initialization.py](../corelib/dynamicemb/dynamicemb/lookup/initialization.py) | 为新行初始化 embedding 并重置优化器状态。未准入的 key 只初始化输出中的 embedding |
| [lookup/admission.py](../corelib/dynamicemb/dynamicemb/lookup/admission.py) | 选择融合 counter、概率准入或自定义回调。内置频次准入器通过 `placement_counter()` 提供可融合的表和阈值。自定义 counter 的累计频次只替换 LFU 未命中位置的输入，保留命中位置的批内增量 |
| [score/args.py](../corelib/dynamicemb/dynamicemb/score/args.py) | `get_placement_score_arg` 根据表策略选择有效频次、自定义分数或表分数。安置使用同一份参数更新命中和初始化新 key 的分数，FLAG 策略只标记新 key |
| [KeyTable](../corelib/dynamicemb/src/table_operation/key_table.cuh) | 每个 `LinearBucketTable` 创建一个持久化的 C++ 对象，持有表布局、桶计数和淘汰策略，按需包含行分配器、溢出区和 pin 计数。Storage、Cache 和内置 Counter 都通过 `key_table` 暴露当前对象 |
| [lookup/key_placement.py](../corelib/dynamicemb/dynamicemb/lookup/key_placement.py) | 使用扩容后的 `key_table` 安置两层 key，共享 GPU 计数。Python 显式等待计数后压缩结果，检查拒绝数，返回 `PlacementResult`。值任务提交成功后再记录淘汰和指标 |
| [placement](../corelib/dynamicemb/src/table_operation/placement) | 组织 storage、counter 和 cache 的探测、写入及结果压缩。普通和确定性调度共享安置契约 |
| [state](../corelib/dynamicemb/dynamicemb/state) | 管理扩容、表访问、异步传输、行寻址和淘汰记录。[key_index_ops.py](../corelib/dynamicemb/dynamicemb/state/key_index_ops.py) 的 `resolve_writeback_rows` 只读查找 victim 的写回行，缺失时返回 −1 |
| [ExchangePlan](../corelib/dynamicemb/dynamicemb/state/exchange.py) | 只描述缓存与 backing 之间的行传输。`CacheRefill` 指定来源行和目标槽，`CacheWriteback` 指定目标行和 victim 快照 |
| [RowExchange](../corelib/dynamicemb/dynamicemb/state/exchange.py) | 选择 CPU 或 GPU 读取，按需压紧有效行，在当前流提交双向搬运。[host_row_io.py](../corelib/dynamicemb/dynamicemb/state/host_row_io.py) 管理可复用的 CPU 读取资源与后台写回任务 |
| [PrefetchExecutor](../corelib/dynamicemb/dynamicemb/lookup/prefetch_executor.py) | 用 `PrefetchStreams` 跨批复用辅助流和回填流，安排跨流等待、传输张量的生命周期、初始化、提前 gather 和 PDL 依赖 |
| [PrefetchState](../corelib/dynamicemb/dynamicemb/lookup/prefetch.py) | 每批保存 `unique_batch`、`offsets` 和 `reverse_indices`，按需附带 `placement` 和 `prefetched_embs`。通用存储路径在 forward 时才做安置，入队时 `placement` 为空 |

### 本批的值操作如何调度

表扩容并 rehash 后，调用方必须重新取得 `key_table`。原地 reset 和更新 `row_limits` 保持对象不变。每个 `KeyTable` 持有独立的 [TableOccupancy](../corelib/dynamicemb/src/table_operation/table_occupancy.h)，只用于选择 kernel。Storage 和 Counter 按需发起异步采样，直接使用最近一次完成的结果。每张表最多有一次采样在途，其间发生修改会在消费结果后重新采样。

Cache 自动选择查找 kernel 时，若占用量未知或估计值首次达到 95%，就异步采样主桶计数。当前批直接按 CPU 估计值选择，未知时先走未排序路径。确定性 placement、固定查找实现和不支持排序的布局跳过采样。CUDA Graph 捕获期间延后采样和查询。

`CachePlacement.synchronize()` 仍需等待本批的 D2H 计数，首次成功等待后用插入数减去淘汰数更新估计值。采样在途时单独累加净增量，样本返回后再加回，避免丢掉后续批次的更新。若 overflow 导致估计偏高，主桶采样会修正它。

按 key 删除时，先假设每个请求都删掉了一条记录，下一次自动选择 kernel 时异步核实。这样满表少量删除后仍可选排序路径，未命中和重复请求造成的低估会由删除后的采样修正。按 score 批量删除、reset 或插入被拒绝时废弃旧估计和在途样本对 Cache 的修正。

EOS H100 上与同步核实版本配对测试，每组 20 批。增长期额外的 `cudaStreamSynchronize` 从 2 次降至 0 次，每批按 key 删除时从 20 次降至 0 次。两种场景的 D2H 次数分别保持 22 和 40，每批仍有一次 placement 计数的 event 等待。满表容量 16,384、每批放置 1,024 个新 key 时，若每批只删 1 个 key 就丢弃估计，反复走未排序路径会使 placement 耗时从 2.72 ms 增至 4.76 ms。保留临时估计后复测，同步版和异步版分别为 2.702 和 2.696 ms。常规 SGD 和 Adam 稳态未观察到稳定的端到端加速。

进入表访问保护前选定 refill 流，让同一条流上的回填有序执行。扩容完成后，入口将两级 buffers、initializer、optimizer 和当批调度选项交给执行器。先保存 victim，再提交独立的任务。使用 CPU 读回时，`RowExchange.prepare` 在 producer 上压紧有效行。启用独立 refill 流时，`PrefetchExecutor` 让它等待 producer，并在该流上为实际传输的张量调用 `record_stream`，随后才调用 `RowExchange.submit`。回填与初始化写不同的槽，允许并行。提前 gather 只读命中和初始化完成的行。PDL 通过现有 native launcher 提交 exchange 和 gather，保留两者的发射顺序。

按需 forward 传入 `OutputSpec`，使用当次调用的实际 layout、输出 dtype 和分配器。`prefetch_inclusive_cache_path` 在压缩后根据实际未准入位置选目标。全命中、全量回填和没有 cache 插入的批次把读取留给 forward。显式 prefetch 将输出分配和 gather 留给 forward。

| 情况 | 提前准备 | `forward_inclusive_cache_path` 完成的操作 |
|---|---|---|
| 同 dtype 的 sequence，全部准入，无外部分配器 | 按 `reverse_indices` 写最终 `output_embs` | 补齐回填槽对应的输出行 |
| pooled、转换 dtype 或有拒绝行 | 按 unique 顺序写 `unique_embs`，拒绝行只初始化一次 | 补齐回填行，再做 pooling 或展开 |
| 同 dtype 的 sequence，全部准入，分层通信分配器接管输出 | 不提前分配 | 在有效窗口调用一次分配器，按 `output_row_indices` 写出并为反向保存行映射 |

`PrefetchState.prefetched_embs` 为空表示 forward 需要完整读取。有值时，`PrefetchedEmbeddings` 的两个目标恰好一个有值。此时 `pending_slots` 为空表示无需补读，非空时只有非负槽位需要补读。被拒绝的 unique 行在两次 gather 中都跳过，不写入缓存或优化器状态。

显式预取时，F1 开始消费第一批结果，P2 可能仍在初始化新行。如果两者共享初始化器，两个 CUDA 流独立更新 cuRAND 状态会导致重放结果随调度变化。因此 F1 在 fresh 所用的辅助流上初始化拒绝行，通过流事件保证目标缓冲区可用、完成后再消费。无拒绝行时省去这次交接。见[延迟第二批初始化的回归测试](../corelib/dynamicemb/test/unit_tests/test_ordered_inclusive_training.py)。

## 3. 分阶段提交与验收

每一项单独评审。功能修复与对应回归一起提交。勾选表示已完成该项实现及针对性验证，完整发布条件另见第 4 节。

### A. 建立可复现的对照

- [x] 在 [test_prefetch_placement_contract.py](../corelib/dynamicemb/test/unit_tests/test_prefetch_placement_contract.py) 与 [test_storage_eviction_under_cache.py](../corelib/dynamicemb/test/unit_tests/test_storage_eviction_under_cache.py) 补齐第 1 节六种组合，尤其是全 hit 重新准入、被拒后再次准入、替换失败后仅有 cache 行。使用可预测初始化值和非零 Adam 状态，检查更新、淘汰、flush、reset 和重载。
- [ ] 补齐 native op 和实际传输方式的组合覆盖，包括空批、不同准入策略、双 score、确定性和两种行寻址。非独占请求应在扩容前失败。
- [x] 在独立冲突测试和 EOS 对照脚本中使用真实哈希选出同桶 129 个 key，桶宽 128，全表至少 8 桶。分批插入且最后一批只有第 129 个 key。在当时的上游、reference 和 reserve 上分别检查索引、导出和重载。记录实际是否扩容及发生替换的位置。
- [x] 在分布式测试中分别构造无本地表、无 collection、单 rank 目录失败和全组无表。设定进程组超时并检查所有参与 rank 结果。将新增文件接入 `test/unit_test.sh` 对应分组。

**通过条件**　可区分实现的已有差异和回归。无淘汰表按 key 检查全量保留，允许淘汰的表在同分情况下按合法 victim 集合和成员一致性检查。原始 storage 行可能落后于 cache，比较完整值前先走正常维护流程。

### A1. HBM-direct 插入失败

- [ ] 本次 PR 保留上游 HBM-direct 实现。后续单独处理已准入项插入后没有有效行的情况，在发布批次前报错。保留普通拒绝时由 forward 初始化的语义。补测重复位置哨兵、转换 dtype、pooling 和 retain 开关。已有跨批 rehash 测试独立检查输出和 pin 释放。

<a id="reserved-keys"></a>

### A2. 用户 key 的取值范围

[哈希表](../corelib/dynamicemb/src/table_operation/types.cuh#L154)保留 int64 的 `-4` 至 `-1` 和对应的 uint64 位模式。调用方须在生成用户 key 时排除这四个值。[int32 key](../corelib/dynamicemb/test/unit_tests/test_embedding_dump_load.py#L228)按符号扩展为 int64，同样遵守此约定。`-5` 可以正常使用。

EOS H100 上的边界检查确认，显式传入保留值时，placement 会跳过对应位置，forward 可能保留输出缓冲区中的原值。调用方不能依赖这些位置的输出或期待入口抛错。合法负数 `-5` 和因准入策略被拒绝的合法 key 均按预期完成初始化。

### B1. 对齐上游

- [x] 核对固定表布局、EBC prefetch、pooled/dedup、确定性 RNG、TorchRec 版本判断和 2D 测试。先合并验证，再确认固定表实际选路。

### B2. 禁止淘汰

- [x] 对 NO_EVICTION 的 placement 禁用替换。检查 Full 及 NoCapacity，独立于 retain 计数。测试同一批命中、成功占位和冲突，测试一次翻倍仍然碰撞的输入。旧 key 不被替换，异常后禁止继续使用表。保持原有扩容时序，记录额外同步成本。

### B3. 分布式维护

- [x] 父组预检、写入副本组执行、分片组目录检查、父组汇报按顺序完成。覆盖模型和第二张表的目录异常、全空和不兼容拓扑。保留通信超时处理进程失联。

- [x] 2D 同步由上层停止投递，消费全部预取并完成反向。同步入口检查排空，沿分片和副本两个方向传播预检失败，之后才根据时间戳选择 key。未完成批次不推进阈值，完成后可重试。`mark_synced()` 只检查本地状态，由上层确保各副本一致。

### C. 原生支持固定表和可增长表

在 [placement/views.cuh](../corelib/dynamicemb/src/table_operation/placement/views.cuh) 和 [storage/storage_key_placement.cu](../corelib/dynamicemb/src/table_operation/placement/storage/storage_key_placement.cu) 收拢行寻址。按整个 storage group 选择策略，命中、首次插入、reclaimed 复用、victim 替换四处共用同一规则。

`DynamicEmbTableOptions.value_row_mapping` 默认取 `RowMapping.AUTO`。分片和容量调整后，若组内任一表可能扩容或禁止淘汰，整组使用 `INDIRECT`，其余使用 `SLOT`。固定表也可显式选 `INDIRECT`。当 rehash 改变 key 的 slot，独立的 row 编号保持不变，已经预取的批次仍能访问同一行。显式 `SLOT` 与扩容或禁止淘汰冲突时在建表阶段报错。

| 操作 | `RowMapping.SLOT` | `RowMapping.INDIRECT` |
|---|---|---|
| 定位 value row | `flat_slot - bucket_offsets[tid] * bucket_capacity` | `rows[flat_slot]` |
| 未分配行 | 直接得到表内 slot | 首次占用才分配，检查行上限 |
| 复用 | 同一 slot 对应同一表内行 | 保留已分配的 row，避免重复递增计数 |
| native 参数 | 不分配 rows、row counters 和 row limits | 校验并传入完整分配器参数 |

- [x] 绑定层拒绝只传入部分行分配器参数。两种寻址均可直接使用 placement。cache 的 overflow、pin 与 storage 行仍按各自布局计算。
- [x] 以两张以上表验证非零表偏移、跨表相同 key、混合容量组、erase 后复用、满桶替换、多批跨 rehash。检查固定表实际命中 placement，且没有分配备用 rows 数组。复测 SGD 和 Adam 完整行。

### D–F. 统一本地训练路径

- [x] 将批次、准入、行寻址和传输分开。所有 initializer 先生成 padded 行再写入 cache，保留自定义准入器的真实 miss 回调。见[原地初始化的性能对照与移除原因](cache_initialization.md)。
- [x] [确定性调度](deterministic_placement_design.md)、双 score 和自定义 score 函数都由 placement 支持。删除旧融合实验入口及本地 reference 回退。带外部 PS 的入口维持原实现。
- [x] 在独占访问保护下解析写回目的地，验证拒绝、零读取、仅重新准入、后台失败及跨批写回。用固定分数检查受保护的命中项、连续 pop、flush、reset、重载和重新访问。

<a id="review-results"></a>

### 12 月 22 日评审的处理结果（12 月 26 日更新）

| 项目 | 当前结论和回归 |
|---|---|
| 2D 同步遗漏在途批次 | `543e71ba` 在 [sync](../corelib/dynamicemb/dynamicemb/replica_sync.py#L257) 选 key 前检查排空并跨组传播失败。[流水线测试](../corelib/dynamicemb/test/unit_tests/test_two_d_sparse.py#L404)核对失败时阈值不变，完成反向后重试成功 |
| 本地 reference 回退绕过禁淘汰 | `957f54bf` 删除该回退。[storage](../corelib/dynamicemb/src/table_operation/placement/storage/storage_key_placement.cu#L325) 在 cache 安置前检查未安置数。[冲突回归](../corelib/dynamicemb/test/unit_tests/test_prefetch_placement_contract.py#L146)覆盖混合批、全 cache hit 和扩容后仍冲突 |
| 纯 DDR 通过 2D HBM 校验 | `90e00824` 按 [buffers.on_device](../corelib/dynamicemb/dynamicemb/replica_sync.py#L71) 判断实际分配位置。[构造测试](../corelib/dynamicemb/test/unit_tests/test_two_d_sparse.py#L564)允许纯 HBM，拒绝纯 DDR 和带 cache 的表 |
| unpooled 与权重 | `90e00824` 明确 [unpooled=True 时忽略 pooling_weights](../corelib/dynamicemb/dynamicemb/batched_dynamicemb_tables.py#L1311)，由请求侧负责加权。[回归](../corelib/dynamicemb/test/unit_tests/test_weighted_pooled_embedding_v2.py#L300)覆盖重复 key、反向和下一次加权 SUM |
| HBM-direct 与跨批 rehash | `d7034d98` 恢复上游路径，满桶插入失败仍待单独处理，见 A1 和 5.4。[跨批 rehash 测试](../corelib/dynamicemb/test/unit_tests/test_no_grad_slot_lifetime.py#L216)已覆盖输出和 pin 释放 |
| 保留 key | 已关闭。调用方按 [A2](#reserved-keys) 排除保留值，沿用现有实现 |

**12 月 26 日复验**　EOS H100 上 17 项定向单卡测试通过，覆盖禁淘汰、独占访问、unpooled 和跨批 rehash。双卡 storage、双卡 pipeline、四卡交错分片 Adam pipeline 均通过。A2 是独立诊断，未计入通过数。本轮未重测性能。

## 4. 发布前的性能和回退检查

历史数据中的 reference、reserve 和默认配置仅描述各自版本。若要比较后端切换的影响，使用删除前的独立代码版本。比较当前默认行为时记录上游和本分支的准确提交、`RowMapping.AUTO` 的实际取值及传输方式，另测固定表显式 `INDIRECT` 的时间与显存开销。

同节点、同批输入、相同初始状态下轮换运行。首先固定相同传输开关比较索引，再单独评估独立 refill、后台写回及 CPU 读。SGD 和 Adam 各测按需、预取深度 1 和 5，分别报冷启动、稳态、高淘汰。保留现有 TestCaching 对照，补真实 HSTU dense 和多 GPU 资源竞争。

记录实际后端、吞吐、单步 P50/P95、CPU 等待、GPU 时间线、kernel 数、D2H 次数、峰值 HBM、pinned memory 与 CPU 核占用。计时覆盖最后一次 backward、写回和 drain。重复测量同一版本建立波动范围，持续超出波动的退化要定位到具体阶段。

**回退边界**　纯重构可逐提交撤回。跨版本对照使用新实例。发生部分写入并封锁的实例从有效 checkpoint 重建，不在原表上重放失败批次。每阶段将实际通过的用例、未覆盖组合和测量配置另记入验证报告。

### Python 模块重构的回归对照

对照版本为 `3cb1a762`。EOS H100 使用同一份 CUDA 扩展，4 张表各 524,288 行，维度 128，batch size 32,768，cache 比例 15%。LRU 训练固定 CPU 核心，在同一进程、同一张表上交替使用两版 prefetch 与 forward 实现。每组 16 对，每次 80 批，表中报告逐对耗时差的中位数，正数表示重构后耗时增加。

| 优化器 | 按需 forward | prefetch 深度 5 |
|---|---:|---:|
| SGD | +1.02 µs / 批 | +2.45 µs / 批 |
| Adam | +3.90 µs / 批 | +6.70 µs / 批 |

独立进程对照波动更大，LRU 首轮最大差异为 +3.0%，固定 CPU 核心并反转顺序后最大为 +1.29%。LFU 加频次准入的独立进程对照差异在 ±0.7% 内。

稳态各采样 10 批，双流与 PDL 模式的提前 gather 每批都与 exchange 有重叠。双流使用不同 CUDA stream，PDL 使用同一条 stream。PDL 的 kernel 时间包括依赖等待，重叠时长不能直接当成节省的时间。显式 prefetch 深度 5 的路径没有提前 gather。三种调度下，前后两版各自的 kernel、拷贝和同步调用次数一致。

### 按需 forward 的提前 gather 对照

2026-12-26，EOS H100，`07e74bea` → 本次重构。相同模型、输入和 CUDA 扩展，轮换两版 Python forward 与 prefetch。扩展允许省略 reverse map，旧路径仍传原来的参数。使用 TestCaching 的 10 表、D=128、每步 1,048,570 个输入、cache footprint 比例 0.8、固定 SLOT 行映射。SUM 将同一批输入按表分组，每袋约 8 个 key，保留尾部。每组配置各占一张 GPU，并行运行。

清空表后跑 100 批作为增长期，再重放同一批次测稳态。每个版本各跑四轮，取去除首步后的轮均值中位数。CUDA event 计时以毫秒为单位，训练包含 forward 和 backward，每步同步，区间外 drain。变化为训练耗时的相对变化。结果用于比较表级操作，不含 dense、显式流水线或训练框架开销。

| 优化器 | 调度 | 输出 | 增长期 forward | 增长期训练 | 变化 | 稳态 forward | 稳态训练 | 变化 |
|---|---|---|---|---:|---:|---|---:|---:|
| SGD | 双流 | sequence | 2.944 → 2.921 | 3.640 → 3.618 | -0.6% | 6.246 → 6.348 | 6.924 → 7.026 | +1.5% |
| SGD | 双流 | SUM | 2.699 → 2.898 | 3.302 → 3.506 | +6.2% | 6.409 → 6.291 | 7.012 → 6.895 | -1.7% |
| SGD | 双流 + PDL | sequence | 3.083 → 3.040 | 3.772 → 3.730 | -1.1% | 6.297 → 6.325 | 6.974 → 7.002 | +0.4% |
| SGD | 双流 + PDL | SUM | 2.837 → 2.932 | 3.443 → 3.538 | +2.8% | 6.356 → 6.319 | 6.961 → 6.924 | -0.5% |
| Adam | 双流 | sequence | 4.473 → 4.419 | 5.461 → 5.408 | -1.0% | 12.162 → 12.162 | 13.153 → 13.152 | 0.0% |
| Adam | 双流 | SUM | 3.984 → 4.285 | 4.902 → 5.203 | +6.1% | 12.321 → 12.176 | 13.238 → 13.093 | -1.1% |
| Adam | 双流 + PDL | sequence | 4.354 → 4.318 | 5.343 → 5.308 | -0.6% | 12.153 → 12.151 | 13.145 → 13.143 | 0.0% |
| Adam | 双流 + PDL | SUM | 3.989 → 4.182 | 4.909 → 5.101 | +3.9% | 12.228 → 12.173 | 13.148 → 13.091 | -0.4% |

SUM 的收益集中在稳态。增长期第 11～50 步，双流的 SGD forward 从 1.741 增至 1.916 ms，Adam 从 1.890 增至 2.177 ms。新路径在 fresh 初始化前分配 unique 缓冲区，并在有回填时分两次扫描槽位。回填较少时，可用来重叠这些工作的时间也少。这里没有单独计时各项开销。

按 PyTorch 相对阶段起点的峰值已分配显存统计，SUM 增长期 SGD 多用 113～120 MiB，Adam 多用 219～225 MiB。稳态 SGD 持平，Adam 多用约 142 MiB。sequence 两阶段峰值持平。后续可单独验证只在回填量足够时提前收集 unique 行，本次未引入经验阈值。

**正确性复验**　14 组定向回归共 1,013 次通过，含普通模式和确定性模式的重复用例。双卡 `test_hier_pooling.py` 通过。对 P2 的 fresh 初始化注入延迟，`07e74bea` 两次均在首对批次观察到 768 行不同，当前实现两次均逐元素一致。

完整 `test_batched_dynamic_embedding_tables_v2.py` 在 EOS 复测共 468 项，464 通过、4 跳过、0 失败。跳过的配置均为 HybridStorage 不支持的 `NO_EVICTION`。此前两版在 `test_forward_train_eval` 中均有 64 项触发 generic 路径的未完成反向检查。该测试只验证输出，给它加上 `@torch.no_grad()` 后，160 个配置全部通过。生产代码的生命周期检查保持不变。

<a id="implementation-review"></a>

## 5. 实施前评审存档

> 以下保留实施前的建议。带行号的源码链接固定到 rebase 后的对应提交 `d1046116`，CUDA placement 模块链接指向现有目录。当前结论见[评审处理结果](#review-results)。

**建议保留单入口、两个索引后端和共享搬运的方向。阶段 A 可以开始，本地 inclusive 在阶段 B、D 和 F 各有一项需要先定下来的正确性约束。** 另有一项 HBM-direct 输出漏写问题，建议在 D 阶段迁移前单独修复，见 5.4。以下均为评审建议，未改变前文的实施范围或默认行为。

本次以 `efca914f` 为准。[批次接管与首错](https://github.com/jiashuy/recsys-examples/blob/d10461169f5cfa1a6efd409af614cd4ec25186e5/corelib/dynamicemb/dynamicemb/state/table_execution.py#L39)、[按批等待和无梯度释放](https://github.com/jiashuy/recsys-examples/blob/d10461169f5cfa1a6efd409af614cd4ec25186e5/corelib/dynamicemb/dynamicemb/batched_dynamicemb_tables.py#L1405)、[有序回填](https://github.com/jiashuy/recsys-examples/blob/d10461169f5cfa1a6efd409af614cd4ec25186e5/corelib/dynamicemb/dynamicemb/state/table_access.py#L132)已经存在。迁移时保留这三处责任和[已有验证](table_execution_validation.md)，避免再引入一套计数、事件或失败状态。

### 5.1 三个需要先决定的问题

#### P1 · B 阶段要在 cache 发布前处理 NO_EVICTION 冲突

第 99、107 行的同桶用例和局部重试方向合理，但需要说明谁发现失败、何时重试，以及如何保留第一次准入结果。现有 [storage 算子](../corelib/dynamicemb/src/table_operation/placement/storage/storage_key_placement.cu)在一次调用中完成探测、替换、恢复分数及更新 counter。Python 拿到结果时，替换可能已经发生。[Full 计数回读](../corelib/dynamicemb/src/table_operation/placement/cache/cache_key_placement.cu)又晚于 cache 查找与安置。关闭 retain 时，返回的失败数为 0 也不能证明全部安置成功。

- 由 storage 写入策略在替换前禁止淘汰。区分“已经准入但尚未安置”和“被拒绝准入”。若在主机上决定扩容，明确如何在 cache 发布前得到待处理集合，并单列这条路径的同步成本。普通可淘汰表保持原回读次数。
- 重试只消费未安置位置及已算好的插入分数。禁止重跑准入、概率抽样或命中更新。先恢复旧 map 的临时分数，再重建 map 和布局。重试应有上限，持续冲突时由现有 `submission()` 保存首错。
- [reference 的 storage.insert](https://github.com/jiashuy/recsys-examples/blob/d10461169f5cfa1a6efd409af614cd4ec25186e5/corelib/dynamicemb/dynamicemb/state/key_index_ops.py#L147)目前直接写值，未向上层返回待重试位置。要覆盖新 key 插入和全 cache hit 时的 [backfill](https://github.com/jiashuy/recsys-examples/blob/d10461169f5cfa1a6efd409af614cd4ec25186e5/corelib/dynamicemb/dynamicemb/lookup/inclusive_cache_path.py#L369)。两个后端共用禁止淘汰规则，各自保留提交时机。
- 验收增加一个扩容后仍同桶的输入，以及一次包含 hit、成功插入和冲突的混合批。核对原 key、row、score、counter、pin 和重载结果，分别运行 retain 开关。现有 129 个 key 的单独末批无法发现同批成功项被重复处理。

#### P1 · D 阶段先统一有效读行的定义，再共用 ExchangeExecutor

第 82–86、131 行只约定了负源行跳过读取。[placement](../corelib/dynamicemb/src/table_operation/placement/compact/worklists.cuh)从搬运列表排除了拒绝项。[reference](https://github.com/jiashuy/recsys-examples/blob/d10461169f5cfa1a6efd409af614cd4ec25186e5/corelib/dynamicemb/dynamicemb/lookup/inclusive_cache_path.py#L558)保留所有 cache miss，拒绝项的目标 slot 为 −1。当前 [submit](https://github.com/jiashuy/recsys-examples/blob/d10461169f5cfa1a6efd409af614cd4ec25186e5/corelib/dynamicemb/dynamicemb/state/exchange.py#L64) 用 `rows.numel() - num_fresh` 计算 CPU 读取长度，只适用于前一种列表。

| 同批有一条 backing 命中、一条 fresh、一条拒绝 | read_rows | 目标 slots | 推算读取数 | 有效读取数 |
|---|---|---|---:|---:|
| placement | [5, −1] | [3, 4] | 1 | 1 |
| reference 直接套用现有 submit | [5, −1, −1] | [3, 4, −1] | 2 | 1 |

提取当前 `submit`，用模拟 reader 和静态长度筛选执行上述输入。第二行得到选择下标 `[0, -1]`，填充下标进入了 `index_select`。这是计划直接复用接口时的风险。当前 reference 调用的是 [sequence_exchange](https://github.com/jiashuy/recsys-examples/blob/d10461169f5cfa1a6efd409af614cd4ec25186e5/corelib/dynamicemb/dynamicemb/lookup/inclusive_cache_path.py#L565)，没有走这段 CPU 筛选。

**建议** 由后端适配器利用已有计数给出准确的 `num_reads`，并保证它等于源行和目标 slot 均有效的条目数。拒绝位置单独交给 forward。若继续保留占位行，CPU 筛选按有效条目数执行，不能依赖 fresh 数判断是否需要筛选。GPU 路径可保留占位行，避免为统一数据形状引入额外 compact 或 D2H。D 阶段先保留 reference 的原有传输选择，启用新的 CPU 读或后台写回另行验证。

**验收** 扩展[已有 CPU 回填测试](https://github.com/jiashuy/recsys-examples/blob/d10461169f5cfa1a6efd409af614cd4ec25186e5/corelib/dynamicemb/test/unit_tests/test_cache_refused_insert.py#L424)，覆盖混合三类、拒绝但无 fresh、全拒绝、零读但仍需 backfill。验证 reader 实收行数、拒绝位置、输出映射和 pin。无搬运时仍要发布本批 ready。

#### P1 · F 阶段切换默认前明确两个后端允许的淘汰差异

第 56–61、102 行允许同分时选择不同 victim。还存在分数不相同的情况。设同一满桶中 A 和 B 的分数最低，本批命中 A 并将其分数设为 1，B 为 2，同时插入高分新 key C。[reference](https://github.com/jiashuy/recsys-examples/blob/d10461169f5cfa1a6efd409af614cd4ec25186e5/corelib/dynamicemb/test/unit_tests/test_storage_eviction_under_cache.py#L88)允许在读完 A 后复用其 backing 行。[placement](../corelib/dynamicemb/src/table_operation/placement/storage/probe.cuh)保护本批命中行，替换时会跳过 A。即使当前输出相同，后续 backing 成员、retained keys 和 checkpoint 仍可能不同。

**建议** 先决定默认切换是否必须保持相同的 victim 候选集合。若必须，先对齐保护规则。若允许不同，注明每个策略可淘汰哪些 key、哪些值只保证当前批可见，以及切换时是否允许沿用旧表。显式区分“仅 cache 驻留”和“已恢复 backing 成员关系”。当前[本地 flush](https://github.com/jiashuy/recsys-examples/blob/d10461169f5cfa1a6efd409af614cd4ec25186e5/corelib/dynamicemb/dynamicemb/key_value_table.py#L2020)不会重新插入已离开 storage 的 key，[reset](https://github.com/jiashuy/recsys-examples/blob/d10461169f5cfa1a6efd409af614cd4ec25186e5/corelib/dynamicemb/dynamicemb/batched_dynamicemb_tables.py#L1190)随后会清空 cache。不能把仅 cache 驻留的临时值当成可恢复的快照。

**验收** 用固定的逐 key 分数消除同分和计时噪声，在两条路径分别核对当前输出、backing 成员、连续两次 pop、flush、reset、重载和下一次访问。单独覆盖 cache hit 后重新准入成功与失败。

### 5.2 SOLID 与模块边界

| 原则 | 判断 | 建议落实方式 |
|---|---|---|
| S 单一职责 | 方向合理，入口职责仍偏多 | `lookup/prefetch.py` 负责串联步骤。去重与分数归约保留为可独立调用的纯粹数据处理函数，供 eval 和 shard 复用。扩容决策留在 `state/expansion.py`，准入器管理 counter，索引后端负责提交索引与 pin |
| O 开闭原则 | 准入扩展点合理，选路仍可能散落 | 建表能力与当批许可分开。一次选择返回后端、refill、提前 gather 和回退原因。入口消费结果，后端不重读环境变量。添加自定义 initializer 时只改变初始化策略，避免同时改选择器和搬运层 |
| L 里氏替换 | 尚未满足默认互换条件 | 将两个后端视为可替换策略，明确共同保证的输出、拒绝位置、pin 次数、错误和持久化行为。5.1 的有效读行与非同分淘汰分别检验内部接口和外部可观察结果 |
| I 接口隔离 | 命名结果是进步，需要按使用方拆分 | 索引结果留存提交所需的信息。搬运计划仅传读写行、目标槽、快照输入与可选初始化、gather 任务。forward 只接收长期需要的 `PrefetchState`。所有权不同的临时工作区不随批次排队 |
| D 依赖倒置 | 当前最明显的耦合点在搬运层 | [ExchangeExecutor.submit](https://github.com/jiashuy/recsys-examples/blob/d10461169f5cfa1a6efd409af614cd4ec25186e5/corelib/dynamicemb/dynamicemb/state/exchange.py#L48)读取 `storage._state.buffers`，又通过 `transfer(..., exchange=...)` 回调 [storage](https://github.com/jiashuy/recsys-examples/blob/d10461169f5cfa1a6efd409af614cd4ec25186e5/corelib/dynamicemb/dynamicemb/key_value_table.py#L1932)。建议由持有 gate 的后端先解析写回目的行，执行器接收 buffer 和已解析的传输描述。保留项与 PS 下沉由 storage 解释，执行器无需知道 key map 和准入器 |

**建议的最小接口**保留两个后端各自的执行顺序。用普通函数和少量命名数据结构表达交接即可。避免为了共用流程引入按阶段继承的基类或逐 key 的 Python 对象。

| 交接位置 | 谁负责 | 交给下游的内容 |
|---|---|---|
| 选路 → gate | 唯一的选择函数 | 不含 GPU 指针的当批决策。顶层据此选流，本地入口直接使用同一结果。直接测试入口也走该函数 |
| gate → 后端 | prefetch 编排层 | 扩容后的最新视图、unique 输入和许可。固定组与有 rows 的组共用行寻址规则，cache overflow 仍由 cache 解释 |
| 后端 → 搬运 | 索引后端与 storage | 明确读写地址空间、有效读数、victim slot 与写回目标。快照只采一次。若拆分目的行解析和快照，保留原发射顺序或单独测量顺序变化 |
| 搬运 → 后端 | ExchangeExecutor | 明确哪些读已排在后续插入之前、哪些写仍由 buffer 的 Future 跟踪。reference 再执行延迟插入、backfill 和补 pin。placement 不重复 pin |
| 后端 → 消费者 | 批次编排层与现有 gate | 仅发布本批消费状态。gate 负责 ready，buffer 负责资源寿命和写回错误，TableRuntime 记录首错并参与 drain |

### 5.3 迁移顺序与模块化验收

1. **A 阶段先记录现状。** 新选择函数在 D 阶段才出现。A 先对现有调用做参数化路径观测，D 再将同一组期望用于新选择函数。区分请求的后端、实际后端和实际搬运方式。
2. **B 阶段拆开验收上游合并、禁止淘汰和分布式维护。** [模型目录准备](https://github.com/jiashuy/recsys-examples/blob/d10461169f5cfa1a6efd409af614cd4ec25186e5/corelib/dynamicemb/dynamicemb/dump_load.py#L187)之外，[表级目录创建](https://github.com/jiashuy/recsys-examples/blob/d10461169f5cfa1a6efd409af614cd4ec25186e5/corelib/dynamicemb/dynamicemb/batched_dynamicemb_tables.py#L1994)也在分片 barrier 前。覆盖第二张表单 rank 失败、非写入副本和空 rank。列出父组、写入组、分片组各自的 collective 顺序，避免非写入副本在父组等待时写入方提前退出。
3. **C 阶段固定行寻址接口。** [现有 row 函数](../corelib/dynamicemb/src/table_operation/placement/views.cuh)接收表内 slot，而 [victim 路径](../corelib/dynamicemb/src/table_operation/placement/storage/eviction.cuh)持有 flat slot。命名区分两种输入，只在一处减表偏移。测试第二张表和固定、可增长混合组，检查索引、实际路径和 allocator 分配。
4. **D 阶段先移共享依赖，再移分派，最后改传输接口。** 源码依赖扫描还发现 [NINE 的 _bool_item](https://github.com/jiashuy/recsys-examples/blob/d10461169f5cfa1a6efd409af614cd4ec25186e5/corelib/dynamicemb/dynamicemb/lookup/nine_cache_path.py#L21)、[外部路径的 _admit_new_cache_keys](https://github.com/jiashuy/recsys-examples/blob/d10461169f5cfa1a6efd409af614cd4ec25186e5/corelib/dynamicemb/dynamicemb/batched_dynamicemb_function.py#L682)、[eval 复用的 segmented_unique](https://github.com/jiashuy/recsys-examples/blob/d10461169f5cfa1a6efd409af614cd4ec25186e5/corelib/dynamicemb/dynamicemb/batched_dynamicemb_function.py#L1318) 和 [_padded_buffer_view](https://github.com/jiashuy/recsys-examples/blob/d10461169f5cfa1a6efd409af614cd4ec25186e5/corelib/dynamicemb/dynamicemb/batched_dynamicemb_function.py#L1562)。给这些 helper 指定归属，并在 E 删除 staged 路径前为 `_load_storage_values` 安排过渡位置。测试独立 import，再静态检查函数内部的反向 import。要求 lookup 不导入 autograd，state 不导入索引后端，两个本地后端互不导入。
5. **E 阶段隔离实验入口前先明确访问许可。** [readonly_keys](https://github.com/jiashuy/recsys-examples/blob/d10461169f5cfa1a6efd409af614cd4ec25186e5/corelib/dynamicemb/src/table_operation/lookup.cu#L481)目前可由环境变量与 Const 选择。Const 无法证明其他流没有写者。缺少排除写者的许可时回退，并测试无 gate、自定义 guard 和并发 erase。删除旧绑定和改变拒绝后的写入行为分别提交。
6. **F 阶段区分已有能力和新增能力。** [现有 placement 选择](https://github.com/jiashuy/recsys-examples/blob/d10461169f5cfa1a6efd409af614cd4ec25186e5/corelib/dynamicemb/dynamicemb/lookup/inclusive_placement.py#L42)没有要求 NormalInitializer，[原地初始化条件](https://github.com/jiashuy/recsys-examples/blob/d10461169f5cfa1a6efd409af614cd4ec25186e5/corelib/dynamicemb/dynamicemb/lookup/inclusive_placement.py#L143)才有此限制。自定义 initializer 先做保留能力回归。自定义准入则按[公开 admit 契约](https://github.com/jiashuy/recsys-examples/blob/d10461169f5cfa1a6efd409af614cd4ec25186e5/corelib/dynamicemb/dynamicemb/types.py#L604)验证只回调真实 miss 一次、累计频率写回及子类重写生效，避免新增必选抽象方法。

**性能验收补充** 在第 4 节基础上加入小批全命中、含拒绝的混合批、无读取但有 backfill 和持续同桶冲突。分别记录选路耗时、有效搬运行数、额外分配、同步和 D2H。保留项继续利用[按表 pop 去重](https://github.com/jiashuy/recsys-examples/blob/d10461169f5cfa1a6efd409af614cd4ec25186e5/corelib/dynamicemb/dynamicemb/state/evicted_items.py#L73)，避免把去重移到每批热路径。已有 EOS 数据覆盖的是前一轮调度改造，不能据此判断本计划的收益。

### 5.4 HBM-direct 的输出与跨批 rehash

#### P1 · 已准入的 key 插入失败后，forward 可能返回未写入的值

**触发条件** HBM-direct 的一个桶已满，原有 key 都被 pin，同桶新 key 通过准入或没有准入器。此时即使别的桶有空位，[淘汰扫描](https://github.com/jiashuy/recsys-examples/blob/d10461169f5cfa1a6efd409af614cd4ec25186e5/corelib/dynamicemb/src/table_operation/types.cuh#L440)也找不到可用位置。插入返回 [Busy](https://github.com/jiashuy/recsys-examples/blob/d10461169f5cfa1a6efd409af614cd4ec25186e5/corelib/dynamicemb/src/table_operation/kernels.cuh#L382)，[slot 为 −1](https://github.com/jiashuy/recsys-examples/blob/d10461169f5cfa1a6efd409af614cd4ec25186e5/corelib/dynamicemb/src/table_operation/kernels.cuh#L481)，[row 也保留 −1](https://github.com/jiashuy/recsys-examples/blob/d10461169f5cfa1a6efd409af614cd4ec25186e5/corelib/dynamicemb/src/table_operation/table_rows.cu#L36)。

[HBM 预取](https://github.com/jiashuy/recsys-examples/blob/d10461169f5cfa1a6efd409af614cd4ec25186e5/corelib/dynamicemb/dynamicemb/batched_dynamicemb_function.py#L937)已初始化临时值，但[写表](https://github.com/jiashuy/recsys-examples/blob/d10461169f5cfa1a6efd409af614cd4ec25186e5/corelib/dynamicemb/src/dynamic_emb_op.cu#L608)跳过负行，预取仍把负行号交给 forward。该位置不在准入器的拒绝列表里。[直读](https://github.com/jiashuy/recsys-examples/blob/d10461169f5cfa1a6efd409af614cd4ec25186e5/corelib/dynamicemb/src/dynamic_emb_op.cu#L485)会留下调用方的旧值或未初始化的输出。走 [padded 路径](https://github.com/jiashuy/recsys-examples/blob/d10461169f5cfa1a6efd409af614cd4ec25186e5/corelib/dynamicemb/dynamicemb/state/mixed_dim_buffers.py#L403)时同一加载算子也会跳过该行，后续 gather 或 pooling 可能使用未初始化的值。仅关闭直读无法修复。

**正常拒绝已覆盖。** [forward](https://github.com/jiashuy/recsys-examples/blob/d10461169f5cfa1a6efd409af614cd4ec25186e5/corelib/dynamicemb/dynamicemb/batched_dynamicemb_function.py#L1578)要求 `non_admitted_positions is None` 才能直读。有拒绝位置时会构造 `unique_embs`，用专用初始化器或默认初始化器补齐拒绝行。显式传入 `sequence_output` 也保留这一步。不要把插入失败并入拒绝列表，否则会掩盖已准入 key 缺少持久化行和更新目标的问题。

**建议与验收** 在 HBM-direct 后端发布批次前检查安置结果。无法安全重试时明确报错，由现有 `submission()` 记录首错。评估失败检测的同步成本，避免在 forward 再扫描一次。固定容量、关闭 cache，先填满一个桶，再在同一批命中整桶并请求同桶新 key 两次。用哨兵值预填 `sequence_output`，验证失败可见，不能静默返回。另测 dtype 转换、pooling 和真正拒绝准入的对照组，后者应在重复位置得到约定初始化值。

#### 跨批 rehash 保留释放 pin 时的重查，补 forward 数值断言

当前未发现旧 slot 导致 forward 读错值。[可增长的 storage](https://github.com/jiashuy/recsys-examples/blob/d10461169f5cfa1a6efd409af614cd4ec25186e5/corelib/dynamicemb/dynamicemb/key_value_table.py#L316)保留独立的 value row。[扩容](https://github.com/jiashuy/recsys-examples/blob/d10461169f5cfa1a6efd409af614cd4ec25186e5/corelib/dynamicemb/dynamicemb/state/expansion.py#L162)沿用原 row，把引用计数迁到新 slot。forward 的 [padded 加载](https://github.com/jiashuy/recsys-examples/blob/d10461169f5cfa1a6efd409af614cd4ec25186e5/corelib/dynamicemb/dynamicemb/batched_dynamicemb_function.py#L1586)和[直读](https://github.com/jiashuy/recsys-examples/blob/d10461169f5cfa1a6efd409af614cd4ec25186e5/corelib/dynamicemb/dynamicemb/batched_dynamicemb_function.py#L1661)都按 row 取值。cache 自身不 rehash。

[`refresh_slots_after_rehash`](https://github.com/jiashuy/recsys-examples/blob/d10461169f5cfa1a6efd409af614cd4ec25186e5/corelib/dynamicemb/dynamicemb/batched_dynamicemb_function.py#L281)只更新 slot 和代次。forward 之后、backward 之前仍可能再次扩容，应保留[同一表访问保护内的重查与减计数](https://github.com/jiashuy/recsys-examples/blob/d10461169f5cfa1a6efd409af614cd4ec25186e5/corelib/dynamicemb/dynamicemb/batched_dynamicemb_function.py#L1497)。若以后允许 rehash 移动 value row，需在读取前重新解析行号或禁止有在途批次时搬行，单独提前刷新 slot 也无法解决。

**验收** 扩展[现有跨批测试](https://github.com/jiashuy/recsys-examples/blob/d10461169f5cfa1a6efd409af614cd4ec25186e5/corelib/dynamicemb/test/unit_tests/test_no_grad_slot_lifetime.py#L213)，用逐 key 可区分的已知值，按“预取 A → 预取 B 触发扩容 → forward A”执行。确认至少一个 A 的 slot 改变、row 保持，逐项核对 sequence 和 pooled 输出。再覆盖 forward 与 backward 之间扩容，检查更新目标和最终 pin 计数。

**本轮验证范围** 静态对照当前分支、指定上游提交、现有测试及历史报告，检查 Python 导入和函数依赖，隔离模拟 `submit` 的长度计算与筛选。提取当前 HBM 预取、forward 和重查函数，以模拟的插入与行读写验证分支。注入 Busy 后两个重复输出位置均保留哨兵，正常拒绝时均得到初始化值，只变更 slot 时刷新前后输出一致。未构建扩展或运行真实 CUDA、分布式测试和性能实验。
