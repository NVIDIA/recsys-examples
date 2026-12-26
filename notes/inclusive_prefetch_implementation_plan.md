# DynamicEmb inclusive prefetch 实施计划

2026-12-23 · HBM-direct 插入失败检查留待单独处理，符合条件的本地 inclusive 训练默认走 placement · 基线 `efca914f`，上游 `b0345f96`

[第 5 节](#implementation-review)保留评审原文。以下决策取代[早期评审](inclusive_prefetch_production_review.md)中改造 reference 和整批重试的建议。沿用既有 [TableExecution](table_execution_design.md)，不新增调度器。

- **冻结 reference**。保留旧入口、算法、提交时机和搬运实现，用作对照及未覆盖配置的兼容路径。新功能集中在 placement。无准入器也默认尝试 placement。显式选择 separate、指定旧 cache 淘汰实现、非独占、确定性模式、强制加锁、双 score 及不支持的准入器保留原路径。旧路径的淘汰行为不在本轮修改范围。
- **本批 key 受保护**。placement 保护命中和已成功安置的行。允许与 reference 有不同的 victim，即使分数不同。分别检查成员、保留项和快照。仅 cache 驻留不能保证 flush 后写入 backing，更不能保证 reset 或重载后恢复。
- **禁止淘汰**。prefetch 在索引操作前按表扩容。全表负载不能证明单桶有空位。placement 在禁止淘汰时跳过 victim 替换，在 cache 安置前检查已准入但无行的输入，明确失败并封锁实例。先不做局部重试。普通可淘汰表不增加回读。reference 的既有风险单列，不能据此宣称所有旧路径都已安全。
- **实施顺序**。A 对照 → B1 上游对齐 → B2 禁止淘汰 → B3 分布式维护 → C 行寻址 → D1 依赖 → D2 路由 → D3 传输 → E 隔离实验 → F 验证覆盖。保留现有公开 API 和文件格式。删除绑定、改变 checkpoint 发布方式各自评审。

[EOS 验证记录](inclusive_prefetch_validation.md)列出实际覆盖、未解决问题和性能数据。固定表的两种寻址都能运行 placement。默认沿用上游规则，对 host backing 可显式选择 `value_row_mapping=RowMapping.INDIRECT`。

## 1. 一批数据如何执行

```text
BatchedDynamicEmbeddingTablesV2._prefetch
  └─ dynamicemb_prefetch
      ├─ 验证输入，确定索引后端和是否允许独立 refill
      ├─ segmented_unique，汇总频率和逐 key score
      └─ TableExecution.submission + TableAccessGate
          ├─ 扩容，绑定当前 key map 和行视图
          ├─ prefetch_inclusive_cache_path
          │   ├─ reference 或 placement 产生本批工作列表
          │   ├─ 后端保存 victim 并解析写回行，placement 交给 ExchangeExecutor 排序发射
          │   └─ 完成本后端剩余的插入、pin 和统计
          └─ 发布本批 placement_ready
  └─ PrefetchState 入队 → forward 等待本批 → backward 更新并释放 pin
```

上图只展开本地 inclusive。无梯度路径沿用现有 pin 释放规则。外部 PS、NINE、HBM-direct、generic 保留各自的执行顺序。

### 一次选路，分步选择优化

在本地 inclusive 的调用处一次确定后端、独立 refill 许可、提前 gather 许可和回退原因。保持原有尺寸收集时序，扩容后绑定最新视图。直接测试入口和生产入口采用同一判断。只允许在变更表之前选择回退。已有表访问保护、批次 ready、跨流 tensor 寿命和后台写回等待保持原有职责。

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

### 两条实现必须保留的顺序

| 时间点 | Reference | Placement |
|---|---|---|
| 查表与准入 | 保存命中源行，收集 storage miss，按需调用 Python 准入 | 保护本批命中行和已占用行，处理满桶替换，恢复 score |
| 覆盖 cache 之前 | 旧 slot 仍持有 victim 的值 | 新 key 可已发布，slot 仍持有旧值 |
| 传输 | 保存 victim，完成依赖旧 backing 行的读取，再允许复用这些行 | 保存 victim 后，回填和 fresh 初始化可写各自互斥的目标 |
| 收尾 | 保留延迟 storage insert 和 backfill，补新 slot 的 pin | 已 pin 的 slot 不重复 pin。fresh 与重新准入值可只保留在 cache，淘汰或 flush 时处理 |

特别覆盖全 cache hit 且有 storage miss 的批次。即使 exchange 读列表为空，准入、backfill 和统计仍需执行。Reference 先沿用同一 stream 保证延迟插入顺序，后续若启用跨流，必须显式建立读完成依赖。

## 2. 模块边界

| 模块 | 实施边界 |
|---|---|
| lookup | placement 独立于 autograd 和 reference 的具体实现。抽取通用初始化、布局和输入预处理。冻结旧路径时保留其原有导入所需的兼容符号 |
| state | expansion 管理表容量，key_index_ops 解析行，storage 解释写回目标与保留项。保留两种行寻址，严格区分 flat slot、表内 slot、value row |
| ExchangeExecutor | 只处理 buffer、行、快照、初始化和 gather。只采一次 victim 快照。保持快照和目的行解析的发射顺序 |
| 调用方 | placement 适配器给出准确的有效读取数。若源行和目标 slot 任一无效则跳过。CPU 读按有效数筛选，GPU 可保留占位行。reference 不接入新 submit |
| PrefetchState | 只保留消费者所需的输出、行号、pin 及完成信息。索引临时工作区不入队 |

## 3. 分阶段提交与验收

每一项单独评审。功能修复与对应回归一起提交。勾选表示已完成该项实现及针对性验证，完整发布条件另见第 4 节。

### A. 建立可复现的对照

- [x] 在 [test_prefetch_placement_contract.py](../corelib/dynamicemb/test/unit_tests/test_prefetch_placement_contract.py) 与 [test_storage_eviction_under_cache.py](../corelib/dynamicemb/test/unit_tests/test_storage_eviction_under_cache.py) 补齐第 1 节六种组合，尤其是全 hit 重新准入、被拒后再次准入、替换失败后仅有 cache 行。使用可预测初始化值和非零 Adam 状态，检查更新、淘汰、flush、reset 和重载。
- [ ] 已对关键路径做参数化观测。后续补齐所有组合的 native 选路追踪。记录实际执行的 native op 和传输方式，避免强制 reserve 的测试悄悄覆盖了 reference。覆盖空批、无准入、频率、概率、自定义、双 score、确定性、非独占和两种寻址。
- [x] 在独立冲突测试和 EOS 对照脚本中使用真实哈希选出同桶 129 个 key，桶宽 128，全表至少 8 桶。分批插入且最后一批只有第 129 个 key。在上游、当前默认和 reserve 上分别检查 index、导出和重载。记录实际是否扩容及发生替换的位置。
- [x] 在分布式测试中分别构造无本地表、无 collection、单 rank 目录失败和全组无表。设定进程组超时并检查所有参与 rank 结果。将新增文件接入 `test/unit_test.sh` 对应分组。

**通过条件**　可区分实现的已有差异和回归。无淘汰表按 key 检查全量保留，允许淘汰的表在同分情况下按合法 victim 集合和成员一致性检查。原始 storage 行可能落后于 cache，比较完整值前先走正常维护流程。

### A1. HBM-direct 插入失败

- [ ] 本次 PR 保留上游 HBM-direct 实现。后续单独处理已准入项插入后没有有效行的情况，在发布批次前报错。保留普通拒绝的 lazy 初始化。测试重复位置哨兵、转换 dtype、pooling、retain 开关、跨批 rehash 后输出和 pin 释放。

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

- [x] 绑定层拒绝只传入部分行分配器参数。完成所有访问点适配后，才放宽 `supports_placement` 对 `use_rows_` 的限制。cache 的 overflow、pin 与 storage 行仍按各自布局计算。
- [x] 以两张以上表验证非零表偏移、跨表相同 key、混合容量组、erase 后复用、满桶替换、多批跨 rehash。检查固定表实际命中 placement，且没有分配备用 rows 数组。复测 SGD 和 Adam 完整行。

### D1–D3. 在新路径上分离职责

- [x] D1 先移共享 helper，检查导入依赖和旧入口。兼容层不改变 reference 的控制流。
- [x] D2 统一新路径选路。显式预取不提前 gather，所有批次都发布 ready。原地初始化的限制只影响初始化阶段。
- [x] D3 传输层不持有 storage 或准入器。由 gate 内的调用者解析写回目的地。保留普通流和独立 refill 的依赖，验证混合拒绝、无读取、仅 backfill、后台失败和跨批写回。

### E. 隔离实验

- [x] readonly_keys 需要独占读写许可。缺少许可时禁用。保留 reference 依赖和测试绑定，清理时不得降低覆盖。

### F. 验证替换条件

- [x] 自定义 initializer 继续使用 padded 路径。保留自定义 admit 的真实 miss、累计频率和子类契约。双 score、PS 等未覆盖场景保持原有入口。
- [x] 用固定分数验证两个后端各自的 victim 语义，核对连续 pop、flush、reset、重载及重新访问。无准入器的默认选路和显式 reserve 都必须保护本批命中，显式 separate 保留旧 victim 语义。

## 4. 发布前的性能和回退检查

| 对照 | 用途 |
|---|---|
| 上游 `b0345f96` 默认配置 | 比较用户直接使用上游时的体验 |
| 当前 `efca914f` 默认配置及显式 reserve | 分开记录真实默认与已验证优化路径 |
| 重构后默认及显式 reference / placement | 区分代码重排成本、索引后端收益和默认路由变化 |

同节点、同批输入、相同初始状态下轮换运行。首先固定相同传输开关比较索引，再单独评估独立 refill、后台写回及 CPU 读。SGD 和 Adam 各测按需、预取深度 1 和 5，分别报冷启动、稳态、高淘汰。保留现有 TestCaching 对照，补真实 HSTU dense 和多 GPU 资源竞争。

记录实际后端、吞吐、单步 P50/P95、CPU 等待、GPU 时间线、kernel 数、D2H 次数、峰值 HBM、pinned memory 与 CPU 核占用。计时覆盖最后一次 backward、写回和 drain。重复测量同一版本建立波动范围，持续超出波动的退化要定位到具体阶段，保留显式 separate 以便对照。

**回退边界**　纯重构可逐提交撤回。后端切换在新实例或安全的批次开始前完成。发生部分写入并封锁的实例从有效 checkpoint 重建，不在原表上重放失败批次。每阶段将实际通过的用例、未覆盖组合和测量配置另记入验证报告。

<a id="implementation-review"></a>

## 5. 实施前评审与待决定事项

> 以下评审保留当时的行为描述。CUDA placement 链接指向重组后的对应模块，原始行号和实现可在 `d1046116` 的 `table_operation/inclusive_placement.cu` 和 `inclusive_table_view.cuh` 中核对。

**建议保留单入口、两个索引后端和共享搬运的方向。阶段 A 可以开始，本地 inclusive 在阶段 B、D 和 F 各有一项需要先定下来的正确性约束。** 另有一项 HBM-direct 输出漏写问题，建议在 D 阶段迁移前单独修复，见 5.4。以下均为评审建议，未改变前文的实施范围或默认行为。

本次以 `efca914f` 为准。[批次接管与首错](../corelib/dynamicemb/dynamicemb/state/table_execution.py#L39)、[按批等待和无梯度释放](../corelib/dynamicemb/dynamicemb/batched_dynamicemb_tables.py#L1405)、[有序回填](../corelib/dynamicemb/dynamicemb/state/table_access.py#L132)已经存在。迁移时保留这三处责任和[已有验证](table_execution_validation.md)，避免再引入一套计数、事件或失败状态。

### 5.1 三个需要先决定的问题

#### P1 · B 阶段要在 cache 发布前处理 NO_EVICTION 冲突

第 99、107 行的同桶用例和局部重试方向合理，但需要说明谁发现失败、何时重试，以及如何保留第一次准入结果。现有 [storage 算子](../corelib/dynamicemb/src/table_operation/placement/storage/storage_key_placement.cu)在一次调用中完成探测、替换、恢复分数及更新 counter。Python 拿到结果时，替换可能已经发生。[Full 计数回读](../corelib/dynamicemb/src/table_operation/placement/cache/cache_key_placement.cu)又晚于 cache 查找与安置。关闭 retain 时，返回的失败数为 0 也不能证明全部安置成功。

- 由 storage 写入策略在替换前禁止淘汰。区分“已经准入但尚未安置”和“被拒绝准入”。若在主机上决定扩容，明确如何在 cache 发布前得到待处理集合，并单列这条路径的同步成本。普通可淘汰表保持原回读次数。
- 重试只消费未安置位置及已算好的插入分数。禁止重跑准入、概率抽样或命中更新。先恢复旧 map 的临时分数，再重建 map 和布局。重试应有上限，持续冲突时由现有 `submission()` 保存首错。
- [reference 的 storage.insert](../corelib/dynamicemb/dynamicemb/state/key_index_ops.py#L147)目前直接写值，未向上层返回待重试位置。要覆盖新 key 插入和全 cache hit 时的 [backfill](../corelib/dynamicemb/dynamicemb/lookup/inclusive_cache_path.py#L369)。两个后端共用禁止淘汰规则，各自保留提交时机。
- 验收增加一个扩容后仍同桶的输入，以及一次包含 hit、成功插入和冲突的混合批。核对原 key、row、score、counter、pin 和重载结果，分别运行 retain 开关。现有 129 个 key 的单独末批无法发现同批成功项被重复处理。

#### P1 · D 阶段先统一有效读行的定义，再共用 ExchangeExecutor

第 82–86、131 行只约定了负源行跳过读取。[placement](../corelib/dynamicemb/src/table_operation/placement/compact/worklists.cuh)从搬运列表排除了拒绝项。[reference](../corelib/dynamicemb/dynamicemb/lookup/inclusive_cache_path.py#L558)保留所有 cache miss，拒绝项的目标 slot 为 −1。当前 [submit](../corelib/dynamicemb/dynamicemb/state/exchange.py#L64) 用 `rows.numel() - num_fresh` 计算 CPU 读取长度，只适用于前一种列表。

| 同批有一条 backing 命中、一条 fresh、一条拒绝 | read_rows | 目标 slots | 推算读取数 | 有效读取数 |
|---|---|---|---:|---:|
| placement | [5, −1] | [3, 4] | 1 | 1 |
| reference 直接套用现有 submit | [5, −1, −1] | [3, 4, −1] | 2 | 1 |

提取当前 `submit`，用模拟 reader 和静态长度筛选执行上述输入。第二行得到选择下标 `[0, -1]`，填充下标进入了 `index_select`。这是计划直接复用接口时的风险。当前 reference 调用的是 [sequence_exchange](../corelib/dynamicemb/dynamicemb/lookup/inclusive_cache_path.py#L565)，没有走这段 CPU 筛选。

**建议** 由后端适配器利用已有计数给出准确的 `num_reads`，并保证它等于源行和目标 slot 均有效的条目数。拒绝位置单独交给 forward。若继续保留占位行，CPU 筛选按有效条目数执行，不能依赖 fresh 数判断是否需要筛选。GPU 路径可保留占位行，避免为统一数据形状引入额外 compact 或 D2H。D 阶段先保留 reference 的原有传输选择，启用新的 CPU 读或后台写回另行验证。

**验收** 扩展[已有 CPU 回填测试](../corelib/dynamicemb/test/unit_tests/test_cache_refused_insert.py#L424)，覆盖混合三类、拒绝但无 fresh、全拒绝、零读但仍需 backfill。验证 reader 实收行数、拒绝位置、输出映射和 pin。无搬运时仍要发布本批 ready。

#### P1 · F 阶段切换默认前明确两个后端允许的淘汰差异

第 56–61、102 行允许同分时选择不同 victim。还存在分数不相同的情况。设同一满桶中 A 和 B 的分数最低，本批命中 A 并将其分数设为 1，B 为 2，同时插入高分新 key C。[reference](../corelib/dynamicemb/test/unit_tests/test_storage_eviction_under_cache.py#L88)允许在读完 A 后复用其 backing 行。[placement](../corelib/dynamicemb/src/table_operation/placement/storage/probe.cuh)保护本批命中行，替换时会跳过 A。即使当前输出相同，后续 backing 成员、retained keys 和 checkpoint 仍可能不同。

**建议** 先决定默认切换是否必须保持相同的 victim 候选集合。若必须，先对齐保护规则。若允许不同，注明每个策略可淘汰哪些 key、哪些值只保证当前批可见，以及切换时是否允许沿用旧表。显式区分“仅 cache 驻留”和“已恢复 backing 成员关系”。当前[本地 flush](../corelib/dynamicemb/dynamicemb/key_value_table.py#L2020)不会重新插入已离开 storage 的 key，[reset](../corelib/dynamicemb/dynamicemb/batched_dynamicemb_tables.py#L1190)随后会清空 cache。不能把仅 cache 驻留的临时值当成可恢复的快照。

**验收** 用固定的逐 key 分数消除同分和计时噪声，在两条路径分别核对当前输出、backing 成员、连续两次 pop、flush、reset、重载和下一次访问。单独覆盖 cache hit 后重新准入成功与失败。

### 5.2 SOLID 与模块边界

| 原则 | 判断 | 建议落实方式 |
|---|---|---|
| S 单一职责 | 方向合理，入口职责仍偏多 | `lookup/prefetch.py` 负责串联步骤。去重与分数归约保留为可独立调用的纯粹数据处理函数，供 eval 和 shard 复用。扩容决策留在 `state/expansion.py`，准入器管理 counter，索引后端负责提交索引与 pin |
| O 开闭原则 | 准入扩展点合理，选路仍可能散落 | 建表能力与当批许可分开。一次选择返回后端、refill、提前 gather 和回退原因。入口消费结果，后端不重读环境变量。添加自定义 initializer 时只改变初始化策略，避免同时改选择器和搬运层 |
| L 里氏替换 | 尚未满足默认互换条件 | 将两个后端视为可替换策略，明确共同保证的输出、拒绝位置、pin 次数、错误和持久化行为。5.1 的有效读行与非同分淘汰分别检验内部接口和外部可观察结果 |
| I 接口隔离 | 命名结果是进步，需要按使用方拆分 | 索引结果留存提交所需的信息。搬运计划仅传读写行、目标槽、快照输入与可选初始化、gather 任务。forward 只接收长期需要的 `PrefetchState`。所有权不同的临时工作区不随批次排队 |
| D 依赖倒置 | 当前最明显的耦合点在搬运层 | [ExchangeExecutor.submit](../corelib/dynamicemb/dynamicemb/state/exchange.py#L48)读取 `storage._state.buffers`，又通过 `transfer(..., exchange=...)` 回调 [storage](../corelib/dynamicemb/dynamicemb/key_value_table.py#L1932)。建议由持有 gate 的后端先解析写回目的行，执行器接收 buffer 和已解析的传输描述。保留项与 PS 下沉由 storage 解释，执行器无需知道 key map 和准入器 |

**建议的最小接口**保留两个后端各自的执行顺序。用普通函数和少量命名数据结构表达交接即可。避免为了共用流程引入按阶段继承的基类或逐 key 的 Python 对象。

| 交接位置 | 谁负责 | 交给下游的内容 |
|---|---|---|
| 选路 → gate | 唯一的选择函数 | 不含 GPU 指针的当批决策。顶层据此选流，本地入口直接使用同一结果。直接测试入口也走该函数 |
| gate → 后端 | prefetch 编排层 | 扩容后的最新视图、unique 输入和许可。固定组与有 rows 的组共用行寻址规则，cache overflow 仍由 cache 解释 |
| 后端 → 搬运 | 索引后端与 storage | 明确读写地址空间、有效读数、victim slot 与写回目标。快照只采一次。若拆分目的行解析和快照，保留原发射顺序或单独测量顺序变化 |
| 搬运 → 后端 | ExchangeExecutor | 明确哪些读已排在后续插入之前、哪些写仍由 buffer 的 Future 跟踪。reference 再执行延迟插入、backfill 和补 pin。placement 不重复 pin |
| 后端 → 消费者 | 批次编排层与现有 gate | 仅发布本批消费状态。gate 负责 ready，buffer 负责资源寿命和写回错误，TableExecution 负责首错及 drain |

### 5.3 迁移顺序与模块化验收

1. **A 阶段先记录现状。** 新选择函数在 D 阶段才出现。A 先对现有调用做参数化路径观测，D 再将同一组期望用于新选择函数。区分请求的后端、实际后端和实际搬运方式。
2. **B 阶段拆开验收上游合并、禁止淘汰和分布式维护。** [模型目录准备](../corelib/dynamicemb/dynamicemb/dump_load.py#L187)之外，[表级目录创建](../corelib/dynamicemb/dynamicemb/batched_dynamicemb_tables.py#L1994)也在分片 barrier 前。覆盖第二张表单 rank 失败、非写入副本和空 rank。列出父组、写入组、分片组各自的 collective 顺序，避免非写入副本在父组等待时写入方提前退出。
3. **C 阶段固定行寻址接口。** [现有 row 函数](../corelib/dynamicemb/src/table_operation/placement/views.cuh)接收表内 slot，而 [victim 路径](../corelib/dynamicemb/src/table_operation/placement/storage/eviction.cuh)持有 flat slot。命名区分两种输入，只在一处减表偏移。测试第二张表和固定、可增长混合组，检查索引、实际路径和 allocator 分配。
4. **D 阶段先移共享依赖，再移分派，最后改传输接口。** 源码依赖扫描还发现 [NINE 的 _bool_item](../corelib/dynamicemb/dynamicemb/lookup/nine_cache_path.py#L21)、[外部路径的 _admit_new_cache_keys](../corelib/dynamicemb/dynamicemb/batched_dynamicemb_function.py#L682)、[eval 复用的 segmented_unique](../corelib/dynamicemb/dynamicemb/batched_dynamicemb_function.py#L1318) 和 [_padded_buffer_view](../corelib/dynamicemb/dynamicemb/batched_dynamicemb_function.py#L1562)。给这些 helper 指定归属，并在 E 删除 staged 路径前为 `_load_storage_values` 安排过渡位置。测试独立 import，再静态检查函数内部的反向 import。要求 lookup 不导入 autograd，state 不导入索引后端，两个本地后端互不导入。
5. **E 阶段隔离实验入口前先明确访问许可。** [readonly_keys](../corelib/dynamicemb/src/table_operation/lookup.cu#L481)目前可由环境变量与 Const 选择。Const 无法证明其他流没有写者。缺少排除写者的许可时回退，并测试无 gate、自定义 guard 和并发 erase。删除旧绑定和改变拒绝后的写入行为分别提交。
6. **F 阶段区分已有能力和新增能力。** [现有 placement 选择](../corelib/dynamicemb/dynamicemb/lookup/inclusive_placement.py#L42)没有要求 NormalInitializer，[原地初始化条件](../corelib/dynamicemb/dynamicemb/lookup/inclusive_placement.py#L143)才有此限制。自定义 initializer 先做保留能力回归。自定义准入则按[公开 admit 契约](../corelib/dynamicemb/dynamicemb/types.py#L604)验证只回调真实 miss 一次、累计频率写回及子类重写生效，避免新增必选抽象方法。

**性能验收补充** 在第 4 节基础上加入小批全命中、含拒绝的混合批、无读取但有 backfill 和持续同桶冲突。分别记录选路耗时、有效搬运行数、额外分配、同步和 D2H。保留项继续利用[按表 pop 去重](../corelib/dynamicemb/dynamicemb/state/evicted_items.py#L73)，避免把去重移到每批热路径。已有 EOS 数据覆盖的是前一轮调度改造，不能据此判断本计划的收益。

### 5.4 HBM-direct 的输出与跨批 rehash

#### P1 · 已准入的 key 插入失败后，forward 可能返回未写入的值

**触发条件** HBM-direct 的一个桶已满，原有 key 都被 pin，同桶新 key 通过准入或没有准入器。此时即使别的桶有空位，[淘汰扫描](../corelib/dynamicemb/src/table_operation/types.cuh#L440)也找不到可用位置。插入返回 [Busy](../corelib/dynamicemb/src/table_operation/kernels.cuh#L382)，[slot 为 −1](../corelib/dynamicemb/src/table_operation/kernels.cuh#L481)，[row 也保留 −1](../corelib/dynamicemb/src/table_operation/table_rows.cu#L36)。

[HBM 预取](../corelib/dynamicemb/dynamicemb/batched_dynamicemb_function.py#L937)已初始化临时值，但[写表](../corelib/dynamicemb/src/dynamic_emb_op.cu#L608)跳过负行，预取仍把负行号交给 forward。该位置不在准入器的拒绝列表里。[直读](../corelib/dynamicemb/src/dynamic_emb_op.cu#L485)会留下调用方的旧值或未初始化的输出。走 [padded 路径](../corelib/dynamicemb/dynamicemb/state/mixed_dim_buffers.py#L403)时同一加载算子也会跳过该行，后续 gather 或 pooling 可能使用未初始化的值。仅关闭直读无法修复。

**正常拒绝已覆盖。** [forward](../corelib/dynamicemb/dynamicemb/batched_dynamicemb_function.py#L1578)要求 `non_admitted_positions is None` 才能直读。有拒绝位置时会构造 `unique_embs`，用专用初始化器或默认初始化器补齐拒绝行。显式传入 `sequence_output` 也保留这一步。不要把插入失败并入拒绝列表，否则会掩盖已准入 key 缺少持久化行和更新目标的问题。

**建议与验收** 在 HBM-direct 后端发布批次前检查安置结果。无法安全重试时明确报错，由现有 `submission()` 记录首错。评估失败检测的同步成本，避免在 forward 再扫描一次。固定容量、关闭 cache，先填满一个桶，再在同一批命中整桶并请求同桶新 key 两次。用哨兵值预填 `sequence_output`，验证失败可见，不能静默返回。另测 dtype 转换、pooling 和真正拒绝准入的对照组，后者应在重复位置得到约定初始化值。

#### 跨批 rehash 保留释放 pin 时的重查，补 forward 数值断言

当前未发现旧 slot 导致 forward 读错值。[可增长的 storage](../corelib/dynamicemb/dynamicemb/key_value_table.py#L316)保留独立的 value row。[扩容](../corelib/dynamicemb/dynamicemb/state/expansion.py#L162)沿用原 row，把引用计数迁到新 slot。forward 的 [padded 加载](../corelib/dynamicemb/dynamicemb/batched_dynamicemb_function.py#L1586)和[直读](../corelib/dynamicemb/dynamicemb/batched_dynamicemb_function.py#L1661)都按 row 取值。cache 自身不 rehash。

[`refresh_slots_after_rehash`](../corelib/dynamicemb/dynamicemb/batched_dynamicemb_function.py#L281)只更新 slot 和代次。forward 之后、backward 之前仍可能再次扩容，应保留[同一表访问保护内的重查与减计数](../corelib/dynamicemb/dynamicemb/batched_dynamicemb_function.py#L1497)。若以后允许 rehash 移动 value row，需在读取前重新解析行号或禁止有在途批次时搬行，单独提前刷新 slot 也无法解决。

**验收** 扩展[现有跨批测试](../corelib/dynamicemb/test/unit_tests/test_no_grad_slot_lifetime.py#L213)，用逐 key 可区分的已知值，按“预取 A → 预取 B 触发扩容 → forward A”执行。确认至少一个 A 的 slot 改变、row 保持，逐项核对 sequence 和 pooled 输出。再覆盖 forward 与 backward 之间扩容，检查更新目标和最终 pin 计数。

**本轮验证范围** 静态对照当前分支、指定上游提交、现有测试及历史报告，检查 Python 导入和函数依赖，隔离模拟 `submit` 的长度计算与筛选。提取当前 HBM 预取、forward 和重查函数，以模拟的插入与行读写验证分支。注入 Busy 后两个重复输出位置均保留哨兵，正常拒绝时均得到初始化值，只变更 slot 时刷新前后输出一致。未构建扩展或运行真实 CUDA、分布式测试和性能实验。
