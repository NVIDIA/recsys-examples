# DynamicEmb 训练路径生产评审与重构建议

2026-12-21 · 本地 `refactor-training-path` 的 `efca914f` · [NVIDIA main 的 b0345f96](https://github.com/NVIDIA/recsys-examples/tree/b0345f96ba356e24720faddec9aa87be40459764/corelib/dynamicemb)

本文记录初审。后续决策以[实施计划](inclusive_prefetch_implementation_plan.md)为准。保留 reference 原实现，优先验证 placement。NO_EVICTION 单桶冲突先报错。

**结论**　当前代码可作为限定配置的性能候选，暂不建议整体替换上游默认实现。保留已经验证的表生命周期管理、批次 pin、融合 placement、victim 快照和分块传输。优先明确哪些表可被淘汰、谁拥有最新的值、哪个完成事件允许消费者读值。清理旧路径要在这些条件可测试以后进行。

评审覆盖 V2 表构造、训练 prefetch 到 backward、索引与搬运 CUDA、维护和上游合并边界。采用 Git 三方对照、仓库调用点检索、路由函数轻量检查和既有 EOS 报告。本次未运行 CUDA、分布式测试或性能复测。下列风险附有复现方案，未将静态推断当成已发生的事故。

## 1. 上游差异

共同祖先为 `bb2569c9`。本地独有 56 个提交，上游独有 8 个。自共同祖先以来，本地在 `corelib/dynamicemb` 改动 78 个文件，增加 11,834 行，删除 823 行，含测试、文档和 benchmark。直接比较两个 HEAD 有 130 个文件的差异，包含我们还没有的上游功能。试合并报告三个冲突文件，分别为 `batched_dynamicemb_tables.py`、`dump_load.py`、`test/unit_test.sh`。自动合并成功的文件也有语义冲突。

| 领域 | NVIDIA main | 当前分支 | 合入要求 |
|---|---|---|---|
| 本地 inclusive | [cache lookup、单独 pin、storage find，再按 cache miss 处理](https://github.com/NVIDIA/recsys-examples/blob/b0345f96ba356e24720faddec9aa87be40459764/corelib/dynamicemb/dynamicemb/batched_dynamicemb_function.py#L500-L720) | lookup 合并 pin，cache hit 且 storage miss 仍会走准入。另有提前发布索引的 placement | 明确 cache-only key 的重新准入、保留和导出语义 |
| 行寻址 | [固定容量组按 slot 寻址，任一可增长表使组内保留 rows](https://github.com/NVIDIA/recsys-examples/blob/b0345f96ba356e24720faddec9aa87be40459764/corelib/dynamicemb/dynamicemb/key_value_table.py#L297-L310) | [storage 一律 use_rows=True](../corelib/dynamicemb/dynamicemb/key_value_table.py#L317) | 接受上游布局，给 placement 补齐两种行策略 |
| 训练调度 | 上游新增 [EBC prefetch 分发](https://github.com/NVIDIA/recsys-examples/pull/584) 和 [pooled / dedup 通信](https://github.com/NVIDIA/recsys-examples/pull/579) | 本地引入批次 ready、后台写回、独立 refill、失败封锁和 drain | 由真实 EC/EBC pipeline 测预取次数、输出所有权和反向更新次数 |
| 初始化 | [确定性模式按 PyTorch RNG 和 rank 派生 seed](https://github.com/NVIDIA/recsys-examples/blob/b0345f96ba356e24720faddec9aa87be40459764/corelib/dynamicemb/dynamicemb/initializer.py#L186-L199) | 增加直接初始化 cache 的入口 | 保留上游 seed 和状态推进规则。确定性模式继续使用已经验证的实现 |
| 分布式维护 | [2D 副本同步](https://github.com/NVIDIA/recsys-examples/pull/575) 目前限制为 HBM，dump 由首个副本写，其他副本等待 | 加了模型级预检、排空和 HSTU 分段 | 父组共同预检，写入组内做分片操作，最后向父组汇报。保留上游对缓存表做 replica sync 的限制 |
| 其余 | [TorchRec 版本比较](https://github.com/NVIDIA/recsys-examples/pull/589) | 当前分支没有该修复 | 合并时保留上游修复和新增测试入口 |

## 2. 优先处理的发现

> 以下评审保留当时的行为描述。CUDA placement 链接指向重组后的对应模块，原始行号和实现可在 `d1046116` 的 `table_operation/inclusive_placement.cu` 和 `inclusive_table_view.cuh` 中核对。

### P1　NO_EVICTION 在桶满时仍可能换出旧 key

[物理布局](../corelib/dynamicemb/dynamicemb/score/strategy.py#L229-L245)中，NO_EVICTION 单独使用和叠加 CUSTOMIZED 都占一个 score word。[选择器](../corelib/dynamicemb/dynamicemb/lookup/inclusive_placement.py#L42-L56)因此会放行符合其他条件的表。[扩容](../corelib/dynamicemb/dynamicemb/state/expansion.py#L321-L373)按表估计容量。即使全表负载低，同一桶仍可能已经装满。[首次探测](../corelib/dynamicemb/src/table_operation/placement/storage/probe.cuh)会产生 Full，随后[无条件发射替换 kernel](../corelib/dynamicemb/src/table_operation/placement/storage/storage_key_placement.cu)，[选中未保护的最小 score 后发布新 key](../corelib/dynamicemb/src/table_operation/placement/storage/eviction.cuh)。此处没有禁止淘汰的策略参数。

构造 128 槽的桶，表共至少 8 桶。分多批写入哈希到同一桶的 129 个不同 key，避免触发表级扩容，第 129 个 key 单独提交。检查 storage 成员、flush 后导出以及重载后的值。只读一次 cache 可能掩盖丢失。并测默认、reserve 和上游，确认既有路径是否也有此限制。

建议先隔离未验证组合。若对外承诺永不淘汰，满桶必须在改写旧 key 前报告冲突，扩容重哈希后只重试未安置项，或在无法保证时明确失败。不能对整批重复累加 LFU、counter 或 pin。只切回旧插入路径还不能证明满足承诺。

### P1　分布式维护的错误传播仍有缺口

[drain_tables](../corelib/dynamicemb/dynamicemb/state/table_execution.py#L78-L128)已经覆盖跨 rank 预检。[DynamicEmbDump](../corelib/dynamicemb/dynamicemb/dump_load.py#L186-L244)随后仍有本地目录异常和无 collection 提前返回，后续还有 barrier。若各 rank 的 collection 可见性不一致或只有一侧准备目录失败，其他 rank 可能等不到对应 collective。某 rank 有分片 collection 但没有本地表，与根本没有 collection 是两个用例。该风险涉及上游已有代码，合入 2D 时需要一并处理。

建议按阶段在正确进程组中判断全空、局部失败和写入角色。验证空 rank、子组、单 rank 路径失败及超时退出。[HSTU 保存](../examples/hstu/training/trainer/training.py#L107-L132)在预检成功后先删旧目录，写盘失败会失去原快照。需要容错的部署应先写新版本，各方成功后发布完成标记或更新指针，最后回收旧版本。

### P1　固定表合并后会静默失去 placement

当前 [StorageView::row](../corelib/dynamicemb/src/table_operation/placement/views.cuh) 已能处理空 rows，但[首次分配](../corelib/dynamicemb/src/table_operation/placement/storage/row_allocator.cuh)、[victim 复用](../corelib/dynamicemb/src/table_operation/placement/storage/eviction.cuh)和[绑定参数](../corelib/dynamicemb/src/table_operation/placement/storage/storage_key_placement.cu)仍依赖 rows 和 allocator。沿用上游布局后，正常选择器会回退，连依赖该选择的独立 refill 也不会启用。直接删除 Python 检查会触发绑定校验或错误寻址。

固定表采用表内 slot，公式为 `flat_slot - table_bucket_offsets[tid] * bucket_capacity`。可增长组保留 `rows[flat_slot]` 和行分配器。hit、empty、reclaimed、victim 四条路径共用同一策略。cache overflow 和 pin 另按 cache 布局寻址。至少用第二张表的非零偏移、混合可增长组、erase 后复用和多批跨 rehash 验证。

### P2　正确性约束和调优开关混在一起

- [路由选择](../corelib/dynamicemb/dynamicemb/lookup/inclusive_cache_path.py#L230-L247)同时受准入、锁、确定性和 cache eviction 环境变量影响。[提前选流](../corelib/dynamicemb/dynamicemb/batched_dynamicemb_function.py#L1059-L1076)和[实际执行](../corelib/dynamicemb/dynamicemb/lookup/inclusive_cache_path.py#L296-L310)分开判断。当前有 refill stream 就隐含已选择 placement。指定 reserve 也可能无提示回退。
- [CUDA 调优分支](../corelib/dynamicemb/src/table_operation/lookup.cu#L481-L505)中的 readonly_keys 需要排除并发写者。Const 只表达当前调用的读意图。并发许可应来自表访问协议，环境变量只能在安全集合内选算法。
- [保护分数](../corelib/dynamicemb/src/table_operation/placement/types.cuh)使用 UINT64_MAX，归约只接受更小的值。若导入的合法 score 可以取该值，普通行会与本批保护行混淆。先核对各写入及加载入口的有效范围，再统一保留值或采用独立保护标志。这是边界风险。
- [计数回读](../corelib/dynamicemb/src/table_operation/placement/cache/cache_key_placement.cu)已合并多个输出长度，但 [unique 长度](../corelib/dynamicemb/dynamicemb/batched_dynamicemb_function.py#L168-L176)、[保留 victim 的数量](../corelib/dynamicemb/dynamicemb/key_value_table.py#L1978-L1984)等仍会让 CPU 等待。当前不应标为全异步或可完整捕获 CUDA Graph。

## 3. 哪些代码还在使用

从当前源码提取 `placement_enabled` 和 `supports_placement`，以替身对象执行 8 × 4 组选择条件。下表只表示 Python 路由结果，未构造真实表。基准条件为本地 inclusive、训练、独占 unique、单 score、带 rows。F 表示 frequency + 内置 KV counter，P 表示内置概率准入。

| 仅改变这一项 | 无准入 | P | F | 自定义准入 |
|---|---|---|---|---|
| 无环境覆盖 | separate | placement | placement | separate |
| 显式 reserve | placement | placement | placement | separate |
| 固定表无 rows，显式 reserve | separate | separate | separate | separate |
| 双 score | separate | separate | separate | separate |
| NO_EVICTION 单 word | separate | placement | placement | separate |
| 确定性模式 | separate | separate | separate | separate |
| 无独占访问许可 | separate | separate | separate | separate |
| 仅指定 cache eviction 为 sorted | separate | separate | separate | separate |

这里的 separate 表示进入原有主体。具体表配置仍要遵守构造时的合法组合，例如确定性执行另有其自身限制。以下四类应区别处理。

| 当前代码 | 处理建议 | 理由 |
|---|---|---|
| [prefetch_inclusive_cache_path](../corelib/dynamicemb/dynamicemb/lookup/inclusive_cache_path.py#L250) | 留一个短入口，主体移到 reference | 无准入默认使用。双 score、自定义准入和部分调试场景也依赖它 |
| [带下划线的同名函数](../corelib/dynamicemb/dynamicemb/batched_dynamicemb_function.py#L572) | 改为 `prefetch_external_inclusive`，独立模块 | cache、DDR 都 miss 后要查 PS，不能把 PS 已有数据初始化为新值。NINE 由 cache 拥有 score，也要独立 |
| [两处 can_exchange_rows 分支](../corelib/dynamicemb/dynamicemb/lookup/inclusive_cache_path.py#L336)及 [PS 对应分支](../corelib/dynamicemb/dynamicemb/batched_dynamicemb_function.py#L635) | 建表时校验布局后收掉 V2 内部的非 exchange 分支 | [构造器](../corelib/dynamicemb/dynamicemb/batched_dynamicemb_tables.py#L765-L838)用同源表参数和同一 optimizer，[value 维度推导](../corelib/dynamicemb/dynamicemb/state/table_state.py#L243-L248)一致。只在此约束下可简化，独立 buffer API 的检查保留 |
| `_load_storage_values`、旧版 staged 写入、局部 `fused` 开关 | 随上述两个分支一起清理 | 这里 fused 指 exchange 搬运。等宽并不代表所有行都能原地初始化，普通 padded 初始化仍需保留 |
| [cache 拒绝后的 insert_new_into_storage](../corelib/dynamicemb/dynamicemb/lookup/inclusive_cache_path.py#L519-L522) | 统一失败契约后去掉这次额外写入 | 失败后表不可继续训练。原[拒绝测试](../corelib/dynamicemb/test/unit_tests/test_cache_refused_insert.py#L88-L111)要求 separate 仍写 backing，须同步调整断言，保留失败封锁和清理测试 |
| `_lookup_and_pin` 的 fused / prefetch、storage pipeline4/8/16 | 从默认构建隔离，核查 benchmark 依赖后再删 | 仍可由开关选中。保留当前生产用 1/4 lane 和 cache sorted 路径 |
| [cache_lookup_insert_evict、compact_placement、gather_cache_miss_rows](../corelib/dynamicemb/src/table_operation/placement/README.md) | 优先迁移测试，之后移出正式绑定或限测试构建 | 仓库跟踪的 Python 文件中只有 [test_inclusive_placement.py](../corelib/dynamicemb/test/unit_tests/table_operation/test_inclusive_placement.py) 调用。正式入口是 cache_place_and_prepare_rows。共享的 cache_lookup_impl 和测试覆盖要保留，并确认仓库外用户 |
| `_write_back_evicted`、`_spill_gone`、`_retained_victims` | 保留，统一写回与保留规则 | flush 仍使用第一项。后两项分别发现 cache victim 已离开 backing、storage 主动换出，有交集也有各自独有的 key |
| `slot_indices`、`status`、`rows` | 区分对外返回和 kernel 内部工作区 | Python 丢弃 storage slot_indices，内部仍要靠它恢复 score。可缩小公开返回值，不能据此省掉内部存储 |

## 4. 建议的模块边界

目标为单个本地 inclusive 入口，两种索引实现，共享行搬运及完成协议。保留现有 TableExecution、TableAccessGate、ExchangeExecutor，避免新增第二套 stream 管理器。以下为目标位置。

| 模块 | 职责和迁移来源 |
|---|---|
| `batched_dynamicemb_tables.py` | 构造表和静态能力，维护公开 API、队列、训练与维护边界 |
| `batched_dynamicemb_function.py` | 保留 autograd forward/backward 和消费批次。逐步移出 unique、各类 prefetch 与初始化实现 |
| `lookup/prefetch.py` | 接收一次 unique 结果和布局，选择本批执行方式，进入现有表访问保护，处理扩容并绑定最新视图，返回 PrefetchState |
| `lookup/inclusive_cache_path.py` | 仅作本地 inclusive 入口，分派到 `inclusive_reference.py` 或 `inclusive_placement.py`。一次决策同时决定可否独立 refill |
| `lookup/external_inclusive.py`、`nine_cache_path.py`、`hbm_direct.py` | 分开维护 PS 下沉、NINE score 所有权和 HBM rehash。外部 tier 的查找与插入只留在 external 路径 |
| `lookup/initialization.py`、`embedding_admission.py` | 前者接收 fresh 任务，提供原地与 padded 初始化。后者提供准入能力描述、mask 和精确长度适配，封装 counter 的布局及失效标记 |
| `state/key_index_ops.py` | 收纳 `_table_layout`、生成 native view、把 `_find_keys` 的位置 tuple 适配成命名结果。绑定后按 key_map_generation 失效 |
| `state/exchange.py`、`state/mixed_dim_buffers.py` | 前者编排 snapshot、搬运、初始化和 gather，后者持有物理行与视图。将读写策略选择从 buffer 构造中移出，保留资源生命周期和等待责任 |
| `key_value_table.py` | 保留 storage API 及写回语义。将 `_exchange_with_storage` 拆为写回目的地解析和 spill，行传输交给 ExchangeExecutor |
| `src/table_operation/` | 按 storage probe/row policy、cache placement、work list、pybind 边界拆开 inclusive_placement.cu，保留一个正式的 storage op 和一个 cache op，拆文件不增加 kernel |

依赖方向为表入口 → 批次分派 → 各路径 → state / native。当前 [placement](../corelib/dynamicemb/dynamicemb/lookup/inclusive_placement.py#L6-L15)从上层 autograd 模块和另一条执行路径导入 helper，上层又在函数内反向 import。先移共享 helper 即可消除这一循环。静态能力只保存布局规则和策略，不缓存会被扩容替换的 tensor 指针。

### 共用结果，显式区分提交顺序

1. **批次输入**包含 unique keys、table IDs、频率、独立 score 输入、reverse indices 和输出请求。每个字段标注索引空间。保留当前有效长度接口，未来支持 device count 时独立扩展。
2. **索引结果**包含每个 unique 的 cache slot、拒绝位置、读列表、fresh 列表、victim 列表、可提前读取与待回填的输出位置、保留项以及计数。以命名结构包装现有 tensor，避免复制。Fresh 明确使用 unique 位置或 cache slot，避免同一个 init_entries 随开关改变含义。
3. **键的状态**区分 storage 命中、准入、实际拥有 backing 行和当前值来源。Full 表示首次没有空位，后续可能替换成功。NoCapacity 或替换失败仍可只在 cache 驻留。不得用 admitted 推断 backing 有可读值。语义可由现有 status 和 row 推导，无须给每项新建 GPU 数组。
4. **提交时序**保留两种。reference 先保留读源行，exchange 完成相关读取后再插入可能复用这些行的新 key 和 backfill。placement 提前保护命中行并发布索引，fresh 和重新准入值可只留在 cache。两条路径都必须先保存 dirty victim 的 embedding 和 optimizer state，再允许覆盖 slot。
5. **完成条件**沿用 metadata、批次 placement_ready 和后台写回完成三种已有信号。相同有序 refill 可推进下一批元数据，forward 等自己批次的值，backing 下一次读写或扩容须先处理未完成写回。显式预取不得提前 gather 可能由前批 backward 更新的值。维护先由上层消费完流水线，再 drain。发生破坏性写入后不允许切换后端重跑。

## 5. 通用支持如何逐步扩大

把“能否进行融合索引”和“能否使用某种搬运或初始化”分开判断。建表时校验不变条件，每批只检查输入、执行许可、是否显式预取、负载和数据规模。自动选择时记录后端与回退原因，强制指定不支持的后端时在改变表之前报错。调优阈值由单独配置管理，默认不增加 D2H 或逐批日志。

| 维度 | 通用方案 | 专用优化 |
|---|---|---|
| 无准入、概率、频率 | 统一对 storage miss 判断准入，包括 cache hit。拒绝的 cache hit 继续读取已训练值。频率型准入只在 LFU 插入时把累计频率用作 score | 无准入也可启用 placement，待无环境覆盖的端到端验证后再改默认 |
| 自定义准入 | 先分出准确长度的 missing keys，调用一次 Python 回调，再把结果映射回 unique。禁止对有副作用的回调传入全部 key | 内置策略通过明确的 native 能力接口选择融合，未知子类保留 Python 语义。后续可复用 cache placement 和 exchange |
| 单 score、双 score、自定义打分 | 双 score 和自定义归约先保留 reference，单独验证 score 更新、保护及 victim 排序。NO_EVICTION 作为独立策略 | 只在支持对应布局和淘汰规则时使用融合 storage |
| 优化器、dtype、维度 | 用现有 initializer + reset_optimizer_states 生成 padded 行。验证各表 embedding 和所有状态维度 | [原地初始化](../corelib/dynamicemb/dynamicemb/lookup/inclusive_placement.py#L150-L159)当前要求开关、FP32、精确 NormalInitializer 和 SGD/Adam。限制属于这一步，其他组合仍可能执行 placement |
| 输出 | pooled、混合维度、独立预取、带准入等交给普通 forward 读取，保留拒绝位置和分层行映射 | 仅内部按需预取、合法 sequence 目标且值不会被前批更新时提前 gather。PDL 是调度选项 |
| 搬运与资源 | GPU 直接读为通用后端。传输按布局、可用 CPU、NUMA、长度和并发决定，区分可回退原因 | [CPU 读取策略](../corelib/dynamicemb/dynamicemb/state/mixed_dim_buffers.py#L313-L340)的 auto 当前针对 FP32 等宽 D128、独立 refill、后台写回等组合。[CPU 选择](../corelib/dynamicemb/dynamicemb/state/host_read.py#L11-L45)最多取 28 个核，多 GPU 需检查同 NUMA 上多进程抢核 |
| 外部存储 | 明确 `cache → DDR → PS` 和 `cache → PS` 的查找与写回，各自定义 score 所有者 | 未来若共用 placement，须先具备保存 storage victim 旧值和处理 PS 命中的能力 |

## 6. 推荐提交顺序与验收

1. **先补差分和故障用例。** 默认与强制路径都记录实际 backend。覆盖同桶碰撞、cache hit 重新准入、无 backing 行、全 pin、保留项去重、异步写入失败、分布式空 rank 和目录错误。失败后的实例禁止继续训练或导出。
2. **对齐 NVIDIA main。** 保留上游 slot 寻址、seed、EBC、2D 和测试清单。单独验证 fixed、growing、mixed group。未支持固定表时明确回退，同时验证回退正确性。NO_EVICTION 先满足承诺或拒绝未验证组合。
3. **移动共享 helper，固定批次和路由接口。** 保持现有默认行为、kernel 数和同步点。整理文档中滞后的描述，例如“满桶在 exchange 后替换”已经不适用于 placement。
4. **统一 exchange，精简 reference。** 两种实现分别保留索引提交时机。给 V2 构造布局增加验证，清理重复的 staged 逻辑和失败后额外写入。迁移仅测试调用的旧接口并隔离实验开关。
5. **扩大默认覆盖。** 补固定布局原生支持，验证无准入默认选择。自定义准入先复用 cache 和搬运。双 score、PS、更多原地初始化按独立需求推进。每个阶段都能单独回退版本。

验证分三层进行。参考模型按 key 比较输出、更新后的 embedding、Adam 状态、score、counter、pin 和 flush/重载结果。允许的随机性与同分 victim 选择按不变量验证，不要求物理槽位相同。相同 seed 下单独检查确定性重放。生产入口还需 EC/EBC、真实 HSTU dense、分层和多卡维护边界测试。

性能采用同节点同数据的 NVIDIA main 默认、当前分支默认、当前显式 reserve、重构默认四组。SGD 和 Adam 各测按需、预取 1 和 5，覆盖冷启动、稳态和高淘汰，分别记录吞吐、P50/P95、CPU 等待、D2H 次数、kernel 数、峰值 HBM/pinned 内存和 CPU 核占用。明确哪些开关实际生效，统计到最后一次写回完成。

[最近的 EOS 报告](table_execution_validation.md)记录了分组测试、故障注入及与 `53bdb299` 的对照。连续训练采用 reserve、后台写回和独立 refill，使用简化的两层 dense。这些结果支持保留现有优化，尚不足以判断默认设置相对 NVIDIA main 的收益或完整生产负载的稳定性。
