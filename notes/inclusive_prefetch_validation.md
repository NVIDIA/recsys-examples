# Inclusive prefetch 实施与 EOS 验证

2026-12-21 · [实施计划](inclusive_prefetch_implementation_plan.md) · EOS 6935592、6937363 · H100 80 GB

## 2026-12-26 · PrefetchExecutor 重构验证

EOS 6985184，H100 80 GB。以 `cb9c9a7d` 为对照，共用编译好的 CUDA 扩展、模型、输入和梯度，切换本地 inclusive 的 Python 实现。13 组 pytest 共 961 项通过，包含普通与确定性模式的重复覆盖。新用例验证全命中时 forward 完整读取输出，以及无 exchange 时初始化和提前 gather 的依赖。另覆盖延迟初始化、脏行快照、显式预取、后台写回、异常和独立 refill 流。

### 内联预取的 embedding 前后向

`TestCaching` 使用 10 张 D128 FP32 表、NORMAL 初始化、无 pooling、无准入器，AUTO 选用 SLOT，缓存占去重占用量的 80%。每批 1,048,570 个输入，平均 433,723 个唯一 key。每轮排空并重置两级索引，增长、稳态重放、每 100 个位置替换 1 个新 key 各 100 批。每批用 CUDA event 计时，反向后同步。未计入建表和输入替换。未回滚随机数状态或 Adam 步数。

每阶段取第 1–99 批（下标从 0 开始），表中为重构前 → 重构后的均值，单位 ms。A 为旧版，B 为新版，按 ABBA BAAB 配对。SGD 的两种调度各追加一次 BAAB ABBA 独立复测，表中合并两次数据。SGD 每版每阶段 792 批，Adam 396 批。正数表示耗时增加。

| 调度 | 优化器 | 增长 | 稳态重放 | 1% 新输入 |
|---|---|---|---|---|
| 默认双流 | SGD | 3.7683 → 3.7485（−0.52%） | 6.9274 → 6.9293（+0.03%） | 7.4042 → 7.4015（−0.04%） |
| 默认双流 | Adam | 5.4531 → 5.4575（+0.08%） | 13.1460 → 13.1427（−0.03%） | 14.3886 → 14.3560（−0.23%） |
| 双流 + PDL | SGD | 3.9574 → 3.7620（−4.94%） | 7.0451 → 7.0405（−0.07%） | 7.3002 → 7.3135（+0.18%） |
| 双流 + PDL | Adam | 5.3505 → 5.3505（持平） | 13.2297 → 13.2392（+0.07%） | 13.8352 → 13.7208（−0.83%） |

默认双流下 SGD 增长期的两轮均值变化为 +0.07% 和 −1.12%，后一次主要由一对样本拉动。Adam 的 PDL 路径在 1% 新输入时有一对样本贡献了约 88% 的均值差。两项都未显示稳定的加速幅度。

SGD 开启 PDL 后，增长期两轮分别快 5.13% 和 4.75%，8 对均变快。差异集中在产生大量 victim 的第 71–99 批，前后向 6.108 → 5.449 ms，同区间 CPU 侧 forward 调用耗时 5.336 → 4.676 ms。该调用包含设备等待和写回。单独在本地 Python 3.12 中将 GPU 操作替换为空操作，计时计划创建和提交，六种组合的中位数减少约 0.3–2.3 µs。Python 开销差异不足以解释整步变化。

### 发射与同步

Nsight Systems 对照了默认双流 SGD、默认双流 Adam 和双流 + PDL SGD，每组 3 个阶段各 99 对批次。891 对批次的 kernel 类型、每条流上的发射数、线程块大小、各方向 memcpy 次数、CUDA 同步调用次数、事件记录及流等待次数逐批一致。统计包含测试本身的每批同步。SGD 每批 kernel 数为增长期 41–61、稳态 54、1% 新输入 59，Adam 对应为 43–63、54、61。部分批次的 grid 大小和 SGD 写回字节数有差异，发射次数一致不代表两次运行的 victim 数完全相同。

### SGD 的 PDL 写回时间线

独立采集 Nsight Systems，对照增长期第 71–99 批。两版每批 D2H 均约 70.56 MiB。exchange 主 kernel 耗时 811 → 812 µs，提前 gather 耗时 869 → 869 µs。CPU 侧 `op:exchange_rows` 从 3.074 降至 2.363 ms。最后一笔 D2H 完成到该范围结束的间隔从 1.095 降至 0.385 ms。

[分块写回](../corelib/dynamicemb/src/state/host_writeback.cpp)在每次等待拷贝事件后执行 CPU scatter。排除初始化事件，用相邻两次拷贝事件等待之间的 CPU 时间估计 scatter 及循环开销，平均每个间隔 261 → 177 µs，每批合计 2.044 → 1.386 ms。最后一次事件等待本身两版均约 2.9 µs。主要差异出现在 CPU 处理写回的阶段。此次没有修改 scatter 代码，尚不能确定该差异的底层原因，也不能据此推断其他主机有同样收益。

上述计时覆盖 forward 内联预取，未测显式预取流水线、dense、多 GPU 训练和 INDIRECT 的端到端性能。

## 2026-12-23 范围调整

HBM-direct 和带外部 PS 的 inclusive 路径恢复为 [上游实现](../corelib/dynamicemb/dynamicemb/batched_dynamicemb_function.py)。下方 EOS 记录中的满桶报错检查和外部 PS 路径优化仅适用于当时的版本。HBM-direct 遇到满桶且所有槽位被 pin 时，仍可能返回未写入的行，详见[后续修复计划](inclusive_prefetch_implementation_plan.md#54-hbm-direct-的输出与跨批-rehash)。

## 2026-12-22 更新 · EOS 6943094

符合条件的本地 inclusive 训练在没有准入器时也默认走 placement。显式 `separate` 和不支持的配置仍可走 reference，旧路径的淘汰逻辑未改。下面 12 月 21 日的性能表中“新版默认”指切换前的 reference。本次未重新计时。

- 单卡 565 项回归和 35 项集成测试通过。另跑的 284 项定向测试与回归有重叠。默认和显式 reserve 都保护本批命中。默认 `NO_EVICTION` 覆盖普通冲突、cache 全命中的回填冲突和实际扩容后再次冲突。冲突时报错且旧 key 保留，不承诺回滚本批其他成功写入。
- 2 卡单分片和 4 卡交错分片分别验证 2D 同步。只有 rank 0 预取未消费，或 forward 后未反向时，所有 rank 均在路由前拒绝同步，阈值不变。完成 backward 后不再访问该 key，重试仍能合并更新，按副本比对 embedding 和优化器状态。另通过双卡混合表扩容后再次同步和四卡 checkpoint。
- 原始日志、任务和脚本位于本地忽略目录 `experiments/placement_sync_6943094/`。这轮只验证新路径的禁淘汰行为，旧回退路径的单桶冲突风险仍在。

## 2026-12-21 切换前的验证记录

## 实施边界

- 将 NVIDIA `b0345f96` 的 `corelib/dynamicemb` 变更与当前 `efca914f` 合并到工作树。包含 EBC、pooled、初始化器、2D replica sync、测试及相关文档。未合并仓库其他目录。三个冲突点为表入口、dump 和单测清单。
- [prefetch.py](../corelib/dynamicemb/dynamicemb/lookup/prefetch.py) 负责批次编排，包括选路、去重、扩容及就绪事件。当时 HBM-direct 和外部 PS 各自独立成文件。去重、初始化、行读写和批次状态各自独立，训练和 eval 仍共享需要的 helper。
- [本地入口](../corelib/dynamicemb/dynamicemb/lookup/inclusive_cache_path.py) 保留默认选择规则，显式预取不提前 gather。reference 从 storage 查找起的实现与原分支逐字相同。[placement](../corelib/dynamicemb/dynamicemb/lookup/inclusive_placement.py) 在表访问保护下先保留 victim 值，再解析目的行。[ExchangeExecutor](../corelib/dynamicemb/dynamicemb/state/exchange.py) 只接收 buffer、行、快照和可选工作。原地初始化条件不影响索引后端选择。
- [CUDA placement](../corelib/dynamicemb/src/table_operation/placement/storage/storage_key_placement.cu) 以 flat slot 为输入，在同一处解析固定表内 slot 或独立 row。未提供完整行分配器会被拒绝。允许淘汰时保护本批命中和已经安置的 key，禁淘汰时不运行 victim 替换。无独占许可时，实验性 readonly 查找回退到常规查找。

## 正确性

| 场景 | 实测结果 |
|---|---|
| HBM-direct，同批 pin 满桶并两次引用一个新 key | 旧版返回两行 NaN 哨兵。新实现发布批次前报错，后续访问保留首错。正常拒绝仍逐位置初始化 |
| 禁止淘汰，先装满 128 个同桶 key，再插第 129 个 | 初始 map 有 8192 个 slot，预检不扩容。上游默认、旧版默认和旧版 reserve、新版默认均保留新 key 且仅 128 个 key 可查，导出和重载也只有 128 个 |
| 新版 reserve 处理同一冲突 | 在 cache 发布前报错，旧 128 个 key 全部在。另测填至 50% 后实际扩容到 16384，仍冲突时保留全部旧 key。一次失败可留下其他成功的写入，不承诺回滚 |
| 满桶访问分数 1 的 A 并加入分数 1000 的 C | reference 可淘汰 A，placement 保护 A 并淘汰分数 2 的 B。分别检查输出、成员、连续两次 pop、flush、reset、dump、重载与再次读取 |
| 混合容量与自定义扩展 | 固定表跨表同 key、第二表偏移、复用与替换通过。固定和可增长表混用时，SGD、Adam 复测跨扩容和 reset。自定义 initializer 走 padded，准入子类只看到真实 miss |
| 访问许可 | CUDA profiler 观察到 4、8、16 三种 readonly 请求在无许可时均发射 four-lane kernel，独占且 Const 时才使用 pipeline |

### 分布式 dump

父组先 drain。写入副本进入分片组，检查 collection 发现和路径一致性，根目录、collection 目录、本地写入分别汇报。各 rank 写完本地所有表后统一汇报，不在表循环中等待。没有本地表的 rank 也参与。写入副本再与其余副本汇合，传播错误。单独调用表级 dump 时在分片组汇报。通信失联仍依赖进程组超时，部分文件不会自动回滚。

- 单卡合并回归 542 项通过。另有 35 项集成分别在默认、强制 reserve 配置运行，两组均通过。配置无法使用 placement 时允许回退。
- 双卡 incremental/dump 24 项、retained keys 1 项、twin prefetch 11 项通过，按用例计数。2 卡单分片和 4 卡双分片均验证了写入 rank 失败后所有副本收到异常，然后在同一进程组重新 dump/load 成功。
- 构建训练扩展，未构建 inference。验证了新增文件可导入、Python 语法、依赖方向、测试脚本语法和 `git diff --check`。未跑完整多节点 CI。

## 性能

标准对照用同一节点和固定种子，SGD 在 GPU 0、Adam 默认在 GPU 4、Adam reserve 在 GPU 5。不同组可同时运行，主机资源竞争可能影响结果。每次新建模型，先跑 100 批 reporting，再用相同特征测 100 批。CUDA event 计时，单位 ms。10 张表，每张容量 26,843,545，维度 128，每批 1,048,570 个输入，平均 433,723 个 unique key，幂律指数 1.05，cache 占实际 footprint 的 80%。未指定额外传输开关。

```bash
python -m pytest -qs benchmark/benchmark_batched_dynamicemb_tables.py \
  --no-torchrec --num-iterations 100 -k "TestCaching and sgd and 0.8"
```

Adam 将过滤条件换为 `adam`。reserve 额外设置 `DEMB_INCLUSIVE_LOOKUP_IMPL=reserve`。上游只测默认。无准入器时本分支默认走 reference。

| 优化器 | 实现 | forward | backward | train | eval | 建表 s | 首批 ms | 预热第 2–11 批 ms |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| SGD | 上游默认 | 19.172 | 0.676 | 19.848 | 3.113 | 50.885 | 94.468 | 14.348 |
| SGD | 旧版默认 | 4.285 | 0.687 | 4.972 | 2.010 | 51.584 | 202.228 | 9.085 |
| SGD | 新版默认 | 6.657 | 0.688 | 7.344 | 2.986 | 49.961 | 168.889 | 16.165 |
| SGD | 旧版 reserve | 4.003 | 0.688 | 4.691 | 2.002 | 52.788 | 161.318 | 3.636 |
| SGD | 新版 reserve | 6.216 | 0.683 | 6.899 | 2.971 | 49.599 | 162.697 | 3.329 |
| Adam | 上游默认 | 22.208 | 0.989 | 23.197 | 3.256 | 169.725 | 98.847 | 17.805 |
| Adam | 旧版默认 | 8.708 | 0.990 | 9.698 | 2.662 | 191.388 | 177.712 | 14.761 |
| Adam | 新版默认 | 13.258 | 0.990 | 14.249 | 6.068 | 150.320 | 415.411 | 19.161 |
| Adam | 旧版 reserve | 8.558 | 0.991 | 9.549 | 2.124 | 196.436 | 183.131 | 4.346 |
| Adam | 新版 reserve | 12.244 | 0.991 | 13.235 | 3.119 | 185.104 | 173.060 | 4.013 |

首批和第 2–11 批取自 reporting，每批包含训练前向和反向，记录 cache 尚冷时的行为。首批还受首次启动成本影响。标准 SGD、Adam 的回退都集中在 forward。新版强制 rows 后，默认配置 SGD 为 4.981 ms，Adam 为 9.765 ms。SGD 布局对照在同一张卡，Adam 的默认 rows 补测在 GPU 3、连续训练 rows 在 GPU 0，Adam 跨卡数字只作辅助判断。

**容量压力测试。** 先按标准配置生成同一组特征和 cache 大小，再把每张 backing 限制到 1,700,096 行，低于每表约 196 万个不同 key。显式 reserve 下，SGD 从旧版 4.697 到新版 4.501 ms，Adam 从 7.596 到 7.770 ms。小容量下物理访问范围也缩小，不能用这组结果估计大表收益。

### 连续训练和行布局对照

显式 reserve、THP 请求、后台分块写回、独立 refill、自动读侧、原地初始化。每次先用 100 批核对 backing 到 cache、victim 写回、forward 抽样和跨批共享 key。每个深度每轮连续训练 300 步，正反顺序两轮取均值，墙钟包含简化 BF16 dense、两段 backward、等待写回与 GPU 同步。每批先补足预取深度再 forward。按需不发显式 prefetch。每个深度检查约 1625 万次读和 1.6 万个写回样本。SGD 深度 5 有 96/100 批实际走 CPU 收集，其他情况直接由 GPU 读。

| 优化器 | 版本与物理布局 | 按需 | 深度 1 | 深度 5 |
|---|---|---:|---:|---:|
| SGD | 旧版 rows | 7.549 | 5.586 | 5.501 |
| SGD | 新版 slot | 9.996 | 7.372 | 5.199 |
| SGD | 新版强制 rows | 7.546 | 5.599 | 5.545 |
| SGD | 新版强制 slot 复测 | 9.951 | 7.350 | 5.386 |
| Adam | 旧版 rows | 11.792 | 8.942 | 8.862 |
| Adam | 新版 slot | 12.049 | 9.029 | 9.108 |
| Adam | 新版强制 rows | 11.945 | 8.627 | 8.962 |

标准和连续训练的计时范围不同。固定表直接以 slot 寻址可以省掉一个 int64 行号数组，本例约 2 GiB HBM。代价是热 key 在 backing 中分布更散。在新版上仅通过测试注入改变行分配，固定输入下抽取约 16.23 万个有效读取，按表内相对行号划分区域。

| SGD 行布局 | 4 KiB 区域数 | 512 KiB 区域数 | 2 MiB 区域数 |
|---|---:|---:|---:|
| 连续分配 rows | 89,040 | 35,892 | 12,915 |
| 固定 slot | 160,745 | 121,103 | 60,071 |

这组统计描述地址局部性，未直接测量 TLB miss。标准 SGD 同版切换 rows 得到 4.981 ms，切回 slot 为 7.344 ms。按需与深度 1 的 GPU 直读对布局很敏感。深度 5 的读侧由 CPU 收集并流水传输，差距小且方向不同。两种布局不可在已有表上直接切换。

### 小批失败检测

16 个 key、无梯度、5 轮取每步墙钟中位数，单位 µs。禁淘汰 placement 在恢复分数后、cache 安置前读一次失败数。普通可淘汰的 placement 没有这次同步。HBM-direct 只在有已准入新行时检查最小 slot，多一次归约和回读。

| 场景 | 旧版 | 新版 |
|---|---:|---:|
| 禁淘汰 placement 全命中 | 286.0 | 302.2 |
| 禁淘汰 placement 持续插入 | 626.5 | 648.5 |
| HBM-direct 全命中 | 251.9 | 246.7 |
| HBM-direct 持续插入 | 424.8 | 388.3 |

两版还包含行布局等差异，表中差值不能直接归因于单个同步点。

## 通过公开配置选择 value 行

EOS 6937363 在同一版代码上通过 `--value-row-mapping` 选择寻址方式。使用上文的 TestCaching、`DEMB_INCLUSIVE_LOOKUP_IMPL=reserve`、10 张表、D128、80% footprint、100 步，每步平均 1,048,570 个输入、433,722.73 个 unique key。这里的固定表在 `AUTO` 下选择 `SLOT`。每张卡分两次运行，每种配置测一次。不同卡可同时运行，共享主机资源。下表按卡配对，单位 ms。

| 优化器 | GPU | 配置 | forward | backward | train | eval |
|---|---:|---|---:|---:|---:|---:|
| SGD | 0 | AUTO | 6.318 | 0.683 | 7.000 | 3.012 |
| SGD | 0 | SLOT | 6.382 | 0.688 | 7.070 | 2.958 |
| SGD | 1 | AUTO | 6.346 | 0.681 | 7.027 | 2.975 |
| SGD | 1 | INDIRECT | 4.020 | 0.718 | 4.738 | 2.005 |
| Adam | 4 | AUTO | 12.222 | 0.993 | 13.215 | 3.115 |
| Adam | 4 | SLOT | 12.212 | 0.991 | 13.203 | 3.107 |
| Adam | 5 | AUTO | 12.250 | 0.993 | 13.244 | 3.158 |
| Adam | 5 | INDIRECT | 8.669 | 0.991 | 9.660 | 2.112 |

同卡从 `AUTO` 改为 `INDIRECT`，SGD 训练耗时减少 32.6%，Adam 减少 27.1%。收益集中在 forward，分别减少 2.326 和 3.581 ms。两组预热日志的逐批 cache miss 数差异均不超过 33 个，结合上文的地址分布，结果支持 host backing 读取局部性改善的解释。这里没有直接测 TLB，也没有复测深度 5 的连续训练。

这一选择影响 `DynamicEmbStorage`。cache 仍直接按 slot 访问。固定表选择 `INDIRECT` 需要额外的 int64 行号数组，本例约 2 GiB HBM。表创建后不能原地切换寻址。增量回放以实际布局为准，固定表的 `SLOT` 和 `AUTO` 可以互相回放。跨布局须从全量 checkpoint 按 key 重建。

单卡 8 个文件共 314 项通过。另在 reserve 下复跑 8 项映射测试，双卡增量和 checkpoint 测试 24 项通过。覆盖 rehash 后 slot 改变但行号稳定、固定表满桶时 Adam 的值及状态、跨布局的增量拒绝与全量加载。原始日志与脚本保存在本地忽略目录 `experiments/row_mapping_6937363/`，单卡汇总见 `logs/finaltest.log`。

## 剩余验证

补齐真实 HSTU、混合多 GPU 负载、长时间 P95、CPU 核与 pinned 峰值、逐阶段 D2H 和全路由追踪。行映射默认沿用上游规则。默认替换前需解决未覆盖路径的禁淘汰语义。主分支与优化分支均需保留各自的 checkpoint 兼容性测试。

原始日志、JSON、运行脚本和分组记录保存在本地忽略目录 `experiments/inclusive_6935592/`。编号较早的失败记录也予以保留。以 `finaltest.log`、`twovotes.log` 和 `shards.log` 为最终回归结果。连续训练查看 `*-paired-*.json` 的 `train` 数组，插件返回给标准汇总的零值是占位。
