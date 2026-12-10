# 融合 prefetch 的设计讨论：unique + cache/storage lookup + admission

状态：**讨论稿**。记录想法、现状、我核对到的事实、以及待决的问题。没有实现，也没有结论。

## 1. 想法（原话整理）

把下面几步融合进一个 kernel：

1. `segmented_unique`（去重）
2. cache lookup
3. storage lookup（NINE 没有这一步）
4. admission（可选）

每个 key 的处理逻辑：

- **命中**（cache 或 storage）：累积 score。
- **不命中**：
  1. 先看 admission 表里有没有。
  2. 有：放进 admission；累计达标就准入，并从 admission 表里删除；不达标就到此为止。
  3. admission 表里没有：放进 Cache（NINE）或 Storage（inclusive）的 **workspace 链表**。
- **workspace**：实现和 `segmented_unique` 用的链表类似，但用"节点"管理。每个 table 申请一个 `key_index_map`，用 extendable buffer 分配，workspace 附着在 table 后面，数据多了就扩容、多出节点。
- **动机**：做 `segmented_unique` 的目的是处理重复 key，那就只处理一次，达到目的即可，其他流程也做类似的简化。

## 2. 现状（我读代码核对到的）

### 2.1 去重：`segmented_unique_core`（`src/unique_op.cu`、`src/dedup_chain.cuh`）

- 链式哈希，**每次调用临时分配**：`head`（每 bucket 一个 int32）、`next`（每输入位置一个）、`node_freq`、每表计数器；结构大小按**输入长度**定。
- 节点就是输入下标：第一个到达的 key 用 `atomicCAS` 尾部追加并"认领"一个 identity，重复的 key 沿链比较后落到这个节点上。重复项之后不再写，只读。
- 频率或 score 的合并是 `reduce_into`（sum、max、min 三种），对每次出现做一次原子操作。
- 之后 `segmented_unique_finalize` 做每表前缀和，输出**按表分段**的 `unique_keys`、`reverse_indices`、每表 offsets。

### 2.2 inclusive 路径（`_prefetch_inclusive_cache_path`，`batched_dynamicemb_function.py:500`）

对 **unique 后的 key**，依次：

1. `cache.lookup`，并对命中的 slot 加 pin 计数（每个 unique 一次）。
2. `_find_keys(storage)`：对**所有** key（含命中的）做 key-only 查找并更新 score。
3. `flagged_compact` 出 miss。
4. 从 storage 读 miss 的 value，再查下一层（external）。
5. 对"新 key"调用 `admitter.admit(keys, table_ids, freq)`，再 compact、再 `flagged_compact`。
6. 初始化 admitted 的新行，写进 storage。
7. `cache.insert_and_evict`，读 victim 的值，写回。
8. 更新 pin 计数和 `slot_indices`。

几乎每一步后面都是 `flagged_compact` 加一次 host 同步。NINE 路径（`lookup/nine_cache_path.py`）结构类似，但没有 storage 这一层，score 归 cache。

### 2.3 admission（`embedding_admission.py`）

- Frequency admission：admitter 里有一张独立的 `MultiTableKVCounter`（一个融合的 `ScoredHashTable`）。`admit()` 做 `counter.add(keys, table_ids, frequencies)` 得到累计值，`accumulated >= threshold` 就准入，再把已准入的 key 从 counter 里 erase；LFU 表还会把累计值写回 `frequencies`，作为该 key 的 score。
- Probabilistic admission：纯随机，没有状态，一个 key 出现 k 次相当于一次概率 `1-(1-p)^k` 的抽签。
- **关键语义：先去重、再按"本 batch 内的出现次数"累加频率、再判断是否准入。** 同一个 key 在这个 batch 里要么都被准入、要么都没有。

### 2.4 baseline 数据（刚在 EOS 上测得，单卡 H100，单次运行，仅供参考）

配置：10 张表，总 batch 1,048,570 个 key，D128 fp32，pow-law（alpha 1.05），序列（pooling=none）。

| 指标 | TestCaching（cfr 0.8，SGD） | TestGpu（SGD） |
|---|---|---|
| 平均输入 key 数 | 1,048,570 | 1,048,570 |
| 平均 unique key 数 | 433,723（约 41%） | 350,280（约 33%） |

也就是说去重去掉了约 59% 到 67% 的 key。这个比例直接影响下面第 4.2 节的权衡。

## 3. 我对这个设计的理解（请纠正）

- 命中的 key：表里的 **slot 本身就是它的 identity**，重复的 key 命中同一个 slot，所以不需要单独的去重结构，score 直接累积在 slot 上。
- 没命中的 key：才需要去重，所以去重结构只服务"不在表里的 key"，这就是 workspace。
- workspace 在放置阶段结束后，其节点会对应到 cache 或 storage 里新分配的 slot。
- admission 表是一个独立的持久结构（现在的 counter 表），位于"命中失败"和"进 workspace"之间。

我不确定的一处：**"admission 表里没有就放到 workspace"** 这一句。如果 admission 开启，一个全新的 key 第一次出现时，按现有语义应该是"进 admission 表开始计数"，而不是直接进 workspace 等待插入。我猜你的意思是：新 key 在 admission 表里查不到时，先在 admission 表里建立计数；本 batch 内累计达标就走 workspace；不达标就停在 admission 表里。请确认。

## 4. 我看到的主要问题（按重要性排序，待讨论）

### 4.1 admission 的判定需要"该 key 在本 batch 内的全部出现次数"

- 现在的语义是先去重、再按总次数判断，所以同一个 key 的所有出现结果一致。
- 融合成单遍之后，一个 key 的第 1 次出现时还不知道它总共出现几次。靠"累计到阈值那一次出现去认领"可以决定谁来插入，但**更早的出现已经处理完了**（它们当时看到的是"未准入"），它们的 `reverse_indices` 和 non-admitted 状态就不一致。
- 可选的做法：
  - A. 两个阶段：第一阶段只累加计数和认领 workspace 节点，第二阶段（同一 kernel 里用 grid 同步，或者一个很轻的小 kernel）再按最终计数决定准入、分配结果。这仍然是"一遍读大表、一遍写小结果"，而不是真正单 kernel 单遍。
  - B. 放宽语义：允许同一 batch 内同一 key 的不同出现有不同结果。我倾向于不这样做，因为 backward 的归约和 non-admitted 初始化都按 unique 一视同仁。
- 没有 admission 时不存在这个问题。

### 4.2 "每次出现都探测 cache 和 storage" 对 "只探测 unique" 的代价

- 现在先去重，只对 unique key 探测（上表约 33% 到 41%）。
- 你的设计里命中项要对每次出现都探测（这是 cache 或 storage 的 bucket 扫描，1024 槽的 bucket 本身就不便宜），所以探测次数是现在的约 2.4 到 3 倍。
- 不过去重本身也不免费：现在每次出现都要沿链比较一遍。所以这是一个权衡：
  - 先去重再探测（现状）：每次出现付"链查找"，只有 unique 付"bucket 探测"。
  - 先探测再去重（你的设计）：每次出现付"bucket 探测"，只有 miss 付"workspace 去重"。
  - 谁更好取决于命中率和重复率，我没有数据。cache 命中率高时，你的设计少了对 miss 的整套处理；但 pow-law 下热 key 出现次数很多，会放大重复探测。
- 一个折中：先在一个很小的、per-table 的去重结构里认领（对所有出现），认领者继续去做 cache、storage、admission 的探测，非认领者只记录代表节点。这其实就是现在的 `segmented_unique` 加上"认领者接着往下做"，仍然只有一个 kernel、unique 次探测，但 workspace 的角色就变成"所有 key 的去重表"，而不是"仅 miss 的去重表"。请判断这是否符合你的意图。

### 4.3 命中项的"一次性 pin"和 score 合并

- pin 计数现在是"每个 unique 加 1"，backward 对每个 unique 释放 1。
- 如果命中项不认领，每次出现都要 `atomicAdd` pin 吗？这会改变 backward 的释放方式（要按出现次数释放，或者记录每个 slot 的出现次数）。
- 另一种做法：给每个 slot 一个"本 batch 的 epoch 标记"，用 `atomicExch` 决定谁是第一个，只有它加 pin。这需要每个 slot 多一个字（或复用 pin 或 score 里的高位）。
- score 合并：LFU（求和）、LRU（时间戳，幂等）、自定义 score（取最大）都可以用每次出现一个原子操作完成，已有 `reduce_into`。热 key 下的原子争用要测：pow-law 里最热的 key 在一个 batch 里可能出现几万次。warp 内可以用 `__match_any_sync` 合并，但跨 warp 的争用无法避免。

### 4.4 unique id 空间不再稠密

- 现在 `reverse_indices` 指向一个稠密的 `[0, U)` 数组，forward 的 gather、backward 的 `reduce_grads`（按 reverse_indices 排序）、优化器都依赖它。
- 如果命中项的 identity 是 cache slot、未命中项的 identity 是 workspace 节点，id 空间就变成了"slot 空间加节点空间"，不稠密，也没有按表分段。
- 后续要么再做一次稠密化（前缀和），要么让 forward 直接从 slot 读、backward 直接对 slot 做归约（baseline 的 "pool-from-cache" 和 "reduce into cache" 就是这个方向，但那是针对 pooled SUM、SGD、D64 的专用实现，不是通用方案）。
- 还有一个依赖：`unique_size_per_table`（现在是 host 上的每表 unique 数）被 `storage.expand_if_need` 使用，用来决定 storage 要不要扩容。融合之后这个数字什么时候、怎么得到？

### 4.5 workspace 的扩容在 kernel 里做不了

- kernel 运行时无法申请新内存。节点池只能在 launch 之前就保证够用。
- 一个 batch 里每张表会来多少个新 key，host 在 launch 前并不知道（offsets 在设备上），只有上界：该表对应 feature 的输入总数。
- 选项：
  - 按输入长度的上界预留（简单，但等于回到"容量大小的 buffer"）；
  - 溢出时置标志，host 读到后扩容再重跑（需要一次同步，罕见时才付）；
  - 预留一大段虚拟地址（VMM），按需映射物理页。`ExtendableBuffer` 基于 VMM，扩容不移动地址，但 `extend()` 里有 `torch.cuda.synchronize()`，而且要在 kernel 之前由 host 调用。
- 另外 `DeviceExtendableBuffer` 的物理分配是页对齐的（VMM 粒度，通常 2 MiB）。**每表一个节点池**时，表数多（比如 benchmark 里可以到 1000 张表）会让下限变成表数乘以粒度，浪费很大。更合理的可能是：一个共享节点池，加每表一个链头数组。需要你确认"每个 table 申请一个 key_index_map"是不是一定要每表独立分配。

### 4.6 workspace 与现有结构的关系

- cache 的 key_index_map 本来就有"主 bucket 加每表 overflow 区"（`overflow_caps`），storage 则有 rehash 扩容。workspace 要和这两个并存，需要说清楚它与 overflow 区的分工，避免出现三套结构。
- workspace 是每个 batch 清空，还是跨 batch 保留？如果跨 batch 保留，它就是"一张待插入的 key 表"，生命周期和 pin、erase、gate 的交互要想清楚（比如 async erase 在 prefetch 与 backward 之间运行时）。

### 4.7 放置阶段仍然是独立的

- 融合只覆盖"找到每个 key 的归属"。之后的 cache 放置（预留 slot、淘汰 victim）、value 拷贝、写回、初始化仍然是后续 kernel，而且它们依赖前面这一步的完整结果，所以前面的 kernel 必须结束后才能启动，天然有一次依赖点。
- 好处是：这一步的输出可以直接是"分类好的几个列表"（命中、storage 命中待装入 cache、新准入、被拒绝），不需要后面再做一连串 `flagged_compact`。

### 4.8 确定性

- 认领顺序依赖线程调度，现在的 unique 顺序已经是非确定的。融合后 admission 的"谁越过阈值"也依赖原子顺序，若需要确定性模式，要单独设计。

## 5. 与 baseline 分支的对照（待你指定要核对的点后再细看）

- baseline **没有**把 unique 和 lookup 融合。它做的最接近的是：
  - `lookup_in_cache`（08f92f98）：unique **之后**，把 table-id 推导、cache 探测、pin 融合成一个 kernel；
  - `prepare_cache_lookup`（f5480531）：cache 探测加 pin、backing 探测、compact miss、staging 合在一个原生调用里；
  - `lookup_cache_and_backing_rows`（4076ce09）：cache 和 backing 探测在同一次 launch 里并行；
  - admission 它仍然放在 Python 里（`_select_cache_rows` 调 `admitter.admit`），没有融合。
- 所以你的想法超出了 baseline 做的范围，它的代码主要能参考"unique 之后"那一段（探测加 pin 加 staging 的写法）。
- baseline 的 device count 方案（`num_valid`、容量大小的 buffer）和上面 4.5 的预留问题有直接关系。

## 6. baseline 的对比数据（顺带记录，单次运行）

同样的 benchmark、同一台 H100，我们的分支对 baseline：

| 配置 | 我们 dyn_train_ms | baseline dyn_train_ms | 我们 dyn_forward_ms | baseline dyn_forward_ms |
|---|---|---|---|---|
| Caching，SGD，cfr 0.8 | 14.60 | 5.89 | 13.93 | 5.24 |
| Caching，Adam，cfr 0.8 | 19.09 | 9.31 | 18.10 | 8.35 |
| GPU，SGD | 1.40 | 1.10 | 0.79 | 0.52 |
| GPU，Adam | 1.66 | 1.36 | 0.79 | 0.52 |

- 差距主要在 **cache 模式的 forward**（含 prefetch）。backward 两边几乎一样（0.68 对 0.64 等）。
- 注意：每个配置只跑了一次；这个 benchmark 是序列（pooling=none）、D128、10 张表、host 驻留之外的 HBM cache，正好是 baseline 优化最对口的场景，对 mixed-dim 没有代表性；"dyn_train_ms"的计时方式两边是否完全一致我没有核实。

## 7. 待决问题清单

1. 3 节里 admission 的语义我理解得对吗？
2. 4.1：admission 的判定能接受"两阶段（累加加认领，再决定）"吗，还是一定要严格单遍？
3. 4.2：workspace 是只放 miss，还是作为所有 key 的去重表（认领者继续探测）？
4. 4.3：命中项的 pin 是每次出现加 1，还是用 epoch 标记保证每个 unique 只加一次？
5. 4.4：id 空间是否接受"非稠密、不分段"？forward 和 backward 要不要直接按 slot 工作？
6. 4.5：workspace 的容量怎么保证？按输入上界预留，还是溢出后重跑？是否接受每个 batch 前的一次 host 读取？
7. 4.5：节点池是每表独立分配，还是共享一个池、每表只有链头？
8. 4.6：workspace 每个 batch 清空，还是跨 batch 保留？
9. 先做哪条路径：inclusive、NINE，还是两者并行设计？

## 8. nsys 时间线结果（forward 差距定位）

配置同第 6 节（TestCaching，cfr 0.8，D128，10 表，约 105 万个 key/batch，序列输出），SGD 与 Adam 各一次 nsys，100 次迭代，每个 kernel 按 launch 时所在的最内层 `op:*` NVTX 范围归属。单次运行；trace 在 EOS 的 `/lustre/fsw/coreai_devtech_all/jiashuy/refactor-baseline-20261130_122455/out2/`（`trace_*.nsys-rep`、`bd_ours/`、`bd_bw/`）。

### 8.1 每次迭代的 GPU kernel 时间（ms，SGD）

| 步骤 | 我们 | baseline | 备注 |
|---|---|---|---|
| **GPU kernel 总时间** | **14.11**（62 次 launch） | **5.97**（36 次 launch） | wall 约 15.6 对 6.4 ms，两边 GPU 都接近满载 |
| `segmented_unique` | **0.05** | 0.05 | 两边几乎一样，占比不到 0.4% |
| cache 探测（`cache_lookup` + `storage_find`） | 1.65 | 0.37（`prepare_cache_lookup`） | |
| 把 miss 写进 storage（`storage_insert`，含 2 次 `store_to_flat`） | 4.29 | — | |
| 从 storage 读 miss 的值（`load_from_flat`，2 次） | 2.71 + 0.33 | — | |
| cache 放置（`cache_insert_evict`，含 `table_insert_and_evict_kernel`） | 4.01 | — | |
| 放置加换入换出合并（`exchange_cache_storage`） | — | 4.74（其中 `exchange_ordered_rows` 3.5） | baseline 把上面三行合成了这一项 |
| backward（`reduce_grads` + 优化器 + 其他） | 约 0.8 | 约 0.75 | 基本相同 |

Adam：我们 18.54 ms，baseline 9.41 ms；差距同样来自 storage 读写（`load_from_flat` 4.9、`storage_insert` 6.0）和 cache 放置 4.0，对应 baseline 的 `exchange_cache_storage` 7.5。

### 8.2 CPU 侧的 NVTX 时间（含等待）

- 我们：`op:segmented_unique` 平均 4.66 ms，但它的 **GPU 时间只有约 0.05 ms**。这 4.66 ms 是 host 在 `.item()` 同步上等 GPU 排空前面所有排队的工作，不是去重本身的开销。
- 同一次迭代里我们 GPU 总忙时 14.1 ms、wall 15.6 ms，所以 host 同步造成的 GPU 空闲只占约 10%。
- baseline 的 `prepare_cache_lookup` CPU 侧只有 0.12 ms，说明它的 host 已经不在这里等。

### 8.3 这对融合设计意味着什么

1. **去重 kernel 本身不是瓶颈**：0.05 ms 占 14 ms 的不到 0.4%。把 unique 单独融进别的 kernel，GPU 时间上最多省这一点；能省的主要是 launch 数和那次 host 同步（约 10% 的 GPU 空闲）。
2. **探测（lookup）约占 12%**（1.65 ms），融合 unique 加探测的收益上限就在这个量级；baseline 把这部分降到 0.37 ms。
3. **真正的大头是 value 搬运和 cache 放置**：我们的 `storage_insert` 加 `load_from_flat` 加 `cache_insert_evict` 合计约 11.3 ms，占 80%；baseline 的 `exchange_cache_storage` 只用了 4.7 ms。差距的主要来源是这一段，而不是 unique。
4. 4.2 节"每次出现都探测"的权衡，现在可以量化：探测总共才 1.65 ms，即使次数变成 2.4 到 3 倍，也不超过几 ms，但这仍然可能抵消融合带来的收益，要实测。

### 8.4 这个结论的限制

- 这是 1 个 batch 配置（D128、10 表、序列、cfr 0.8）；pooled 输出、其他维度、mixed-dim 都没覆盖，而且这个配置恰好是 baseline 优化最对口的。
- 我只按 NVTX 范围归属，没有用 ncu 验证各 kernel 是不是 PCIe 或 host 内存受限。从 kernel 名字和 baseline 的 `exchange_ordered_rows`（按 host 地址排序读写）看，"storage 在 host、cache 在 HBM"这种配置下很可能是 PCIe 受限，但我没有核实，需要 ncu 的 `pcie__read_bytes`、`pcie__write_bytes` 计数确认。
- 没有统计每个 batch 的 miss 数，所以不知道这 11 ms 搬了多少字节，也就看不出离带宽上限有多远。

## 9. 建议的下一步（不涉及实现）

- 用 nsys 在我们的分支上看 cache 模式 forward 的 kernel 级时间线（含 prefetch），把那 8 ms 的差距定位到具体步骤，再判断"融合 unique 与 lookup"在其中占多大比重。现在只有总时间，没有分解。
- 在 benchmark 配置下统计命中率、新 key 率、unique 比例（已有 41% 和 33%），用来估 4.2 的权衡。
