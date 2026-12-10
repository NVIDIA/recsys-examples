# baseline 的优化清单（只描述，不下结论）

范围：baseline 即分支 `perf/lookup-bandwidth-h100`（74 个 commit，`ec1b77e8..8ad5ef82`）。文中出现的 `857eaa53` 等 commit 都在这个分支内。

## 阅读说明

- 本文只说明每项优化**做了什么、靠什么机制变快、有什么使用限制**，不判断是否保留。
- **没有任何实测数据。** 这个分支的 commit 都没有正文，也没有 benchmark 结果。"受益场景"是从 diff 里的 guard 和阈值推断出来的，不是测出来的。
- 内容来自对 diff 的阅读，没有运行代码。个别细节（比如某个 commit 的真实收益）diff 本身看不出来，文中会写"看不出"。
- "限制"一栏里的 mixed-dim 指：我们分支上一个 fused group 里各表 embedding 维度不同。
- 术语：D128 行 = 128×fp32 = 512 B；Adam 行 = 权重加两个 moment = 384×fp32 = 1536 B；"uniform" = `uniform_value_shape`（组内所有表维度相同）；"gate" = `TableAccessGate`，用来在设备上给 prefetch 和 erase 排序；"mapped host" = GPU kernel 直接读写的 host 驻留存储（pinned / UVA）。
- 我们当前分支已经把 `key_value_table.py` 拆成了 `dynamicemb/state/*`，所以改这个文件的 commit 无法直接 apply，只能参考想法。

## 目录

| 编号 | 主题 | 路径 | 来源 commit |
|---|---|---|---|
| 1 | segmented_unique 的计数留在 GPU | 训练 | 4ccefb60 |
| 2 | 设备端计数贯穿 lookup（`num_valid`） | 训练 | cb83c68f |
| 3 | host 上界与 device 计数并存；行映射代替搬运整行 | 训练 | 1db5d839 |
| 4 | cache 探测、table-id 推导、pin 融合成一个 kernel | 训练（cache） | 08f92f98、43497bb5 |
| 5 | 两阶段 cache prefetch（prepare + exchange） | 训练（cache） | f5480531 |
| 6 | 在已有 key 探测里解析 backing 行地址 | 训练（cache） | a45de03b、a3840f3e |
| 7 | 向量化行拷贝与 warp 协作 bucket 探测 | 训练（cache） | c8a046b7（部分）、da14e7b9（部分） |
| 8 | 按 bucket 一次性排序的 victim 选择；精确短 LRU 列表 | 训练（cache） | c8a046b7（部分）、e3a53a7f（部分）、54a5ce11 |
| 9 | 直接从 pinned cache slot 做 pooling | 训练（前向） | da14e7b9（部分）、1636a2d0、9265c0eb |
| 10 | 固定行宽的 tile 化拷贝（D64/D128/D256/D512） | 训练（cache） | a3840f3e、3c31a5b7、1a3bda7a、9265c0eb、e3a53a7f |
| 11 | D64 fp32 SGD 的反向融合 | 训练（反向） | 1a3bda7a、857eaa53 |
| 12 | host 驻留 backing 的 deferred 读与按地址排序的 exchange | 训练（cache + host） | e3a53a7f、2c073a1f、655d5599、9a766870、0d24fc39 |
| 13 | host 读与 cache 预留重叠（side stream → 读取 CTA） | 训练（cache + host） | 94f56831、95219d1d、cba5e85e、31715689、609e32c1 |
| 14 | mapped host 训练行按物理地址排序读写 | 训练（host/hybrid） | 5ba86343、78672fc1、bc2d57a9、07fbd867 |
| 15 | packed digest 哈希探测（128/1024 槽） | 训练 | c35aa2cb、b957267b、d8d84c07、8dcba720 |
| 16 | 每个 warp 探测 4 个 key（8 lane 子组） | 训练（cache） | 165e2718 |
| 17 | cache 与 backing 探测合并一次 launch；timestamp 直接写；占用计数跳过工作 | 训练（cache） | 4076ce09、56b544ca、ffe8d937 |
| 18 | 满 bucket 的精确复查 | 训练（cache） | d2cd25ea、3221ab6c、7ac31f02 |
| 19 | HBM-direct prefetch 融合与直接初始化；warp 聚合行计数 | 训练（HBM） | c40919a3 |
| 20 | 只对被选中的行读 payload | 训练 | 5f9670bb（b 部分） |
| 21 | 序列前向的均匀 D128 gather | 训练（前向） | e3a53a7f（部分）、b595c224 |
| 22 | 同步序列输出：前向 gather 在 consumption 处发起；cached SGD D128 在 exchange 里填 hit | 训练（前向） | 5f9670bb（a 部分）、1ed215cc、7879573a |
| 23 | 序列梯度的 64 位排序 key | 训练（反向） | 4d123bc6、3c53b346 |
| 24 | host Adam 的 moment 借用与融合写回 | 训练（host Adam） | 9fb948e8、133b8f84 |
| 25 | 对齐健壮性修复 | 训练/eval | 3d70dc43、8ad5ef82 |
| 26 | 仅 eval 的优化（不在训练路径上） | eval | 见末尾 |
| 27 | 测试与 benchmark 工具 | — | 见末尾 |

---

## 1. segmented_unique 的计数留在 GPU（4ccefb60）

**做了什么**
- 原来：`segmented_unique()` 把 `table_offsets` 拷到 pinned host，`.item()` 取总数，再返回切好长度的 `unique_keys[:total]` 和 CPU 上的 `unique_size_per_table`。
- 现在：返回输入容量大小的 `unique_keys` 和 `freq_counters`，加上 GPU 上的 offsets；真正的 unique 数是 `offsets[-1]`，在设备上。

**机制 / 受益场景**
- 去掉每次 unique 之后的 D2H 拷贝加流同步，这一步在后续所有 lookup launch 之前。
- 小到中等 batch、host 容易被卡住的场景收益更大；大 batch 时同步被 kernel 时间摊薄。

**限制**
- 之后所有下游 buffer 都是"容量大小，只有前 n 项有效"，尾部是未定义内存。凡是不尊重这个约定的消费者会读到垃圾，而且不会报错。
- 容量大小的 buffer 让分配和 launch grid 跟输入长度而非 unique 数成比例，偏斜数据上两者通常相差 2 到 10 倍（diff 里无法量化）。
- 此 commit 只是桥接：`dynamicemb_prefetch` 和 `dynamicemb_eval_forward` 里仍在需要精确长度的地方重新读 offsets，后续 commit 再去掉。
- 与维度无关，不针对 H100。
- mixed-dim：我们的 padded-buffer 路径（`load_to_padded`、`store_from_padded`、padded 优化器、`PaddedBufferView`）现在都假设精确长度的 tensor，需要改成认 `num_valid`。

## 2. 设备端计数贯穿 lookup（cb83c68f）

**做了什么**
- 约 6000 行（Python + CUDA）。`flagged_compact` 返回 1 元素 CUDA 计数，不再是 int，因此没有 `if num_miss == 0:` 这类 host 分支。
- 把 `num_valid`（CUDA int64 tensor）一路传给：`Storage.find/insert`、`Cache.lookup/insert_and_evict`、`Counter.add/erase`、`MultiTableAdmitter.admit`、`MultiTableInitializer.__call__`、`load_from_flat/store_to_flat`、`gather_embedding`、`fill_rows`、`reduce_grads`、所有优化器 kernel（flat 和 padded 两种）、insert/evict/erase/lookup 的 table kernel（新增 `device_count.h/.cuh`），以及 LruLfu 的 JIT evict ABI。
- `Storage.find` 把 miss 数作为 CUDA tensor 返回。新增 `dynamicemb/device_count.py::full_count`。同时重写了 `DynamicEmb_APIs.md`、`async_erase_design.md`、`admission_strategy_design.md`。

**机制 / 受益场景**
- 去掉每次 compaction、evict、refuse 之后把计数读回 host 的同步。基线的 `_prefetch_cache_path` 里大约有 7 次 `flagged_compact`，每次都是一次隐式 D2H，另外还有 `num_evicted`、`num_refused`。
- kernel 按容量 launch，靠设备计数提前退出。同步次数越多收益越大：cache 模式、带 admission 或外部 storage 的配置最明显；小 batch、延迟受限时更明显。

**限制**
- 这是整个系列里风险最高的一项：未定义的尾部数据遍布各处，漏掉一个 `num_valid` 会静默得到错误结果或越界读取，不会抛异常。
- API 破坏：用户自定义的 Counter、Admitter、Storage 都要接受 `num_valid`。
- LruLfu 的 JIT evict fatbin ABI 变了，必须和扩展一起重建。
- mixed-dim：我们的 `optimizer.cu/.h` 和 `state/*` 改的是同一批签名，机械冲突很大。语义上，`table_ids` 的尾部未定义，所以 `state.table_emb_dims[table_ids]` 这类取值在有效计数之外不成立（sj 把这一步挪进了 native staging kernel）；Python 侧任何 `values[:n]` 切片都得换成设备计数或 host 上界。

## 3. host 上界与 device 计数并存；行映射（1db5d839）

**做了什么**
- 每个操作同时接受可选的 `num_valid`（device）和 `host_num_valid`（host），kernel 取两者较小值。
- 新增 `dynamicemb/lookup_batch.py`：`LookupBatch`（与 key 对齐的字段）和 `CompactedBatch`（选中的元数据、设备计数，以及 `input_rows/output_rows/backing_rows` 行映射）。
- `LookupBatch.compact()` 用 `flagged_compact` 加行映射，只搬元数据和索引，不再搬宽的 value 行。`Storage.insert` 新增 `input_rows`（value 行间接索引）。

**机制 / 受益场景**
- host 上界：调用方已知精确长度时可以省掉读设备计数，grid 按 host 上界定大小。
- 行映射：避免在每一步 compaction 里重写 `[N, max_value_dim]` 的宽矩阵。节省的流量与 value 宽度成正比（D512 加优化器状态时可观，D16 可忽略）。

**限制**
- 两个上界必须一致（host 上界不能小于设备计数），这是一类新的 bug 来源；"到处可选"让约束比第 2 项的"强制"更弱。
- compaction 的结果变成 9 个字段的元组，dataclass 样板代码增多。
- 与维度无关。mixed-dim：`LookupBatch` 的 values 字段就是我们现在用的 padded 矩阵，所以兼容，主要冲突仍是 `state/*`。

## 4. cache 探测、table-id 推导、pin 融合（08f92f98、43497bb5）

**做了什么**
- 新增原生算子 `lookup_in_cache`：用二分查找从 `key_table_offsets` 推出每个 key 的 table id，探测主 bucket 和 overflow bucket，对每个命中原子地增加 pin 计数，一个 kernel 里输出 miss mask、slot、table id。
- 替换原来的三步：`expand_table_ids_cuda`（单独 kernel，外加 table_ids 数组）、`cache.lookup`、`cache.increment_counter`。也去掉了 `slot_indices.clone()`。
- 43497bb5 只是把 `lookup_and_pin` 内联进 `_prefetch_cache_path`，没有性能机制，且绕过了 `Cache` 抽象（自定义 Cache 子类不能再覆盖 prefetch 路径里的 lookup）。

**机制 / 受益场景**
- 3 次 launch 变 1 次，对 key 数组的 2 遍扫描变 1 遍。批量大时省掉了来回传的数组；批量小时省 launch 开销。只对 cache 模式。

**限制**
- 只用于 cache 模式（`CachePrefetch` 模板）；需要 segmented unique 的 offsets；每表一个 overflow bucket；score 字数为 1 或 2（LruLfu 要 2）。
- pin 的原子递增现在发生在探测里，所以 prefetch 失败或中止时必须撤销 pin（f5480531 里用 try/except 处理）。
- table-id 推导依赖按表分段的 key；offsets 错了不会报错。
- 与维度无关（只处理 key）。

## 5. 两阶段 cache prefetch（f5480531）

**做了什么**
- 用两次原生调用加少量 Python 胶水，替换基线 `_prefetch_cache_path` 里从 lookup 到 counters 的一长串步骤。
  - `prepare_cache_lookup`（新文件 `cache_prepare.cu`）：cache 探测加 pin、backing 探测（顺便更新所有 key 的 score）、压缩出 miss，再用 warp-per-row 的 `stage_cache_misses_kernel` 把 backing 命中的行拷进 padded 的 `[N, max_value_dim]` staging 矩阵，对不在 backing 里的 key 则就地生成初始行（随机数加优化器状态种子，含 FTRL 与 fp32-in-fp16 累加器）。初始化发生在 admission 之前，对所有 miss 都做。
  - `_select_cache_rows`（Python）：对"新"子集做 admission 和外部 storage。
  - `exchange_cache_storage`（`cache_exchange.cu`）：先预留 cache slot（`cache.insert`，打包状态向量），做一次 pinned-host 读取 `{attempted, evicted, refused}`（`stream.synchronize()`），然后把新行插入 backing，把被挤出的 backing 行移到 spill buffer（有外部 store 时），把脏 cache victim 移回 backing（`copy_victims`），把 staged 行装进 cache slot（`install_rows`），并为这批 unique 发布和 pin slot。
  - 新增 `cache_deterministic.cpp`，在 `DEMB_DETERMINISM_MODE` 下按 wave 逐步插入。

**机制 / 受益场景**
- host 同步：从"每次 compaction、evict、refuse 各一次"降到"放置报告一次"；launch 数更少；行只搬一次（backing → staging → cache），不再经过 `load_from_flat → values[...] → store_to_flat → 下一个 kernel`。
- cache 模式下任何 batch 大小都受益，中等 batch、miss 率较高、带 admission 或外部 store 的配置最明显。命中率 100% 时收益较小（只剩 lookup 融合）；没有 cache 时没有收益。

**限制**
- cache 与 backing 必须共享 staging 布局（`values.size(1)` 相同、`emb_dim` 相同）；64 位 key；score 为 1 或 2 个字；bucket 布局检查。
- 确定性模式要求单 score 表、`retain` 必须带 spill；该模式会退到按 CPU 排序的 wave 并在每个 wave 做 `.cpu()` 同步，所以反而更慢。
- 所有 miss 都在 admission 之前初始化，被拒的 key 白做了工作，而且随机数消耗顺序和基线不同，种子下结果与基线不可复现。
- 约 2000 行手写 CUDA 地址运算，涉及 pin、row counter 的原子操作，以及"预留 → 写 backing → spill → 装入"的变更顺序；后面的插入可能挤掉一个只是 staged 的行，靠负 slot 编码加 `staged_rows` 映射处理。
- 出错路径：prepare 里 try/catch 撤销 pin；exchange 里抛 `CachePlacementError` 并设 `_placement_failed`。
- mixed-dim：设计时已经带有每表 `emb_dims/value_dims` 和与我们相同的 padded 布局（优化器状态放在 `max_emb + col - emb`），所以支持 mixed-dim。需要注意：cache 与 backing 的 `max_emb_dim/max_value_dim` 必须一致；表增长后每表 buffer 指针要刷新（sj 用 `state.table_ptrs_dev`，对应我们的 `MixedDimBuffers`/`flat_tables_view`）。

## 6. 在已有 key 探测里解析 backing 行地址（a45de03b、a3840f3e）

**做了什么**
- a45de03b：backing 的 key 探测（本来就要更新 score）顺便读 `slot_to_row`（`BackingRows` 模板标志，`lookup_backing_rows`），只对被标记 `need_row` 的 key 返回 value 行号（prepare 里是 cache miss，exchange 里是所有脏 key）。staging kernel 和 `copy_victims` 不再自己做 `slot_to_row` 间接和 bucket 偏移计算；`flagged_compact` 多带 `backing_rows` 字段。
- a3840f3e：`lookup_backing_values` 替代它，探测直接返回 backing value 行的**字节地址**（0 表示缺失）和每行的"布局标签"（0 = 连续整宽，t+1 = 更窄的表 t），exchange 时还返回每个脏 cache slot 的源地址，使 `copy_victims` 变成纯地址到地址拷贝；`compact_missing_values` 把"地址==0"的 miss 判断融进 CUB 选择谓词。
- 同一 commit 还有：`CacheValueLayout` 的每表宽度张量变可选，`uniform_value_shape` 成立时去掉；`install_rows_tiled` 与 `copy_victims_dense_256`（见第 10 项）；`cache_copy_lane_shift` 重调。

**机制 / 受益场景**
- 去掉拷贝 kernel 里的第二次依赖随机读（slot → row 映射）和重复的 bucket 偏移计算，转到 bucket 已在缓存里的探测阶段完成。每个 miss 少一次依赖 gather，也让拷贝 kernel 更短。
- 有独立 `slot_to_row` 映射的表、miss 多的 batch 受益。

**限制**
- 只用于 backing 表（`static_assert(!EnableOverflow && !CachePrefetch)`）；找到的 key 没有行时会 `__trap()`，kernel 直接中止。
- 地址类张量，用 0 作哨兵；对切片得到的指针需要对齐检查，不对齐时用 `memcpy` 回退。
- mixed-dim：布局标签是显式的 mixed-dim 回退，所以保持正确；但"uniform 时去掉每表宽度"的优化对 mixed-dim 不生效。我们的 row allocator（LinearBucketTable）对 `slot_to_row` 的暴露方式可能和 sj 不同，需要对齐。

## 7. 向量化行拷贝与 warp 协作 bucket 探测（c8a046b7 的 b/c 部分、da14e7b9 的 i 部分）

**做了什么**
- `cache_row_copy.cuh`：每个 lane 用 16 字节向量拷贝，按行字节数选 2^shift 个 lane 一组（`cache_copy_lane_shift`），用于 staging、install、victim 拷贝；对 embedding 与状态两段分别处理（`copy_cache_row(src, dst, width, emb, src_state, dst_state,...)`）。
- `table_lookup_kernel` 的协作路径 `cache_warp_find`：一个 warp 处理一个 key，按 digest 分组扫描 bucket，再扫 overflow。cache 在 churn 时，满 bucket 的负探测很常见。
- da14e7b9：把协作 find 扩展到插入路径，`insert_and_evict_body` 先做 `cache_warp_find<false,true>`（区分空探测链 -2 与满 bucket -1），满 bucket 时跳过 `insert_probe`；`install_rows` 对 `Cache` 模板化（cache slot 直接对应 value 行，无行间接）。

**机制 / 受益场景**
- 拷贝：更好的合并访问和飞行中字节数，行 ≥ 16 B 时都有用。
- 探测：warp 内并行探测 1024 槽 bucket，并可提前退出；对 miss 多的 cache lookup 有效；对满 bucket 在插入路径省掉 `insert_probe`。

**限制**
- 拷贝的对齐检查失败时回退到标量；"连续快速路径"要求 `width == emb` 或状态偏移相同。
- 探测只用于 cache prefetch，`ProbingGroupSize == 32`，对 key 类型做 DISPATCH。
- 与维度无关（探测）；拷贝已分开处理 embedding 和状态区，因此 mixed-dim 可用。

## 8. victim 选择的两种优化（c8a046b7 的 a 部分、e3a53a7f 的 C 部分、54a5ce11）

**做了什么**
- 按 bucket 一次性排序（c8a046b7 a）：当 batch 相对 cache 较密（`capacity == 1024`、score 为 1 个字、`n >= 4096`、`buckets <= 2n/1024`）时，`rank_cache_victims` 用 `cub::BlockRadixSort`（256 线程 × 4 槽）按 timestamp 对每个 bucket 排一次序，跳过 pinned 或无效槽；`RankedCacheLru` 通过原子票据分发 victim。原来是每个插入 key 各自对 1024 个槽做一次 O(bucket) 归约。
- 短列表（e3a53a7f 的 C 部分）：当 `buckets <= n/16` 时只给每个 bucket 产出 32 个最旧槽（`kShortList = 32`），`rank_short_lru` 找出 bucket 内 score 中变化的位范围，若小于 32 位就只对这几位排序（保持精确 LRU 顺序，包括按槽号打破平局），否则回退到完整 64 位排序；若列表被耗尽，仍走正常精确搜索，语义不变。
- 窗口选择（54a5ce11）：在排序之前先 `select_short_lru`：取 bucket 内 score 跨度的最低 3/64 作窗口，窗口内槽数在 32 到 128 之间时，打包 `(score - low) << 10 | slot` 并用一个 `WarpMergeSort` 取前 32 个；否则继续往下回退。正确性依据："窗口内数量 ≥ 32 即证明所有更旧的 victim 都在窗口内"。

**机制 / 受益场景**
- 用 B 次排序加 N 次原子，取代 N × 1024 次槽读取；短列表把每个 bucket 写出的条目减少约 32 倍；窗口选择用一个 warp 排序替代 1024 元素的块排序。
- 适合：大 cache、每个 bucket 只淘汰少量项、训练中 score 聚集的情形。

**限制**
- 只对 capacity 恰为 1024、score 单字（GlobalTimer 的 LRU 时间戳）生效；LFU、LruLfu、Custom 走原路径。
- 有 batch 密度阈值（`n >= 4096`、`buckets <= n/16` 等），是经验值。
- 排序是在插入之前对 bucket 做的快照，并发的反向 unpin 靠"排名耗尽后回退到 `DefaultEvictor`"处理；等时间戳的打破平局可复现性只在注释里断言，新测试之外未必覆盖。
- 窗口选择依赖 score 位结构的启发式，常数 3/64 是经验值；两条快速路径叠加，正确性证明只写在注释里。
- 多出一条需要与 `DefaultEvictor` 保持同步的 eviction 路径。
- 与维度无关。

## 9. 直接从 pinned cache slot 做 pooling（da14e7b9 的 ii 部分、1636a2d0、9265c0eb）

**做了什么**
- da14e7b9：前向 pooling 直接从 pinned cache slot 读 embedding。新增 `PooledCacheRows {table_ptrs, value_dims, slots, table_ids}`，在 `ForwardMultiToOneFMLayoutDesc::get_src_ptr` 里经"逆索引 → slot → 每表指针 + `slot * value_dim`"取行；`gather_embedding_pooled` 接受 `std::variant<Tensor, CachePoolingSource>`。Python 侧 `pool_from_cache`（pooling、CACHE 模式、无被拒 key、`state.all_dims_vec4`）整个跳过 `load_from_flat`。
- 1636a2d0：新增 `pool_cache_rows_kernel<Dim, Group>`：每组 lane 一次解析最多 `Group` 个行指针，用 `__shfl_sync` 广播，再按序累加；对"每个 bag 恰好 4 个 key、无权重、D == 64"有特殊分支，先载入 4 行再求和。分发条件：src/dst 为 float、`cache.table_ptrs` 已设、`!layout.mixed_D()`、dst 16 字节对齐，`max_D` 为 64（Group 16）、256 或 512（Group 32）。
- 9265c0eb：把 4-key 快速路径扩展到 D512（循环向量）；`multi_to_one_warp_per_ev_vec4_kernel` 和 `copy_multi_to_one` 增加 `vec4_aligned`，检查 dst 与 src 的基址对齐，对切片得到的原始 cache 指针回退到标量加载。

**机制 / 受益场景**
- 省掉一整遍：基线先写 `unique_embs = load_from_flat(...)`（`[U, max_dim]`），再在 pooled gather 里读回；现在每次出现直接解引用 cache 内存，省下每次前向 U × D × dtype 字节的写与读，以及一次 launch。D 越大、unique 数越多收益越大。
- 1636a2d0 的两级间接（逆索引 → slot → 指针）是延迟受限的，成组解析指针并提前发出独立的行加载，提高访存并行度。
- diff 看不出的一点：当每个 unique key 出现很多次，且 cache 行在 L2 里是冷的时，额外的间接可能不如一个稠密、会被缓存的 `unique_embs`。

**限制**
- 仅 pooling（非序列）、CACHE 模式、无被拒 key、`all_dims_vec4`；slot < 0 的行被跳过（空指针）。
- 前向依赖 cache 行从 prefetch 到 forward 之间保持有效且不被移动：现有 pin 协议保证这点，但 prefetch 与 forward 之间若发生 rehash 或扩容，必须刷新 slot（我们已有 `refresh_slots_after_rehash`）。
- 只读 embedding 区，不读优化器状态；`value_dims[tid]` 作为行跨度。
- 1636a2d0 的快速 kernel：仅 fp32，D ∈ {64, 256, 512}，输出 D 对所有 feature 相同（`!mixed_D()`）；4-key 特殊分支还要求无权重；SUM 或 MEAN。4-key 分支的求和分组与通用 kernel 不同，浮点结果会有舍入差异（但确定）。写死维度使它比较脆。
- 9265c0eb 的 D512 路径：`attempted >= 4096`、值 16 字节对齐、uniform 表（`!cv.value_dims`）、`cache_inputs == nullptr`；`vec4_aligned` 的修复本身是对 da14e7b9 的正确性补丁，不是优化。
- mixed-dim：da14e7b9 的做法按表用 `cache.value_dims[tid]` 作跨度，因此逐表可用；但快速 kernel 在 `mixed_D()` 时被禁用，回退到通用 `copy_multi_to_one`（兼容）。

## 10. 固定行宽的 tile 化拷贝（a3840f3e、3c31a5b7、1a3bda7a、9265c0eb、e3a53a7f 的行 tile 部分）

**做了什么**
- a3840f3e：`install_rows_tiled` 和 `copy_victims_dense_256`：针对稠密的 256 字节行（D64 fp32 或 D128 fp16），每个 lane 先发出 4 个独立的 16 字节加载再写，tile 元数据放共享内存，用 `ld.global.cg` 内联汇编；`cache_copy_lane_shift` 重新调整（≤256 B 行用 8 个 lane，≤512 B 用 16 个）。
- 3c31a5b7：staging kernel 在"完全命中的 256 字节行"（`*rows.num_new == 0`）时，一个 CTA 把 32 个行地址读进共享内存，用 `__syncthreads_or` 确认全部非空且 16 字节对齐，然后每个线程发 4 个独立的 `ld.global.cg.v4` 并合并写；否则回退。带 `Dense256` 模板标志与 `__launch_bounds__(128, 8)`。
- 1a3bda7a 的 b 部分：`stage_full_rows<RowVectors>` 推广到 1024 字节行（D256 fp32）。
- 9265c0eb：tile 化 install 从 {256, 1024} 扩展到 {256, 1024, 2048} 字节（D64、D256、D512 fp32）。
- e3a53a7f：`cache_rows_per_tile<RowVectors>`（96 向量的行 → 8 行一个 tile）替代硬编码的 `512/RowVectors`；`install_rows_tiled`、`stage_full_rows` 增加 512 B 和 1536 B（Adam D128）支持；`copy_cache_region` 增加 `3*stripe` 情形。

**机制 / 受益场景**
- 每个线程有更多访存并行（先发加载、后写），写入更合并；只作用于 staging、install 这类拷贝 kernel。
- 3c31a5b7 只在"所有 miss 都在 backing 中命中、没有新 key"时生效。

**限制**
- 行字节数必须恰为 256 / 512 / 1024 / 1536 / 2048 之一，是针对特定行宽的专用路径。
- 要求 16 字节对齐（否则标量回退）、uniform 表、无布局标签、`attempted >= 4096`（后续 commit）等。
- 3c31a5b7 要求 `max_value_dim * sizeof(V) == 256` 且无新行。
- `ld.global.cg` 与 `__launch_bounds__(128, 8)` 是占用率调优，diff 没有明说是针对 H100，但指向大 batch 吞吐。
- 每个专用路径都多一条需要与标量回退保持一致的代码路径。
- mixed-dim：全部要求 uniform，对 mixed-dim 组被绕过，不会出错，也没有加速。

## 11. D64 fp32 SGD 的反向融合（1a3bda7a、857eaa53）

**做了什么**
- 1a3bda7a a 部分：`SGDDynamicEmbeddingOptimizer.update_and_unpin_cache` 与 CUDA kernel `sgd_update_and_unpin_cache_kernel`：一个 CTA 处理 32 行，在常驻的 cache 行上就地做 `w -= lr*g`，然后 `__threadfence(); __syncthreads();` 再 `atomicAdd(pin, -1)`；替代 `fused_update_for_flat_table` 加 `release_slot_pins` 两个 kernel。
- 857eaa53：对 pooled SUM、D64 fp32、SGD、cache 模式、无 pooling 权重，反向完全跳过 `reduce_grads → unique_grads → optimizer → unpin`，改调 `reduce_pooled_cache_sgd`。按 unique id 做完常规基数排序后，`mark_cache_gradient_groups_tiled`（每个 CTA 32 次出现）在寄存器里对每个完整组求和并直接对 cache 行做 SGD 和 unpin；跨越 32 切片边界的组写出部分和，由 `reduce_cache_groups_and_unpin_tiled` 完成（窗口求和加二分找第一个部分和）。`reduce_grads` 新增 `cache_sgd` 钩子，使 `[U, D]` 的 unique 梯度 buffer 完全不用分配。

**机制 / 受益场景**
- 1a3bda7a：2 次 launch 变 1 次；unpin 不会和更新竞争；省一遍对 `slots/tids` 元数据的扫描。仅当反向受 launch 或元数据限制时（窄行 SGD）才有意义。
- 857eaa53：省掉 `[U, 64]` 梯度的写加读，约 2 × U × 64 × 4 字节流量，以及每次反向 2 次 launch。unique 数很大的 SGD D64 fp32 pooled 配置（即 benchmark 配置）受益。

**限制**
- 只适用于：SGD（`type(optimizer) is SGD`）、fp32、D == 64 且无优化器状态（`value_dim == emb_dim`）、cache 模式、uniform。857eaa53 还要求 pooled SUM、无权重、非确定性模式、`reverse_indices.numel() < 2^31`。
- 857eaa53 的部分和 buffer 布局 `[chunks, 2, 64]` 写死 64 列；梯度直接作用于 cache 行，任何期望拿到 `unique_grads` 的消费者（钩子、梯度裁剪、基于梯度的优化器）都被绕过。
- 融合更新加 unpin 的顺序依赖 `__threadfence` 加 `__syncthreads` 在 unpin 之前，是新的同步约束；单独一条路径还会降低测试覆盖。
- 同 commit 里 `install_rows_tiled` 被重排（在 `__syncthreads` 之前预取 staged payload），tile 条件增加 `attempted <= values.size(0)`。
- mixed-dim：被 guard 排除，不冲突也无收益。

## 12. host 驻留 backing 的 deferred 读与按地址排序的 exchange（e3a53a7f、2c073a1f、655d5599、9a766870、0d24fc39）

背景：backing 在 host 上时，backing 读取和 victim 回写都是跨 PCIe 的随机地址访问。

**做了什么**
- e3a53a7f：`_prefetch_cache_path` 增加 `gated` 标志并构造 `deferred_sources`（空 int64 张量）。条件：有 `TableAccessGate`、无 admitter、无外部 storage、非 `DEMB_DETERMINISM_MODE`、cache 非纯 HBM storage、两层均 uniform、backing 行字节为 1536（后改为 512 或 1536）、unique key ≥ 4096。此时 `prepare_cache_lookup` 不再 staging backing 命中（`defer_backing_hits` 只清 `missing[]`），改为返回 backing 源地址 `deferred_sources`；`exchange_cache_storage` 之后用新的 `exchange_backing_rows<RowVectors>` kernel（按 128 字节段的 CTA tile，`ld.global.cg`，先批量加载后写）读取；在"duplex"情形（`ranked && backing_bound==0 && refused==0 && evicted>0`）里，同一个 kernel 同时发起"读入新行"和"写回脏 victim"（奇数 CTA 写回、偶数 CTA 读取）。若这批里出现了新 key（`*new_count != 0`）则跳过，因为 prepare 已经 staged 过（设备端判断，无 host 同步）。
- e3a53a7f 的另一部分 `group_host_writes`：`backing_on_host`、无 spill、无布局标签、victim ≥ 32768、512 B 行时，在 `copy_victims` 之前按目标地址的第 21 到 49 位（高于 2 MiB 页内偏移）做基数排序。
- 2c073a1f：把它泛化成 `group_host_addresses(addresses, partners)` 和 `exchange_ordered_512`：两组 CTA，读入池和写出池各自沿按地址排序的工作列表前进，一个 warp 搬 4 个完整的 512 字节行；`order_duplex` = 512 B 行、backing 在 host、evicted ≥ 32768。
- 655d5599：把两次排序合成对 `n + victims` 个 64 位编码键做一次 `cub::DeviceRadixSort::SortKeys`（`encode_exchange_order`：第 63 位是方向，第 35 到 62 位是 2 MiB 区域，低 35 位是原始下标），kernel 泛化为 `exchange_ordered_rows<RowVectors>`（32 对应 512 B、96 对应 1536 B，Adam 行把两个 CTA 池交错），并给 1536 B 行单独设阈值（evicted ≥ 131072）。
- 9a766870：区域从 2 MiB 改为 512 KiB，键变为 `(region<<1 | write) << 33 | index`，让同一区域的读和写在一个工作列表里相邻，去掉两个 CTA 池；grid 限为 `sms/4`（512 B 行）或 `sms/2`（1536 B 行）。
- 0d24fc39：取消 1536 B 行的额外 131072 阈值，改为 `order_duplex = backing_on_host && evicted >= 32768 && (512 B || 1536 B)`，纯阈值调整。

**机制 / 受益场景**
- 去掉一个串行阶段（PCIe 读不再阻塞预留），让读与回写在链路的两个方向上共享；按 host 区域排序以提升页和 TLB 局部性，并限制同时在飞的 host 区域数。
- 适合：host 驻留 backing 加 cache、大 prefetch batch、D128 的 SGD（512 B）和 Adam（1536 B）、大量淘汰。收益取决于平台的 host 页大小和 TLB 行为（假设，未测）。

**限制**
- 硬性前提（不满足会触发 `TORCH_CHECK` 拒绝）：uniform、行字节 ∈ {512, 1536}、GlobalTimer 的 `ranked` 路径、非确定性、无 admission、有 gate、backing 在 host。
- 经验阈值：unique ≥ 4096、victim ≥ 32768（Adam 曾为 131072）、grid 为 SM 数的 1/4 或 1/2，是在 H100 加该 host 链路上按经验调的；`attempted`、`evicted` ≤ 2^35（索引打包）。
- 正确性依赖跨 kernel 的契约：prepare 的 `defer_backing_hits`、exchange 的 `duplex`、Python 门控和 CUB 排序之间的约定，以及"unique 的 miss key 与 victim 拥有互不相交的 backing 行"、"所有命中都已 pin"这类不变量，这些只写在注释里；原始地址拷贝带不对齐时的 16 字节 `memcpy` 回退。键的位打包会截断排序用的区域位，但注释称"只影响顺序，不会截断真正的源地址"。
- mixed-dim：不支持（`!vdims`、`!layout_tags`、固定 32 或 96 向量的行）；回退到旧路径，正确但没有加速。

## 13. host 读与 cache 预留重叠（94f56831、95219d1d、cba5e85e、31715689、609e32c1）

**做了什么**
- 94f56831：对 D128 SGD（512 B）加 host backing，`n ≥ 32768`、非 retain、GlobalTimer：在预留 cache slot 之前，在 side stream（`getStreamFromPool`）上启动 `exchange_ordered_rows<32, Prefetch=true>`，把前 `min(n, 24 MiB / 512)` 个 deferred 行（prefix_bound = 49152 行）读入 staging，用 CUDA event 通知；主流在发布前、提前返回时和 catch 处理里 `join_prefix`。其余部分走排序路径。
- 95219d1d：用 `rank_cache_victims<ReadPrefix>` 里额外的 CTA 取代 side stream：前 `prefix.blocks`（= SM 数/4）个 block 把最多 24 MiB 的 512 字节 host-backing 命中行拷入 staging（`read_cache_prefix`，每 warp 4 行在飞，`__ldcg`），其余 block 做 victim 排名。去掉了 event 与 stream 所有权问题。
- cba5e85e：prefix 分成两半，一半在排名 kernel 里读，另一半在新的 `place_cache_with_reads` kernel 里读，读取 CTA 之后也参与正常放置。
- 31715689：`place_cache_with_reads` 里的读取 CTA 读完立刻返回（不参与放置，以免 PCIe 延迟拖慢放置；`insert_and_evict_body(..., read_blocks)` 平移 blockIdx）；`CacheTransfer256` 重命名为 `CacheTransfer` 并按 lane 数模板化（`copy_cache_transfers<32>`），去掉手写的对齐与 memcpy 回退；prefix 的门控改用 `counts[3]==0`（实时计数）。
- 609e32c1：block 数从 SM/4 改为 SM/16；划分取决于实时工作量（实时数 > 2 倍 prefix 时排名拿 1/4、放置拿 3/4，否则各一半）；`place_cache_with_reads` 去掉 `first` 参数。

**机制 / 受益场景**
- 让 PCIe 或 host 读与 GPU 上受显存限制的 victim 排名及放置重叠；最终形态里没有跨流同步。
- 适合：host 驻留 backing 的 cache、大 batch（≥ 32768 个 victim）、新 key 多。

**限制**
- 行宽必须是 512 B（D128 fp32）、backing 在 host、非 retain、`n ≥ 32768`、`ranked` 路径（GlobalTimer、非确定性）、没有新的 backing 行（`!*backing_count`）；prefix 最大 24 MiB。
- 94f56831（side stream 版）要在三处手动 join，流安全只靠注释论证；这是后续 commit 去掉的设计。
- 后几个 commit 是对同一想法的迭代调参，常数（SM/16、1/4 对 1/2、24 MiB）只在作者的 H100 加 PCIe 环境验证过。
- mixed-dim：512 B 行宽门控使其不适用，回退到后面的 exchange。

## 14. mapped host 训练行按物理地址排序读写（5ba86343、78672fc1、bc2d57a9、07fbd867）

**做了什么**
- 5ba86343：新增 `gather_mapped_training_rows`。`describe_mapped_training_rows` 先为每个 unique key 算出（地址，目的位置）；再对 64 位地址做 `cub::DeviceRadixSort::SortPairsDescending`（0 表示 miss 或 padding，排在最后）；`read_mapped_rows`（每 block 4 个 warp，每 SM 至多一个 block，512 B 向量路径或通用路径）把每行拷到它在 GPU 上的**原始最终位置**（也就是之后 SGD/Adam 反向用的同一个 unique-value buffer）。接入两处：`DynamicEmbStorage.find`（训练、VALUE 拷贝模式、uniform、key 数 ≥ 131072、host buffer，经 `load_from_flat(group_host_rows=True)`），以及 `HybridStorage.find` 的 host 层命中（用一次调用取代 `load_from_flat` + `flagged_compact` + 两次 `gather_embedding` + `fill_rows`，把值、score 和命中标志一起散射到 HBM miss 位置）。
- 78672fc1：把基数排序的 key 缩成第 16 到 40 位（24 位：1 个有效位 + 来自 64 KiB 页、对 512 GiB 取模的 23 个区域位），CUB 只需 3 趟 8 位排序而不是 8 趟；有效位覆盖了地址的一位，被挤掉的那一位藏在 int 目的序号的第 31 位（`kSavedAddressBit`），读取时由 `mapped_address` 还原；排序后遇到 0 的 warp 提前返回（`n ≥ 4096`）。
- bc2d57a9：`read_mapped_rows` 中（训练、散射或 hybrid、输出对齐、宽度 512 或 1536、`n ≥ 4096`），设备上检查所有表基址是否 16 字节对齐（`__syncthreads_or`），对齐时只用一半 CTA（`blocks = max(1, blocks/2)`）以限制在飞的排序宽行读取，否则用满 grid。
- 07fbd867：把 gather 重构成 `transfer_mapped_training_rows<Store>`，新增 `store_mapped_training_rows` 与 `write_mapped_rows`（每行 16 个 lane，`copy_cache_region`）。`store_to_flat(..., ordered_writeback=True)` 在反向的 `storage.insert(...)` 里使用（storage 类型严格是 `DynamicEmbStorage` 或 `HybridStorage`）。门控：写入 ≥ 131072、int64 连续 indices/table_ids/values、uniform、所有表都是 host buffer、行 512 B（1536 B 仅在显式给出 `input_rows` 时）。CTA 窗口为 `sms/4`（恒等映射）或 `sms/8`（源位置分散）。

**机制 / 受益场景**
- 沿 key 顺序读写 host 上的行是随机访问；按物理区域排序后每页的传输被聚拢，并限制同时在飞的区域数。hybrid 路径还省掉一个中间 host_values buffer 和三次 kernel。
- 适合：unique key ≥ 131072 的 host 驻留或 hybrid 表（D128）；小 batch 不值得付排序的代价。

**限制**
- uniform；hybrid 要求 host 与 HBM 两层的 dtype、dim、value_dim 都相同；`indices < 2^31`；训练模式；`CopyMode.VALUE`；阈值 131072 是经验值。
- 78672fc1 的位技巧：从 int 目的序号里偷一位，假设目的数 < 2^31，主机虚拟地址在第 40 位以下有意义，区域按 64 KiB 粒度；混叠只会改变读取顺序，不会损坏数据，但安全性只由注释保证。
- bc2d57a9 是纯经验调参（针对 H100 的并发度）。
- 写回路径假设训练每个 distinct key 只产生一次更新（目的位置互不重叠）；地址在 insert 或 lookup 之后才解析，所以 rehash 不会留下过期目的地址（注释称）。没有确定性模式检查，重复 key 会造成竞争，但训练里 key 唯一。
- mixed-dim：`uniform_value_shape` 门控，不支持；改成按表宽度理论上可行（`table_value_dims`），但现在没有。

## 15. packed digest 哈希探测（c35aa2cb、b957267b、d8d84c07、8dcba720）

**做了什么**
- c35aa2cb：把 `pack_probe_candidates` 和 128 槽探测（`find_slot_128`）从 `cache_eval.cu` 搬到 `table_operation/kernels.cuh`，用于 `table_lookup_kernel` 的 `!EnableOverflow && !CachePrefetch && !BackingRows && bucket.capacity()==128` 情形。读入两个 16 字节 digest 向量（32 个 digest），用字节乘法技巧构造一个打包候选掩码（每个字里匹配在第 0 到 3 位，空槽在第 4 到 7 位），用 `__ffsll` 按顺序遍历候选（探测顺序与 `Bucket::probe` 相同）；在校验 key 的同时对行映射项做 `prefetch.global.L2`。有 score 的命中仍然要拿槽锁。
- b957267b：新增 `find_cache_slot_1024`：一个 warp 每轮覆盖 512 个连续 digest（每个 lane 读一个 16 字节向量 = 16 个 digest），共两轮，用 `__ballot_sync` / `__shfl_sync` 选出最早匹配或最早空槽的 lane；用于 cache 协作路径中 `capacity()==1024` 的情形。
- d8d84c07：把 `find_slot_128` 推广为 `find_packed_slot<Width>`（128 或 1024），用于 `table_lookup_kernel` 里 128 或 1024 槽 bucket 的非协作查找。
- 8dcba720：去掉 `table_lookup_kernel` 里对 `BackingRows` 排除打包探测的条件，让 backing 行解析也走 `find_packed_slot<128|1024>`。

**机制 / 受益场景**
- 用向量比较代替标量循环，减少依赖加载和分支发散。负载因子高（digest 冲突多）时收益更大。适合 128 槽 bucket 加 scored（LRU 或 LFU）淘汰的 HBM 训练 lookup，和 bucket 为 128 或 1024 的 backing 查找。

**限制**
- bucket 容量必须恰为 128 或 1024；digest 为 16 字节向量布局且 bucket 存储对齐；打包掩码的位技巧要求与 `probe` 的顺序一致（包括"带空槽 digest 的 key"的情形）。
- 对齐问题引出了一串修复（见第 25 项）：8dcba720 扩展打包探测后暴露出对齐假设。
- 与维度无关（只涉及 key 表）。

## 16. 每个 warp 探测 4 个 key（165e2718）

**做了什么**
- `table_lookup_kernel` 的协作模式接受任意 `ProbingGroupSize > 1`（原来只有 32）；`find_packed_cache_slot<1024, group>` 与 `cache_warp_find<..., group>` 带上组大小；`lookup.cu` 在 `bucket==1024 && ovf_bucket==3072 && num_total>=4096` 时用 8 lane 一组（一个 warp 同时处理 4 个 key），否则 32 lane。用 `__ballot_sync(mask,stop) & mask` 修复跨组 ballot 泄漏；打包路径要求 digest 16 字节对齐，否则回退到 `cache_warp_find`。

**机制 / 受益场景**
- 每个 1024 槽 bucket 只需 8 个 lane（每 lane 16 个 digest，共 8 波），每个 warp 有更多独立的 bucket 读取在飞，访存并行度更高；大 batch 的 cache 路径受益。

**限制**
- 仅在 bucket 1024、overflow 3072、key 数 ≥ 4096 时启用（作者按 H100 风格的形状调的）；每 lane 16 个 tag 的布局。
- 子 warp 的 ballot 掩码有微妙之处（初稿里就有跨组泄漏的 bug，已修）；需要用非对齐视图测试。
- 与维度无关；bucket 形状需要和我们的 cache 默认配置一致（1024/3072 是 cache 默认，大概率一致）。

## 17. cache 与 backing 探测合并；timestamp 直接写；占用计数跳过工作（4076ce09、56b544ca、ffe8d937）

**做了什么**
- 4076ce09：新增 `lookup_cache_and_backing_rows` kernel，grid 为 `tiles*9` 个 block，每 9 个 block 里 8 个做 cache 探测（8 lane 一组），1 个按"每 key 一个线程"做 backing 探测（`SegmentedBacking`、`BackingRows`），输出 backing 行地址。把 `table_lookup_kernel` 里的主体拆成 `__device__` 函数 `lookup_table_rows`（kernel 变成薄封装）。`prepare_cache_lookup` 用它（经 `lookup_cache_rows` 加 `JointBackingLookup`）替代 `lookup_in_cache` 加 `lookup_backing_values(... needed=cache_miss)`。
- 56b544ca：`GatedTimestamp` 模板标志；设置时探测命中直接写 `*bucket.scores(iter) = score`（overflow 同理），而不是走策略的原子或 CAS 更新；`gated` 从 `_prefetch_cache_path` 传到 `prepare_cache_lookup` 再到 `JointBackingLookup`。
- ffe8d937：`CacheLookupRows` 新增 `sizes` 与 `overflow_sizes`（表本来就维护的每 bucket 占用计数）。在 `GatedTimestamp` 下：若主 bucket 已满（大小 1024），用 `find_packed_cache_slot<..., Full=true>`（不做空槽比较、不在遇到空位时停）；若该表的 overflow bucket 为空，整个 overflow 探测直接跳过。

**机制 / 受益场景**
- 4076ce09：少一次 launch，去掉串行依赖；backing 探测与 cache 探测重叠。代价：现在对所有 key 都探 backing，而不只是 miss（"所有驻留 key 的 backing score 都会被触碰，包括命中"）。9 比 1 的 block 比例是启发式，没有验证。
- 56b544ca：每次命中少一次原子 max 或 CAS；高命中率的大 batch prefetch 受益。
- ffe8d937：常见情形下省掉 3072 槽 overflow 探测，满 bucket 的比较量减半；对 cache 已预热、miss 多的 batch 有效。

**限制**
- 4076ce09 的前提：`deferred_sources`、`!vdims`（uniform）、bucket 1024、overflow 3072、backing bucket 128、key ≥ 4096、两边 score 策略都是 GlobalTimer、backing 与 cache 不互为别名；`lookup_table_rows` 现在有 7 个模板参数，`BackingRows`、`SegmentedBacking`、`GatedTimestamp` 等标志较多，group=8 与 9:1 比例写死。
- 56b544ca：只用于有 `TableAccessGate`、GlobalTimer、联合 kernel；正确性依赖 gate 的语义（注释："反向仍可能丢掉一个 pin"）；对 8 字节 score 的普通存储只有在没有并发写者时安全，没有 gate 时不安全，所以有门控。
- ffe8d937：依赖 gate 期间计数器稳定、1024 打包 bucket；需要占用计数保持精确。
- 与维度无关（key 级），但 4076ce09 的 uniform 门控是显式的，只是其地址计算本身可扩展。

## 18. 满 bucket 的精确复查（d2cd25ea、3221ab6c、7ac31f02）

**做了什么**
- d2cd25ea：`insert_and_evict_body`（探测组 32）在常规 CAS 插入之前，对满 warp 的"耗尽"复查，当 bucket 宽 1024、16 字节对齐且 `bucket_sizes[bucket]==1024` 时，用 `find_packed_cache_slot<1024,32,true>`（每 lane 16 个 tag，无空槽比较）替代 `cache_warp_find<false,true>`。
- 3221ab6c：换成 `full_cache_bucket_contains`：每个 lane 加载两个 16 字节 tag 向量（lane 和 lane+32，即两个 512 字节半区），按物理顺序打包候选标志成 64 位掩码，校验完整 key，`__any_sync`。
- 7ac31f02：把槽下标表达式改写为 `half*512 + lane*16 + word*4 + bit%4`；算术与 3221ab6c 相同，所以是可读性修改加一个覆盖两个半区的测试，diff 里看不出行为修复。

**机制 / 受益场景**
- 对每个 bucket 做严格合并的 1 KiB 读，没有带提前退出的波循环，分支发散更少；cache 在 churn、已预热时有帮助。

**限制**
- bucket 1024、对齐、占用计数等于 1024。与维度无关。

## 19. HBM-direct prefetch 融合与直接初始化；warp 聚合行计数（c40919a3）

**做了什么**
- `_prefetch_hbm_direct_path` 新增快速分支，调用新 kernel `probe_hbm_training`（`table.cu`）：每个 unique key 一个线程，做 table id 查找（对范围二分）、`find_packed_slot<128>` 加行映射、GlobalTimer score 刷新、对 pin 计数 `atomicAdd`，写出 tids/slots/rows/found。之前是 `expand_table_ids_cuda` 加 `_find_keys`（含 score 处理）加 `storage.increment_counter` 等多个 kernel。`unique_table_ids` 现在由探测直接产生并返回。
- `normal_init_hbm_rows`（`initializer.cu`）：insert 分配物理行后，由 normal initializer 通过 `table_ptrs_dev` 直接把权重（Adam 时还把两个 moment 清零）写进每表 value buffer，跳过容量大小的 `init_values` buffer（`host_capacity x max_val_dim`）、initializer 本身与 `store_to_flat`。随机数抽取顺序保持不变（"放置失败的行仍然消耗它们的抽取"）。
- `table_resolve_rows_kernel`：warp 聚合的行分配（`__match_any_sync` 加每表每 warp 一次 `atomicAdd`，sm ≥ 70），而不是每个 key 一次 64 位原子。

**机制 / 受益场景**
- 更少的 launch（探测加 tid 加 pin 合一）；没有容量大小的临时分配，新行少一遍完整写加读；对每表行计数器的争用原子大幅减少。
- 适合：unique key ≥ 4096 的大 batch、HBM 驻留的表、新 key 多（冷启动、低命中率）；warp 聚合的原子对任何有大量 insert 的表都有帮助。

**限制**
- 快速分支要求：有 gate 且不是 `may_grow`、无 admitter、训练、GLOBAL_TIMER、int64 key、`bucket_capacity==128`、`num_scores==1`、有 `rows_` 和 `ref_counter`、无 overflow；kernel 里硬断言宽度 128 的 bucket、words==1。
- 直接初始化还要求：类型恰为 `NormalInitializer`、uniform、fp32、`max_val_dim == max_emb_dim` 或 Adam 时 `3*max_emb_dim`、无 RETAIN_KEY、未设置 `DEMB_DETERMINISM_MODE`。
- 426 行新代码，在第二个地方（`probe_gated_hbm_keys`）重复了 `table_lookup_kernel` 的探测与 score 更新逻辑；Python 里有一长串合取 guard；正确性依赖"调用者持有 gate；key 互不相同；反向只能丢 pin"这些不变量。异常路径正确地回退 pin。
- mixed-dim：探测 kernel 只处理 key，可复用；`normal_init_hbm_rows` 假设所有行共用一个 `dim` 和 `width`（`row*width+col`），mixed-dim 需要每表的 dim 与 width 数组；warp 聚合分配与维度无关。

## 20. 只对被选中的行读 payload（5f9670bb 的 b 部分）

**做了什么**
- `flagged_compact_impl`（`index_calculation.h`）：原来把 `(counting_iterator, payload 字段...)` zip 起来当作 `cub::DeviceSelect::Flagged` 的输入；现在只选位置，payload 字段在写出时通过 `transform_output_iterator`（`GatherSelectedFields`）按位置取。

**机制 / 受益场景**
- 只对被选中的（miss）行读各个 payload 字段，而不是让每一行的每个字段都流过 select，内存遍数按 (1 - miss 率) 缩减。命中率高、batch 大时受益，cache 与 HBM-direct prefetch 都用到。

**限制**
- 字段需为 int64（本来就是）。局部、改动小，与维度无关。

## 21. 序列前向的均匀 D128 gather（e3a53a7f 的 E 部分、b595c224）

**做了什么**
- e3a53a7f：`dynamic_emb_op.cu::load_uniform_sequence_128`：`load_from_flat_table_impl<1>` 在设置了 `entry_of_row` 时（训练序列前向，经 `load_from_flat_by`）有一条快速路径：输出维度 == `max_emb_dim` == 128、fp32、`value_dim >= 128 && % 4 == 0`、输出对齐、int64 索引、`NumRegions == 1`，由新参数 `uniform_value_dim` 传入（仅 uniform 且无 overflow 时设置）。每行 8 个 lane，每个 lane 先加载 4 个 16 字节向量再存，每个 warp 同时有 4 行在飞。
- b595c224：`load_from_flat_by` 原来只在 `not key_index_map.enable_overflow_` 时传 `uniform_value_dim`；现在只要 `uniform_value_shape` 就传（理由："主 slot 与 overflow slot 索引的是同一个每表 value buffer"），使启用了 overflow 的 cache 也走这个专用 gather。

**机制 / 受益场景**
- 合并的 128 字节段加访存并行度，用于序列（非 pooled）embedding 前向里的"unique → 序列"gather（`out[i] = table[rows[reverse[i]]]`），没有额外的内存遍数。

**限制**
- D128 fp32，写死；16 字节对齐。
- b595c224 依赖 overflow slot 的索引确实等同于主 slot 的索引（commit 里这样陈述）。
- mixed-dim：不适用，落到通用 kernel（条件 `output_dim == 128 && max_emb_dim == 128`）。

## 22. 同步序列输出（5f9670bb 的 a 部分、1ed215cc、7879573a）

**做了什么**
- 5f9670bb a：在 `forward` 里，没有排队的 prefetch（"immediate"）、HBM_DIRECT 模式、非 pooling、无 `output_alloc`、无 admission 拒绝、输出 dtype 等于 emb dtype 时，把 `load_from_flat_by` 到稠密序列输出的 gather 放在 `DynamicEmbeddingFunction.apply` 之前、`PrefetchState.gather_sequence` 里发起；Function 复用 `prefetch_state.sequence_output`；`record_stream` 移到 `finally`。
- 1ed215cc：`exchange_cache_storage` 接受 `sequence=(reverse_indices, num_input, tids, miss_mask)`；在有序 host exchange kernel（`exchange_ordered_rows<width, GatherHits>`）里，额外 `2*sms` 个 CTA 在 PCIe 行交换的同时，为"其 unique slot 是 cache 命中"的出现位置拷贝稠密序列输出；exchange 之后 `finish_cache_sequence` 补上原先 miss 的 key。结果 `sequence_output`（`[capacity,128]` fp32）沿 `_prefetch_cache_path` 上传到 `PrefetchState.sequence_output`，前向直接用。`BatchedDynamicEmbeddingTablesV2.forward` 只在 immediate 路径且 guard 严格时才调 `_prefetch(..., gather_cache_hits=True)`。
- 7879573a：条件里加入 `EmbOptimType.EXACT_SGD`（SGD 之外）。

**机制 / 受益场景**
- 1ed215cc：把命中的 gather 与 PCIe 交换重叠，GPU 在等 PCIe 时同时写命中项，少一次前向 gather 的 launch；适合 cache 命中率高、大 batch（≥ 32768 个 indices）、host 驻留 backing 且有 miss 的 cache。
- 5f9670bb a：diff 里没有看到被去掉的 launch，收益不明（可能是临时对象更早释放，或顺序）。

**限制**
- 1ed215cc 的前提很多：CACHING 布局、SGD 或 EXACT_SGD、非 pooled、`common_D==128`、fp32 输入输出、uniform 且 `value_dim==128`、无 admitter、无 `output_alloc`、没有重写默认 `prefetch`、immediate prefetch（没有排队项）、`short_rows` 有序 exchange（宽度 32 个向量）、非 retain；可选分配 OOM 时会静默回退。
- 快照语义：值在 prefetch 时就拷贝，只有在"immediate 路径下 prefetch 与 forward 之间没有任何东西更新权重"时才正确；C++ 持有输出分配，C++ API 的返回元数改了；命中项在 miss 完成之前就被拷贝，依赖 prepare 已经设好 pin（注释说明）。
- 5f9670bb a 给 `PrefetchState` 增加了 `sequence_output` 状态，若批次没有被立即消费会有过期风险（靠 `immediate` 守护）。
- mixed-dim：不适用（128 个 float 写死，`std::get<3/4>(cache_values)==128`）；5f9670bb 用的 `load_from_flat_by` 是通用的，所以兼容。

## 23. 序列梯度的 64 位排序 key（4d123bc6、3c53b346）

**做了什么**
- 4d123bc6：`reduce_grads_impl` 里新增路径，用于序列（非 pooled、`!offs_opt`、`!cache_sgd`）梯度且 num_keys ≥ 65536：把 `(inverse_id<<32)|row` 打包成一个 uint64，只对 key 做基数排序（`SortKeys`，第 32 到 32+end_bit 位，稳定），拆成 `ids` 与 `GradInfo{row,1.0f}`，再调 `LocalReduce::local_reduce`。之前是对（inverse，grad-info）做 `SortPairs`，分开的 key/value 数组，还要一个生成 grad_infos 的 kernel。
- 3c53b346：两阶段 `multi_to_one_reduce` kernel 原来用 `num_vec+1` 作为"空部分和"哨兵，用 `id < num_vec` 判活；当合法的目的 id ≥ `num_vec`（padded id 空间）时会判错。哨兵改成 `index_t(-1)`，判活改成 `!= -1`，kernel2 去掉 `num_vec` 参数。

**机制 / 受益场景**
- 排序每个元素只搬 8 字节，而不是 key（4 或 8 字节）加 value 载荷（GradInfo 8 到 12 字节），少一遍；单位权重变成隐含的。稳定排序保留同一 key 内的行顺序，所以归约顺序保持确定。适合大 batch（≥ 65536 次出现）的序列 embedding。

**限制**
- 仅序列布局、单位权重、计数要能用 int32 表示；只在大 batch 时启用（阈值 65536）。
- 位打包；排好序的 id 复用了 `keys` 的分配（注释提到存在别名）；该 commit 本身没有测试（后续 ce8fe079 补上）。
- 3c53b346 是对已有 reduce kernel 的正确性修复，commit 没有说明直接原因，diff 看不出和 4d123bc6 之间是否有因果。
- 排序与维度无关；`reduce_grads` 的 `out_dim` 在之后处理，只要该路径在按维度处理之前执行就兼容。

## 24. host Adam 的 moment 借用与融合写回（9fb948e8、133b8f84）

**做了什么**
- 9fb948e8：新增 `host_adam_snapshot.py`（`HostAdamSnapshots`、装饰器 `guard_host_adam_call/_backward`）和原生的 `_borrow_host_adam_rows`、`_apply_host_adam_rows`、`visit_host_adam_rows`。对 HOST_ONLY、固定大小、单一所有者、fp32、emb_dim 128、value_dim 384 的 Adam 表，前向的 host lookup（`DynamicEmbStorage.find` ≥ 131072 次请求、无 miss）只把每行的 128 个 float 权重拷进 384 宽的快照张量（经 `transfer_mapped_training_rows` 按地址排序）并保留行描述；反向里 `visit_host_adam_rows<Update>` 读出两个 moment 向量，执行 Adam（`AdamVecOptimizer::update4`），并一次性把权重加 moment 写回 host，于是反向自身的 host gather 与 scatter 以及单独的优化器 kernel 都被跳过。用一把锁、weakref、流标识和图捕获守护来决定何时 `materialize` 或 `disable` 租约（任何 forward、prefetch、load、fill、replay 或 `tables` 访问都会触发）。
- 133b8f84：`HostAdamSnapshots.update` 与 `find` 里加 `DEMB_DETERMINISM_MODE` 检查（物化并回退，不借用）；修复 9fb948e8 的问题：融合路径没有有序语义。

**机制 / 受益场景**
- 前向只需要权重（每行 512 B / 1536 B），moment 的读取被移出前向关键路径，并在一个按 host 地址排序的 kernel 里一次性完成读改写；PCIe 总字节大致不变（读 384 float，写 384 float），所以收益在延迟或重叠，而不是流量。适合 host 驻留 Adam 表、超大 batch。diff 看不出具体收益。

**限制**
- 前提：HOST_ONLY、ADAM、fp32 参数、emb_dim==128 且 value_dim==384、无 pooling、TIMESTAMP score、DISCARD 淘汰、不可扩展、无 admitter 或 output_alloc、仅默认流、不在图捕获下、≥ 131072 次请求、`find` 报告零 miss、非确定性模式。
- 全局可变的租约状态跨 prefetch、forward、backward 共享，许多公共方法里有隐式失效钩子，`tables` 属性有副作用；host 行由一个绕过常规优化器的 kernel 修改（不经 `optimizer.step` 约定，也不更新 score）；单一所有者假设，微妙的流与事件同步（在 capture 模式下 `cudaEventSynchronize`）。
- mixed-dim：不适用（kernel 里写死 128/384，Python 要求 `uniform_value_shape`）。

## 25. 对齐健壮性修复（3d70dc43、8ad5ef82）

背景：打包的 16 字节 digest 加载假设对齐，但字节张量的原始视图只保证 8 字节对齐，"byte views may start 8 bytes into an allocation"。链条：8dcba720（扩展打包探测）→ 165e2718（加 `(digests(0)&15)==0` 的保护）→ f0796681（eval 里的 `packed_digests` 保护）→ 3d70dc43 → 8ad5ef82。

**做了什么**
- 3d70dc43：`LinearBucket::probe` 拆成 `probe_digests<VectorAligned>`；若 `digests(0)` 不是 16 字节对齐，改为加载四个 32 位字而不是 `DigestBuffer` 的 uint4。代价是模板重复，每次探测多一个分支。
- 8ad5ef82：`async_copy_bulk` 在 src 与 dst 不满足 `sizeof(T)*Stride` 对齐时，回退到逐元素的 `__pipeline_memcpy_async`。

**限制**
- 这是正确性修复，不是优化；只有在我们允许对原始存储做切片、并在 8 字节偏移处取视图时才会遇到（例如把 mixed-dim 表合并到同一个字节 buffer 里时就可能）。

## 26. 仅 eval 的优化（不在训练路径上，只列名）

这些都在新文件 `cache_eval.cu`（以及 `_eval_lookup_*`、`dynamicemb_eval_forward`）里，只影响无梯度的推理 lookup，不涉及 prefetch、带 autograd 的前向、反向或优化器：

92d5d755（把 `EvalTier::copy` 的布局保存在寄存器里）、360ebee0（只读 128 槽 HBM 探测的前瞻）、c177043e（从预编码的默认行填 eval miss）、c513e25b（把 HBM digest 匹配打包成有序探测掩码，后被提升到训练路径，即第 15 项）、008b812c（序列 eval 直接探测 mapped host 存储）、7fef6046（unpooled 单层 eval 直接使用 jagged 表边界）、f7cee9c7（混合 dtype 的 hybrid 层保持值转换）、81606630（大序列 lookup 中每个 mapped host embedding 只读一次）、e2951791（unpooled 推理跳过 pooled layout 构建）、a2e755ae（直接按解析出的源地址对 mapped 读取分组）、04d338fe（把表范围与缺失默认值融合进 cached eval，含 sm_90 的 `__launch_bounds__(256,6)`）、6a6db7bc（每个不同的 host embedding 先读入一个最终输出行，再填充重复项）、2ab4ffcb（对 512 字节对齐的序列输出降低 L2 保留，`createpolicy.fractional.L2::evict_first`，sm_80+）、b66a3cd5（cached eval 用 8 lane 打包 digest 探测）、f0796681（大 hybrid eval 中重复 key 复用 mapped 读取）。

与我们这边有关的兼容性提示：
- e2951791 让 unpooled eval 对非 uniform 的 D 抛 `ValueError`，会让 mixed-dim 表无法做 unpooled 推理。
- 81606630 放宽了 `unique_op.cu` 里 `segmented_unique_cuda` 的约束，使 `segmented_range[num_tables]` 可以小于 `num_keys`；这段代码与训练共用。

## 27. 测试与 benchmark 工具

- 只改测试的 commit：7cfa9e48（用带频率 score 的表测外部 admission）、6fe9cab2（有序 exchange 的脏 Adam 状态与不对齐 backing 行）、7051d4c8（交错的 scored cache 探测及其 pin 与标量 lookup 对照）、3d869302（联合探测在 cache 命中、backing 命中、缺失与 padding 段上的验证）、5ba4fafb（两个 prefetch batch 在飞时的 cache timestamp 探测）、bedfc90e（满、回收与 overflow bucket 上的受门控探测）、ce8fe079（紧凑梯度排序在分发阈值前后）。
- 新增测试文件：`test_mapped_training_rows.py`、`test_hbm_sequence_rows.py`、`test_hbm_training_prefetch.py`、`test_host_adam_snapshot.py` 等，`test_cache_prepare.py`、`test_table_operation.py` 等大幅扩充。
- 工具：`benchmark/lookup_bandwidth.py` 加 README 里的 "Lookup bandwidth and speed of light"，`conftest.py` 新增 `--profile lookup-train/lookup-eval` 与 `--lookup-iteration`。做法：用 ncu 抓一次前向的 HBM 与 PCIe 字节，除以未被 profile 的 CUDA event 耗时，得到带宽，再与 H100 上限（HBM 3350 GB/s、PCIe 63 GB/s）比较。

---

## 贯穿多项的共性限制

1. **阈值几乎都是经验值**：4096、32768、65536、131072、524288 个 key 或 victim；grid 取 SM 数的 1/4、1/2、1/8、1/16；24 MiB 的 prefix；9:1 的 block 比例。这些说明作者在哪里看到了收益，但不说明收益有多大。
2. **硬件特化**：`__launch_bounds__(256,6)`（sm_90）、`ld.global.cg`、`createpolicy ... evict_first`（sm_80+）、与 SM 数相关的 grid。看起来是针对一台 H100 主机和它的 host 链路调出来的。
3. **维度特化**：训练路径上大部分快速路径要求 `uniform_value_shape` 加固定字节宽度（256 / 512 / 1024 / 1536 / 2048）。不满足时回退到旧路径，结果正确，但没有加速。只有第 4、7、8、15 到 18、20、23 项以及第 19 项的探测与行计数部分与维度无关。
4. **bucket 形状特化**：容量 128、1024 与 overflow 3072，score 为 1 个字，GlobalTimer。
5. **确定性模式**：多处在设置了 `DEMB_DETERMINISM_MODE` 时直接禁用快速路径（第 5、12、19、24 项）。
6. **gate 依赖**：第 12、17、19 项要求有 `TableAccessGate`。
7. **跨 kernel 不变量只写在注释里**：`deferred_sources`、duplex 的互不相交、所有命中都已 pin、位打包的排序 key。
