# 系统设计文档（Bamboo Paper Rank）

## 1. 业务背景与数值等价目标

古籍善本修补需在各地造纸档案库（如富阳、夹江、连城、铅山等竹纸分片）中，为残损书叶检索最匹配的修补竹纸批次。不同分片的候选竹纸记录可能按单条流式送达、按微批切分到达、因网络重传而乱序到达，或在多区域分片独立汇总后再合并。

系统的核心工程目标：
1. **五模式数值等价**：单条流式、任意大小微批、整批全量、候选乱序以及多档案分片聚合五种执行路径，产出完全一致的特征归约充分统计量、成对与点对组合精排梯度、更新后权重及 Top-K 排序序列。
2. **修补安全边界**：补齐占位槽位（padding）对所有统计与梯度贡献严格为零；晚于评测截止时间的未来档案样本被严格排除；光学扫描缺失哨兵值与零方差通道不引发 `NaN`/`Inf` 传播；强酸性（低 pH）及严重色差纸样在进入权重更新前被隔离。
3. **版本一致与事务隔离**：归一化配置版本与精排权重检查点统一由 SQLite WAL 持久化，批次启动时锁定配置版本，写入时采用乐观锁与幂等提交键，回滚操作通过原子事务隔离历史状态。

## 2. 模块依赖拓扑（严格有向无环图）

```text
Level 0:  archive_db              folio_intake
             │   ▲                     │
             │   └──────────┐          │
Level 1:     └───► fiber_norm ◄────────┤
                      │                │
                      ▼                │
                   grain_gate ◄────────┘
                      │
Level 2:              ▼
                  laid_reduce
                      │
Level 3:              ▼
                 paper_ranker ───► archive_db
                      │
Level 4:              ▼
                  rank_audit ───► archive_db
                      │
Level 5:              ▼
                  folio_probe
```

所有跨子包依赖仅通过各子包的 `__init__.py`、`contracts.py` 与 `service.py` 暴露的契约与服务类交互，杜绝内部私有符号穿透。

## 3. 精确充分统计量与五模式等价原理

设第 $q$ 个善本检索请求下的有效候选竹纸为 $i \in \mathcal{I}_q$，其经过门控后的有效权重为 $w_i \ge 0$（占位与隔离样本 $w_i = 0$），归一化特征向量为 $x_i \in \mathbb{R}^6$，当前线性精排得分为 $s_i = \theta^\top x_i + b$，专家标定匹配分为 $y_i$，残差为 $r_i = s_i - y_i$。

系统同时优化点对加权平方误差与成对序差损失：
- 点对项梯度：$g_{\text{point}} = \sum_{q}\sum_{i \in \mathcal{I}_q} w_i r_i x_i$
- 成对项损失：$\mathcal{L}_{\text{pair},q} = \frac{1}{2}\sum_{i,k \in \mathcal{I}_q} w_i w_k \big((s_i - s_k) - (y_i - y_k)\big)^2$

通过代数展开，成对项关于 $\theta$ 的梯度精确等价于单样本可加充分统计量的函数：
$$g_{\text{pair},q} = 2\Big(W_q \sum_{i} w_i r_i x_i - \Big(\sum_{i} w_i r_i\Big)\Big(\sum_{i} w_i x_i\Big)\Big)$$
其中 $W_q = \sum_i w_i$。

`laid_reduce` 使用基于固定尺度整数（`10^12` 精确标度）的有理/定点累加器累加每条有效候选的 $(W_q, \sum w_i r_i, \sum w_i x_i, \sum w_i r_i x_i, \sum w_i r_i^2)$，并在归约合并时按规范键 `(folio_query_id)` 排序执行结合律与交换律精确相加。因此无论输入按何种微批、顺序或分片切分，最终梯度与损失在浮点位级上严格一致。

## 4. 状态持久化与并发回滚机制

`archive_db` 使用 SQLite WAL 模式维护 5 张核心表：
- `rank_profile_versions`：特征均值、缩放尺度、大偏移基准锚点、安全 pH/ΔE 阈值及单调 `revision`。
- `ranker_checkpoints`：权重向量、偏置、步长计数、参数摘要与活跃标记。
- `query_commit_log`：以 `commit_key` 为主键，防止网络重试引发重复梯度更新。
- `quarantined_lots`：记录被安全门控拦截的酸性或高色差纸样。
- `rollback_log`：与版本切换同一原子事务写入的回滚审计记录（前/后版本与检查点、原因、`revision`）。

所有写路径均包裹在 `BEGIN IMMEDIATE` 事务内：若 `expected_revision` 与数据库当前修订号不符则立即抛出乐观锁冲突错误；回滚至历史版本时同时切换活跃配置与对应检查点，避免中间态读出混用参数。提交检查点前校验其 `profile_version` 与当前活跃配置一致，若在途请求基于已被回滚替换的版本则抛出 `StaleCheckpointError`，杜绝“回滚后的生效版本被在途请求改掉”。回滚原因在同一事务内持久化，保证对账可追溯。活跃检查点查询按 `(step_index DESC, created_at DESC, checkpoint_id DESC)` 单次索引访问，平局确定、版本频繁切换时耗时与峰值内存均不随检查点数量增长。

## 5. 二期演进预留边界

当前版本聚焦离线/在线微批精排的数值确定性与版本事务隔离，同时在架构中预留三处平滑扩展接缝：
1. **非线性交叉特征与多模态显微图像嵌入**：`fiber_norm.contracts.NormalizedCandidate` 保留可扩展的特征通道元信息，后续可在不改动 `laid_reduce` 充分统计量归约协议的前提下接入纤维显微纹理嵌入通道。
2. **跨库房分布式异步分片协调**：`laid_reduce.contracts.ShardPartialAccumulator` 已支持纯字典序列化与幂等合并，二期可直接对接消息队列或远程分片聚合节点，而无需修改 `paper_ranker` 更新逻辑。
3. **动态保守策略与人工复核工作流**：`rank_audit.contracts.AuditVerdict` 与 `archive_db.quarantined_lots` 已区分“暂缓提交”与“单批隔离”，二期可接入修复专家人工复核回写接口以解锁暂缓批次。
