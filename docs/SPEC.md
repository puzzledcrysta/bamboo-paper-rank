# 数据契约与接口规范（Bamboo Paper Rank）

## 1. 候选修补竹纸记录契约（`FolioCandidate`）

所有进入系统的修补竹纸检索候选样本遵循统一字段规范：

| 字段名 | 类型 | 单位 / 范围 | 说明 |
|---|---|---|---|
| `folio_query_id` | `str` | 非空标识 | 待修补古籍书叶检索请求编号（如 `FOLIO-SONG-001`） |
| `mill_lot_id` | `str` | 非空标识 | 造纸厂/档案库竹纸批次号（如 `LOT-FY-1998-04`） |
| `archive_shard_id` | `str` | 默认 `"shard-default"` | 所属地域档案分片标识 |
| `laid_line_spacing_mm` | `float` | 毫米（mm） | 竹帘帘纹间距；允许存在大偏移光学测微基线 |
| `chain_line_pitch_mm` | `float` | 毫米（mm） | 帘线链纹间距 |
| `basis_weight_gsm` | `float` | g/m² | 纸张定量克重 |
| `fiber_length_mm` | `float` | 毫米（mm） | 竹纤维平均长度 |
| `alkaline_ph` | `float` | pH 0–14 | 纸张酸碱度，古籍修补安全推荐区间 `[6.5, 9.5]` |
| `cie_lab_delta_e` | `float` | ΔE ≥ 0 | 与待修补古籍原纸的 CIE L*a*b* 色差 |
| `expert_match_score` | `float` | 0.0–10.0 | 古籍修复专家标注匹配分（目标标签） |
| `candidate_weight` | `float` | ≥ 0.0 | 候选重要度权重；补齐占位或屏蔽槽位强制为 `0.0` |
| `is_padding_cand` | `bool` | `False` / `True` | 是否为微批对齐填充槽位 |
| `eval_ts` | `float` | Unix 秒时间戳 | 档案入库/评估时间戳，须满足 `eval_ts <= cutoff_ts` |

## 2. 光学扫描缺失哨兵值与零方差约定

- 扫描缺失哨兵集合：`{-999.0, -9999.0, 99999.0}` 以及非有限浮点值（`NaN`、`+Inf`、`-Inf`）。
- 任一特征通道命中缺失哨兵时，对应归一化分量置为 `0.0`，并在 `dropout_channels` 中登记通道名，避免污染均值、方差或精排梯度。
- 当某通道标准差小于保护下界 `1e-9` 时，认为通道退化为零方差，该通道输出稳定 `0.0`，禁止产生除零异常。

## 3. 安全门控与隔离裁决约定

- **酸性纸样隔离**：`alkaline_ph < profile.ph_min` 或 `alkaline_ph > profile.ph_max` 时直接隔离（`safety_factor = 0.0`），原因码为 `ACIDIC_OR_ALKALINE_OUT_OF_RANGE`。
- **高色差隔离**：`cie_lab_delta_e > profile.delta_e_cap` 时直接隔离，原因码为 `COLOR_DELTA_E_EXCEEDED`。
- **多通道扫描缺失隔离**：单个候选缺失通道数 `>= 3` 时直接隔离，原因码为 `SCANNER_DROPOUT_EXCESSIVE`。
- **纤维/帘纹离群降权**：若某有效候选在帘纹、链纹、定量或纤维长度上的稳健偏离超过阈值 `3.5`，按反比衰减因子降权至 `(0.2, 1.0)` 之间，不直接丢弃但限制其对精排权重更新的拉偏。
- **暂缓提交（HOLD）**：当单批次隔离比例超过 `0.6`、梯度裁剪前范数超过紧急上限，或对账校验存在异常漂移时，`rank_audit` 返回 `status = "HELD"`，禁止写入新权重检查点。

## 4. 精排打分与确定性平局消歧

对每个有效候选输出线性精排分：
`raw_score = sum(w[j] * x_norm[j]) + bias`

按 `folio_query_id` 分组并剔除 `is_padding_cand=True` 或被隔离的槽位后，Top-K 排序键固定为：
`(-round(raw_score, 12), mill_lot_id, archive_shard_id)`

确保任意输入排列或分片合并顺序下，同分候选的输出顺序完全确定。

## 4.1 权重归属校验与旧版本缺失裁决

`PaperRankResult` 附带 `weights_verified` 与 `resolution_reason` 两个裁决字段：

- `EXPLICIT_CHECKPOINT` / `ACTIVE_CHECKPOINT` / `PINNED_CHECKPOINT`：有效权重已证实归属于被锁定的配置版本，`weights_verified = True`。
- `EXPLICIT_CHECKPOINT_PROFILE_MISMATCH`：调用方显式传入的检查点与锁定配置版本不一致，`weights_verified = False`。
- `MISSING_PINNED_CHECKPOINT`：锁定的旧配置版本已无对应检查点（旧版权重缺失）。此时**安全复查仍照常执行**（酸性/色差/缺失通道隔离、批次 HOLD 裁决不受影响），但：
  - 不进行权重更新（`next_checkpoint` 与 `update_outcome` 均为 `None`）；
  - 榜单不得作为旧版榜单交付：`rank_audit` 追加原因码 `WEIGHTS_UNVERIFIED_FOR_PINNED_PROFILE`，批次状态置为 `HELD`，禁止提交或推进检查点；
  - `commit_entry.summary` 落库 `weights_verified` 与 `resolution_reason`，供对账审计。

系统处于该状态时不会静默借用其他版本的权重冒充旧版权重。

## 5. HTTP JSON 接口契约

### `POST /api/paper/rank`
请求体示例：
```json
{
  "batch_id": "batch-2026-001",
  "commit_key": "commit-2026-001",
  "cutoff_ts": 1700005000.0,
  "profile_version": 1,
  "expected_revision": 1,
  "apply_update": true,
  "top_k": 5,
  "candidates": []
}
```
返回字段包含 `status`（`COMMITTED` / `REPLAYED` / `HELD` / `SCORED_ONLY`）、`profile_version`、`checkpoint_id`、`weights_verified`、`resolution_reason`、`rankings`、`audit`、`quarantined_count`。

若在途请求在其锁定版本被并发回滚替换后才尝试提交检查点，服务返回 `409` 且 `error = "stale_checkpoint_rejected"`，不改变生效版本或检查点。

### `POST /api/paper/rollback`
请求体：
```json
{
  "target_profile_version": 1,
  "target_checkpoint_id": "ckpt-init-v1",
  "reason": "revert drifting calibration"
}
```
返回回滚后的活跃 `profile_version`、`checkpoint_id`、最新数据库 `revision` 与本次 `rollback_id`。回滚原因在同一原子事务内写入 `rollback_log`，可通过 `GET /api/paper/audit` 的 `rollback_events` 查询。
