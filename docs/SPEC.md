# 接口与数据契约规范（SPEC）

## 1. 核心数据契约

### 1.1 地块候选项（`PlotCandidate`）

| 字段 | 类型 | 说明 |
| --- | --- | --- |
| `plot_id` | `str` | 苗圃地块唯一编号（如 `PLT-YN-001`） |
| `taxon_code` | `str` | 濒危植物拉丁学名编码（如 `ABIES_BESHHUANENSIS`） |
| `nursery_zone` | `str` | 保育苗圃片区标识 |
| `shard_id` | `str` | 微气候分片标识 |
| `survey_ts` | `int` | 野外调研 Unix 秒级时间戳 |
| `soil_ph` | `float` | 土壤酸碱度读数 |
| `chill_hours` | `float` | 冬季累计冷积温小时数 |
| `canopy_ratio` | `float` | 郁闭度比例 |
| `drainage_idx` | `float` | 坡面排水指数 |
| `frost_logit` | `float` | 霜冻安全风险对数几率 |
| `priority_weight` | `float` | 地块保育优先级权重（需大于 0 生效） |
| `is_fallow` | `bool` | 是否休耕轮作地块（为真时零贡献隔离） |
| `is_padding` | `bool` | 是否微批填充占位项（为真时零贡献隔离） |
| `is_sentinel` | `bool` | 是否异常哨兵占位项（为真时零贡献隔离） |

### 1.2 SQLite WAL 持久化表结构（`botanic_wal_db`）

- `botanic_epochs`：`epoch_id`（主键）、`policy_version`（唯一递增策略版本）、`parent_epoch_id`、`status`（`active` / `rolled_back`）、`weights_json`、`grand_score_dec`、`reduction_digest`、`note`、`created_ts`。
- `plot_commits`：`commit_key`（幂等主键）、`epoch_id`（外键）、`policy_version`、`shard_ids_csv`、`plot_count`、`score_dec`、`payload_hash`、`status`（`committed` / `retracted` / `rolled_back`）、`created_ts`。
- `frost_holds`：`hold_id`（主键）、`epoch_id`（外键）、`policy_version`、`shard_id`、`severity`（`quarantined` / `attenuated`）、`reason`、`active`（`0` / `1`）。
- `plot_commit_payloads`：`commit_key`（主键，外键）、`plots_json`（提交时规范去重后的全部有效地块完整字段）、`micro_batch_size`、`season_cutoff_ts`、`plots_sha256`、`created_ts`。撤回重放以该表为唯一事实来源，服务重启后不依赖进程内缓存。
- `retraction_receipts`：`commit_key`（主键，外键）、`epoch_id`、`policy_version`、`receipt_json`（首次撤回的完整结果）、`created_ts`。同一撤回的重试原样返回该回执，不新增检查点版本。

## 2. HTTP API 规范

所有接口返回 `application/json; charset=utf-8`。版本冲突、幂等负载冲突或策略围栏拦截返回 HTTP `409 Conflict`；参数缺失或格式错误返回 HTTP `400 Bad Request`。

### 2.1 `GET /healthz`
返回服务存活状态与当前账本策略版本：
```json
{
  "active_epoch_id": 1,
  "policy_version": 1,
  "service": "endemic_nursery_rank",
  "status": "ok"
}
```

### 2.2 `GET /routes`
返回全部已注册接口的路径、HTTP 方法及摘要。

### 2.3 `POST /api/v1/nursery/commit`
请求体：
```json
{
  "commit_key": "spring_batch_01",
  "season_cutoff_ts": 1767225600,
  "expected_policy_version": 1,
  "micro_batch_size": 3,
  "plots": []
}
```
响应包含 `epoch_id`、`policy_version`、`idempotent_replay`、`accepted_count`、`rejected_future_ids`、`masked_inactive_ids`、`quarantined_shards`、`grand_score_dec`、`weighted_mean_dec`、`reduction_digest`、`top_ranked` 与更新后的四维 `weights`。同一 `commit_key` 且 `payload_hash` 相同重复提交时幂等返回且不重复累计；同一 `commit_key` 携带不同负载返回 `409`。

### 2.4 `GET /api/v1/nursery/epochs`
返回 `active_epoch`、`epochs`、`commits` 与 `active_holds` 完整快照。

### 2.5 `POST /api/v1/nursery/rollback`
请求体：`{"target_epoch_id": 1, "reason": "revert_anomalous_shard"}`。将后续检查点与提交标记为 `rolled_back`，释放后续冻结单，生成严格递增的 `new_policy_version`，并同步重置梯度累积器与霜袋风控策略版本。

### 2.6 `POST /api/v1/nursery/retract`
请求体：`{"commit_key": "late_batch_02", "expected_policy_version": 3}`。将目标提交标记为 `retracted`，并基于 `plot_commit_payloads` 对账本中全部仍为 `committed` 的批次按账本顺序做一次确定性完整重放（因果后规范地块 → 偏移居中标准化 → 霜袋隔离判定 → 30 位成对归约 → 微批梯度与权重步进），写入新的活跃检查点，同时以重放结果整体替换活跃霜袋挂起单。撤回后的 `top_ranked` / `ranked_plots`、四维 `weights`（含 `step_index`）、`grand_score_dec`、`reduction_digest` 与活跃挂起单，必须与“该迟到批次从未上报”的有效批次时间线逐字段一致。

响应在既有 `commit_key` / `epoch_id` / `policy_version` / `idempotent_replay` / `status` / `reconciled_grand_score_dec` / `reconciled_digest` / `remaining_plots` 之外，还返回与 `/commit` 同形的 `top_ranked`（前 5）、完整 `ranked_plots`、`weights`、`quarantined_shards`、`attenuated_shards` 与 `replayed_commit_keys`。

幂等与并发语义：

- 目标键已为 `retracted` 时（包括服务重启后或客户端重放同一原始请求、即使携带的 `expected_policy_version` 已过期），返回 `retraction_receipts` 中首次撤回的原始结果，`idempotent_replay=true`，HTTP `200`，且不新增 epoch / policy version / hold / receipt。
- 首次撤回仍校验 `expected_policy_version` 与当前活跃版本一致，冲突返回 `409`；未知 `commit_key` 返回 `400`。
- 进程内写路径由串行锁线性化；发布事务在 `BEGIN IMMEDIATE` 内重新校验版本并原子完成“标记撤回 + 停用旧挂起单 + 写入新检查点/挂起单/回执”。撤回窗口内已经入库的并发批次若先于发布取得线性化位置，其地块必须出现在新版推荐与权重重放中；之后提交的批次在更新的检查点中正常生效。
- 性能契约：10,000 地块账本上的单次撤回端到端不超过 3 秒，撤回过程额外 tracemalloc 峰值不超过 64 MiB（可用 `python3 -m endemic_nursery_rank.cli retract-bench --items 10000` 探测）。

## 3. CLI 命令契约

- `python3 -m endemic_nursery_rank.cli demo [--dataset PATH]`
- `python3 -m endemic_nursery_rank.cli bench [--items N] [--batches B]`
- `python3 -m endemic_nursery_rank.cli retract-bench [--items N] [--batches B] [--db-path PATH]`
- `python3 -m endemic_nursery_rank.cli fault-replay [--dataset PATH]`
- `python3 -m endemic_nursery_rank.cli serve [--host HOST] [--port PORT] [--db-path PATH]`

## 4. 第二阶段契约预留

- 预留 `GET /api/v1/nursery/taxa/{taxon_code}/history` 接口以支持跨季物候适生趋势查询。
- 预留地块经纬度坐标字段（`lat`、`lon`）与空间分散度权重参数以支持邻接梯田多样性约束。
