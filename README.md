> 本地环境准备见 [RUNNING.md](RUNNING.md)。当前执行环境不提供 Docker，不要先尝试 `docker compose`。

# endemic_nursery_rank

濒危植物迁地保育苗圃地块推荐微批分片聚合与重排等价引擎（Python 3.11 纯标准库实现）。

本项目面向高原山地与喀斯特石灰岩迁地保育苗圃选址场景，提供因果调研季截止过滤、休耕与填充地块零贡献隔离、偏移居中微气候土壤特征标准化、30 位高精度十进制规范成对分片归约、微批排序权重梯度累积、霜袋异常分片衰减隔离以及 SQLite WAL 乐观锁检查点账本。无论候选项按单条流式、任意微批切分、乱序到达、重新分片还是混入休耕/填充地块输入，系统均输出一致的地块适生区重排顺序与精确总分摘要。

## Quickstart

无需安装任何第三方依赖，在 Python 3.11+ 环境直接运行单元测试与命令行诊断：

```bash
# 运行标准库 unittest 全量测试
PYTHONPATH=src python3 -m unittest discover -s tests -p "test_*.py" -v

# 也可通过 pytest 运行
pytest -q

# 运行山地濒危植物样例诊断（输出结构化 JSON）
PYTHONPATH=src python3 -m endemic_nursery_rank.cli demo

# 运行吞吐、P95 延迟与峰值内存基准
PYTHONPATH=src python3 -m endemic_nursery_rank.cli bench --items 400 --batches 4

# 验证万块地撤回的 3 秒 / 64MiB SLA 与重启幂等
PYTHONPATH=src python3 -m endemic_nursery_rank.cli retract-bench --items 10000 --batches 10

# 运行单条/微批/全批/乱序/多分片/填充等价探测与回滚隔离演练
PYTHONPATH=src python3 -m endemic_nursery_rank.cli fault-replay

# 本地启动标准库 HTTP API 服务
PYTHONPATH=src python3 -m endemic_nursery_rank.cli serve --host 127.0.0.1 --port 8080
```

## Architecture & Modules

项目源码位于 `src/endemic_nursery_rank/`，按单向无环依赖划分为 7 个物理独立领域子包与顶层编排入口：

| 子包 | 职责 | 核心不变量 |
| --- | --- | --- |
| `plot_taxon_intake` | 濒危植物苗圃地块候选项切片、因果调研截止与休耕/填充掩码隔离 | 严格拦截超前调研时间戳，休耕/填充/哨兵地块零贡献，输出规范排序与摘要 |
| `microclim_align` | 土壤 pH、冬季冷积温、郁闭度与排水指数偏移居中标准化与霜冻置信加权 | 高基数偏移输入无相减精度丢失，零方差与空苗圃安全兜底，极端霜冻 logit 无溢出 |
| `habitat_shard_sum` | 30 位高精度十进制规范成对分片归约、确定性重排与迟到地块精确撤回 | 单条/微批/全批/乱序/多分片/填充归约摘要一致，迟到地块撤回无浮点漂移 |
| `site_score_accum` | 适生区推荐微批梯度累积、L2 范数裁剪、季节学习率衰减与策略版本围栏 | 不同微批粒度产生一致权重更新，大梯度范数缩放无溢出，过期策略版本直接拒收 |
| `frost_risk_guard` | 霜袋与病害异常分片稳健衰减隔离与极端 logit 移位对数域归一化 | 稳健中位数绝对偏差识别异常分片，极端正负 logit 归一化恒为有限概率分布 |
| `botanic_wal_db` | SQLite WAL 事务账本（`botanic_epochs`、`plot_commits`、`frost_holds`） | `BEGIN IMMEDIATE` 乐观锁防并发覆盖、提交键幂等去重、迟到撤回与回滚版本递增 |
| `nursery_parity` | 6 拓扑等价性验证、跨子包回滚隔离演练与 `tracemalloc` 线性内存探测 | 全量拓扑重排与总分零漂移，回滚隔离过期累积器与策略评估，验证 O(N) 内存伸缩 |

## HTTP API & CLI

`ThreadingHTTPServer` 提供以下 JSON 接口：

- `GET /healthz`：返回服务健康状态、当前活跃检查点编号与策略版本。
- `GET /routes`：列出全部已注册路由与说明。
- `POST /api/v1/nursery/commit`：提交苗圃地块候选项微批，执行因果过滤、标准化、霜袋隔离、高精度归约与 WAL 持久化。
- `GET /api/v1/nursery/epochs`：查询活跃检查点、历史版本链、提交记录与霜袋冻结清单。
- `POST /api/v1/nursery/rollback`：回滚账本至指定历史检查点，严格递增策略版本并清空下游过期梯度缓存。
- `POST /api/v1/nursery/retract`：撤回迟到或失效批次，基于持久化地块负载对全部在役批次做等价重放，重建与“只上报有效批次”一致的精确剩余总分、重排顺序、四维权重与霜冻挂起单；重启后重试同一撤回原样返回首次回执且不新增版本。

详细接口契约与数据模型见 [docs/SPEC.md](docs/SPEC.md)，系统架构与数据流见 [docs/DESIGN.md](docs/DESIGN.md)。

## Phase-2 Extension Roadmap

当前版本聚焦核心微批分片聚合、重排等价与事务检查点管理，后续第二阶段规划三项自然扩展：

1. **跨季物候曲线联合校准**：引入多年度发芽期与开花期观测序列，对多年份适生区权重进行跨季交叉验证。
2. **邻接梯田空间自相关惩罚**：在 `habitat_shard_sum` 重排阶段叠加地块地理坐标邻近度约束，避免同一危地物种苗圃过度集中于单一微地形单元。
3. **土壤墒情传感器增量接入**：支持按微批拉取野外气象站定时回传的土壤含水量与地温窗口，与现有 `botanic_wal_db` 检查点账本协同更新。

## Optional Docker Deployment

如需在独立容器中运行 HTTP API（默认将容器 `8080` 映射至宿主机 `18440`）：

```bash
docker compose up -d --build
curl -s http://127.0.0.1:18440/healthz
docker compose down
```
