> 本地环境准备见 [RUNNING.md](RUNNING.md)。当前执行环境不提供 Docker，不要先尝试 `docker compose`。

# Bamboo Paper Rank（古籍善本修补竹纸帘纹用料检索与精排引擎）

面向古籍善本修补场景的竹纸帘纹与纤维理化特征检索重排引擎，采用纯 Python 3.11 标准库构建。系统对多地域造纸档案分片上的候选修补竹纸微批执行时间窗过滤、光学缺失隔离、大偏移中心化归一化、酸性与色差安全门控、确定性多模式等价特征归约、带梯度裁剪与步长衰减的精排更新，以及 SQLite WAL 版本的乐观锁提交与回滚隔离。

## 本机纯 Python 快速验证与 CLI 探测

项目零第三方依赖，无需容器即可在本机直接执行全量测试与诊断命令：

```bash
# 1. 运行全量单元测试（纯内存/临时目录 SQLite，亚秒级完成）
PYTHONPATH=src python3 -m unittest discover -s tests -p "test_*.py" -v

# 2. 兼容 pytest 执行（若本机已安装 pytest）
PYTHONPATH=src pytest -q

# 3. 端到端古籍修补竹纸精排演示（输出精排 Top-K、对账摘要与隔离记录）
PYTHONPATH=src python3 -m bamboo_paper_rank.cli demo

# 4. 流式微批吞吐与有界内存基准测试
PYTHONPATH=src python3 -m bamboo_paper_rank.cli bench --items 600 --batches 30

# 5. 五模式等价性 + 并发版本回滚故障回放
PYTHONPATH=src python3 -m bamboo_paper_rank.cli fault-replay

# 6. 启动本机标准库 HTTP API 服务（默认端口 18490）
PYTHONPATH=src python3 -m bamboo_paper_rank.cli serve --host 127.0.0.1 --port 18490
```

## 核心子包与职责边界

源码位于 `src/bamboo_paper_rank/`，按严格有向无环依赖划分为 8 个独立业务子包，跨包调用仅通过各自的 `__init__.py`、`contracts.py` 与 `service.py` 暴露接口：

| 子包 | 核心职责 |
|---|---|
| `folio_intake` | 善本修补检索候选微批切分、补齐占位槽位标记、时间窗截止过滤与分片路由 |
| `fiber_norm` | 帘纹/链纹/定量/纤维长度/pH/色差大偏移不变中心化、扫描缺失哨兵隔离与零方差保护 |
| `grain_gate` | 酸性纸张与严重色差硬隔离、基于 MAD 的纤维离群降权及修补安全阈值裁决 |
| `laid_reduce` | 基于精确充分统计量的单条/微批/整批/乱序/分片五模式等价特征与成对精排梯度归约 |
| `paper_ranker` | 精排权重累积、梯度 L2 范数裁剪、步长衰减更新与确定性平局消歧 Top-K 打分 |
| `archive_db` | SQLite WAL 持久化（特征规则版本、模型检查点、幂等提交日志、隔离纸样表、回滚审计表）与回滚隔离；拒绝在途请求覆盖回滚后的生效版本 |
| `rank_audit` | 更新前后排序一致性 SHA-256 摘要、NDCG/RMSE/漂移对账指标、旧版权重缺失时的“复查不停、榜单不交付”裁决与异常批次暂缓 |
| `folio_probe` | 五模式数值等价模糊回放、并发配置回滚脏状态回放、旧版权重缺失裁决回放与 `tracemalloc` 有界内存基准 |

## HTTP 接口说明

服务基于标准库 `http.server.ThreadingHTTPServer` 实现，提供以下 JSON 端点：

- `GET /healthz`：服务存活与数据库状态探针。
- `GET /routes`：列出当前注册的路由与方法清单。
- `POST /api/paper/rank`：提交古籍修补竹纸候选微批执行精排打分、可选权重更新与对账落库。
- `GET /api/paper/profiles`：查询已发布的竹纸特征归一化配置版本与当前活跃检查点。
- `POST /api/paper/rollback`：将活跃归一化配置与精排检查点原子回退到指定历史版本。
- `GET /api/paper/audit`：获取最近提交日志、对账指标与被隔离的异常纸样明细。

更多设计细节与数据契约请查阅 [docs/DESIGN.md](docs/DESIGN.md) 与 [docs/SPEC.md](docs/SPEC.md)。

## 可选容器部署（Docker Compose）

如需在隔离容器中运行 HTTP 服务，可使用项目根目录的单服务编排配置（宿主机端口 `18490`）：

```bash
docker compose up -d --build
curl -fsS http://127.0.0.1:18490/healthz
```
