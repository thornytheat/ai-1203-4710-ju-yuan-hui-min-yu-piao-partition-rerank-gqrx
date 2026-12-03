> 本地环境准备见 [RUNNING.md](RUNNING.md)。当前执行环境不提供 Docker，不要先尝试 `docker compose`。

# 剧院惠民余票分区重排引擎（`concert_seat_rerank`）

面向城市演艺票务运营专员的纯后端临近开演余票精排与多样性配额重排系统。系统接入临近开演剧院惠民余票池、历史曝光位置倾向模型与价档视线多样性配额，融合时效紧迫衰减、温度校准视线声学精排与 IPS 位置去偏，输出带补贴配额守恒校验与 SQLite WAL 版本台账的推荐排序单。

## 运行环境

- Python 3.11+ 纯标准库实现，无第三方依赖。
- 本地持久化基于 SQLite WAL 模式，HTTP 接口基于 `ThreadingHTTPServer`，容器内监听 `8000` 并通过 `compose.yaml` 映射至宿主机 `18329`。

## 业务子包（7 个独立模块）

1. `showtime_pool_ingest`：余票池接入、混用 `Z` 与 `+08:00` 时区统一归一至 UTC 15 分钟倒计时桶，以及缺失时区/超期/非法定价票据隔离。
2. `seat_bias_estimator`：历史曝光位次倾向估计与 IPS 逆倾向去偏权重版本注册表，通过乐观锁拒绝陈旧版本覆盖。
3. `urgency_decay_model`：临近开演倒计时半衰紧迫度与分区稀缺建模，采用抗极值 `safe_logsumexp`/`safe_softmax` 避免上下溢。
4. `sightline_scorer`：视线与声学特征精排，提供温度缩放置信度校准（降低 ECE）、分布外异常特征拒识（`OOD_REJECTED`）以及变长动态 Padding 批推理一致性保障。
5. `tier_diversity_packer`：时效、视线与惠民折扣三路异构得分的 RRF + 分位数无尺度校准融合、IPS 位置去偏、价档/楼层多样性配额封顶与空集安全评测。
6. `quota_conservation`：采用最大余额法（Hamilton Method）分配惠民补贴预算与席位配额，附带精确守恒断言消除舍入尾差。
7. `boxoffice_trace`：绑定开演倒计时快照摘要、位置倾向模型版本与配额守恒状态的 SQLite WAL 台账及 SHA-256 原子 JSON 导出。

## 常用 CLI 命令

```bash
# 1. 初始化余票池与倾向模型到 SQLite WAL
PYTHONPATH=src python3 -m concert_seat_rerank --db /tmp/boxoffice.db load-pool

# 2. 执行临近开演余票重排、多样性配额打包与补贴分摊
PYTHONPATH=src python3 -m concert_seat_rerank --db /tmp/boxoffice.db rerank --top-k 8

# 3. 运行内置脏数据与算法陷阱自检
PYTHONPATH=src python3 -m concert_seat_rerank --db /tmp/boxoffice.db check-traps

# 4. 使用乐观锁发布新位置倾向版本（传入旧版本将返回 BIAS_VERSION_CONFLICT）
PYTHONPATH=src python3 -m concert_seat_rerank --db /tmp/boxoffice.db publish-bias \
  --expected-version 5 --slot 9 --propensity 0.16 --operator ops_lead

# 5. 导出原子 JSON 台账快照并验证 SHA-256 封条
PYTHONPATH=src python3 -m concert_seat_rerank --db /tmp/boxoffice.db dump-ledger \
  --out /tmp/boxoffice_trace.json

# 6. 启动 HTTP 服务
PYTHONPATH=src python3 -m concert_seat_rerank --db /tmp/boxoffice.db serve --host 0.0.0.0 --port 8000
```

## HTTP 接口说明

- `GET /healthz`：健康检查，返回 WAL 状态与当前位置倾向模型版本号。
- `GET /routes`：列出全部已注册 API 路由。
- `GET /api/v1/pool`：查看当前余票池状态与台账统计。
- `GET /api/v1/runs?limit=10`：查询近期重排运行记录。
- `POST /api/v1/rerank`：触发临近开演余票精排重排并写入台账。
- `POST /api/v1/propensity/publish`：携带 `expected_version` 发布新位置倾向曲线（版本冲突返回 HTTP 409）。
- `POST /api/v1/traps/verify`：触发内置陷阱与边界核验。

## 测试与容器运行

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -p "test_*.py" -v
docker compose up --build -d
```
