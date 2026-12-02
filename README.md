# 纸盒封签压合组合

白岸馆藏装帧车间的纯后端工作流。由压合试片记录驻留秒数、含湿量和纸张克重，校验联合项能否解释剥离力。发布组合强度估计和弱封签复核名单，供包装工艺小试。

## 本机启动

```bash
cp .env.example .env
docker compose up -d --build --wait
curl --fail http://127.0.0.1:18233/healthz
curl --fail http://127.0.0.1:18233/api/workflow
```

直接访问 API 使用端口 19233，通过网关使用 18233，PostgreSQL 映射至 17733。所有对外端口绑定到回环地址。`/openapi.json` 提供请求与响应结构。Redis、PostgreSQL、API、后台作业和 Nginx 网关各自带健康检查。

首次启动会按 `SEED_DEMO=true` 准备 `seal-coupon-p02.csv` 的合成观测及三种角色。可在容器里执行 `docker compose exec -T backend python -m scripts.seed_demo` 重跑装载。密码 `Local-seal-2026!` 仅供本地演示。非演示部署应设置独立的 `JWT_SECRET` 和 `POSTGRES_PASSWORD`，禁用 `SEED_DEMO`，并按部署环境配置 TLS。手工清理使用 `docker compose down`。只有明确要清除本地数据时才加 `-v`。

| 用户 | 角色权限 |
|---|---|
| analyst | 导入观测、提交计算、浏览并下载已发布产物 |
| reviewer | 审核门槛、记录最终结论、读取审计、下载已发布产物 |
| reader | 查看观测、运行摘要和已发布产物 |

## 按班次交接

1. 分析员在 08:30 从 `POST /api/auth/login` 获得令牌。
2. 值班员通过 `GET /api/seal-coupons` 定位 `seal-coupon-p02.csv`。自有批次通过 `POST /api/seal-coupons` 以名称和 JSON 行导入。CSV 文件通过 `POST /api/seal-coupons/csv?name=<文件名>` 上传，请求类型为 `text/csv`。
3. 通过 `POST /api/runs` 提交 `dataset_id` 及可选 `parameters`。重复请求复用 `Idempotency-Key`。
4. 运行从 `queued` 进入 `running`，最终保存 `succeeded` 或 `failed`。使用 `GET /api/runs/{id}` 获取结果。通过 `GET /api/runs/{id}/triage` 分页取得待复核项。
5. 审核员检查 多项式交叉项 指标 `interaction_gain`。门槛为 ≥ 0.05，低质量输出只能拒绝。
6. 审核员向 `PUT /api/runs/{id}/review` 写入 `approve` 或 `reject` 及说明。
7. 下游从 `GET /api/runs/{id}/release` 取带输入 SHA-256 的发布清单，并从同前缀的 `release.csv` 获取观测级或特征级交付。

登录请求样例

```bash
curl --fail http://127.0.0.1:18233/api/auth/login \
  -H 'Content-Type: application/json' \
  -d '{"username":"analyst","password":"Local-seal-2026!"}'
```

后续请求需提供 `Authorization: Bearer <access_token>`。读接口使用 `limit`、`offset` 分页。数据名称在同一工程内唯一，重复上传相同内容返回同一批次 ID。

## 盲场封存评审（岭系数候选）

反复在同一批留样上调整 `ridge_alpha` 容易把留样“试熟”。新增的盲场子系统把候选系数、训练片/盲样分组和预测先封存，再揭盲评选，规则与上述交接门槛一致。迁移 `003_blind_sessions.sql` 随启动自动安装，网关与端口不变。

一场（`blind-session`）的固定流程：

1. **预定候选与分组**：分析员 `POST /api/blind-sessions` 提交 `dataset_id`、有序 `candidate_alphas`（1–12 个，取值 0.01–20，互不重复）、`training_ids` 与 `blind_ids`。两组必须都是批次内存在的 ID 且**不重合**；所有候选共用同一份训练片和同一份盲样。`gain_line` 缺省为 `0.05`，即团队原有的 `interaction_gain` 增益线（`decision.RULE`），建场时固定，揭盲后不得移动。可带 `Idempotency-Key` 去重；`code` 可省略，自动生成 `BS-XXXXXXXXXX`。
2. **预测封存**：分析员 `POST /api/blind-sessions/{id}/seal`。服务对每个候选在同一训练片上拟合多项式交叉项模型、对同一盲样出预测，逐候选写入 `blind_candidate_seals`，并对规范化预测计算 SHA-256 封存哈希；全部候选封齐后场次转为 `sealed`。重复调用只复用已封候选与原哈希，**中断续跑不重复封存**。
3. **揭盲与评选**：值班员 `POST /api/blind-sessions/{id}/unblind`（reviewer）。未封齐返回 `409 not_sealed`；封齐后才公开盲样实测，逐候选计算盲样 MAE、线性基线 MAE 与 `interaction_gain`。仅 `interaction_gain >= gain_line`（过原增益线）的候选入围，从中选盲样 MAE 最低者；并列时依次按 `ridge_alpha`、预定顺序裁决。无候选过线时结论为 `no_candidate_passes_gain_line`，不强行选定。重复揭盲幂等返回同一份依据。
4. **共用盲样与换样重算**：盲样池 `blind_samples` 以“数据集校验和 + 观测 ID”的哈希为全局键，可被多场共用。一场揭盲后，其他**已封齐**的场照常揭盲评审；**未封齐**且面板触及已揭盲样本的场会被标记 `blind_stale`，封存返回 `409 rebase_required`。分析员调用 `POST /api/blind-sessions/{id}/rebase`，系统用同批次内未揭盲、不在训练组的券按固定顺序确定性替换受影响样本，面板版本加一、旧封存置 `superseded` 留痕，替换券同时登记进共享盲样池，然后重新封存计算。已 `sealed/revealed` 的场禁止换样。
5. **按场回读依据**：任意登录角色 `GET /api/blind-sessions/{id}/decision` 返回分组与数量、数据集 SHA-256、按确认顺序排列的账本（`seq/action/操作者/时间/明细`）、各候选封存哈希与预测、揭盲后的逐候选指标与逐样本误差，以及最终入选理由。`GET /api/blind-sessions?state=...&limit&offset` 列表，`GET /api/blind-samples` 查看共享盲样池的封存/揭盲状态。

并发的封存与揭盲在同一 PostgreSQL 事务级咨询锁上排队，确认账本使用 identity 序列，因此并发操作按**提交确认顺序**裁决，不会出现“未封齐先揭盲”或重复封存。写接口仍受 Redis 配额约束，角色权限与既有工作流一致（analyst 建场/封存/换样，reviewer 揭盲，reader 只读回读）。

命令行交接（在 `backend/` 下，配置好 `DATABASE_URL`、`REDIS_URL`、`JWT_SECRET`）：

```bash
python -m scripts.blind_review create --dataset seal-coupon-p02.csv \
  --code BS-DEMO-01 --alphas 0.1,0.5,1.0 --blind-count 30
python -m scripts.blind_review seal BS-DEMO-01
python -m scripts.blind_review unblind BS-DEMO-01
python -m scripts.blind_review readback BS-DEMO-01 --format table
python -m scripts.blind_review rebase BS-DEMO-01 --reason "shared sample opened"
python -m scripts.blind_review list
```

`backend/tests/` 内含协议纯领域测试（无需服务）以及基于真实 PostgreSQL/Redis 的流程与 HTTP 测试（服务不可用时对应用例自动跳过）：`cd backend && pytest tests/ -q`。

## 观测与算法

每行均需提供批次内唯一的 `id`。范围、参数默认值和错误由 `/api/workflow` 与 API 共同约束。

| 字段 | 输入范围 |
|---|---|
| `dwell_s` | 0.5–12 |
| `humidity` | 20–85 |
| `stock_gsm` | 50–400 |
| `peel_n` | 0–40 |

调优字段为 `ridge_alpha`。可查阅 `backend/src/domain/algorithm.py` 中的拟合、指标和导出字段。`fixture.py` 固定模拟数据随机种子，作业保存输入哈希及算法参数。演示数据用于验证代码和交接流程，门槛为该模拟团队的验收设置。

## 源码

- `backend/src/domain/` 定义观测、算法、复核门槛和样本。
- `backend/src/domain/blind.py` 实现盲场协议：候选/分组校验、封存哈希、候选拟合与增益线遴选、揭盲后换样。
- `backend/src/routes/blind.py`、`schemas/blind.py`、`services/blind.py`、`models/blind.py` 分别处理盲场 HTTP、结构、业务裁决与持久化。
- `backend/migrations/003_blind_sessions.sql` 新增场次、候选封存、确认顺序账本和共享盲样池。
- `backend/scripts/blind_review.py` 提供建场/封存/揭盲/换样与按场回读评选依据的命令行交接。
- `backend/tests/` 覆盖盲场协议规则、跨场共用/换样/续跑/并发裁决与 HTTP 流程。
- `backend/src/routes/`、`schemas/`、`services/`、`models/` 分别处理 HTTP、数据结构、业务和查询。
- `backend/src/worker.py` 执行后台任务。PostgreSQL 保存队列和领取租约，Redis 加速唤醒并执行请求配额。
- `backend/migrations/` 保存数据库约束。角色、作业状态及审核枚举同时见 `backend/src/enums.py`。

本地开发可在宿主机运行 Python 3.11。安装 `backend/requirements.txt` 并设置 `DATABASE_URL`、`REDIS_URL`、`JWT_SECRET` 后，在 `backend/` 执行 `uvicorn src.app:app` 及 `python -m src.worker`。也可以直接通过 Compose 验证完整工作流。

License: MIT
