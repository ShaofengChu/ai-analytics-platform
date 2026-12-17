# 工程设计文档（EDD v1.0）：AI-Ready Data Platform & Analytics Agent

**文档版本：** v1.0（融合架构版）  
**适用场景：** 电商经营分析与异常归因（基准数据集：`bigquery-public-data.thelook_ecommerce` + 合成业务文档）  
**开发模式：** 零成本本地/沙箱起步 → 企业级平滑演进；面向 **Antigravity** 分阶段 Agentic 开发优化  

---

## 1. 设计总纲与核心原则

本方案融合了“三层解耦大架构”与极简工程落地思路，核心吸收了以下工程实践：**纯 Python 无框架编排**、**单文件 DuckDB 统一承载检索/缓存/记忆/追踪**、**Power BI 双重校验与观测**、**认证数据产品门禁**以及**单变量 A/B 增量迭代机制**[cite: 4, 5, 6, 8]。

全系统遵循五条不可违背的架构红线：

* **仅暴露认证资产（Certified-Only Surface）：** Agent 禁止访问数仓原始表（Raw/Staging），只能消费带认证标记的 `dbt` Marts 数据产品与 `MetricFlow` 语义层[cite: 8, 9]。
* **上下文是平台元数据的下游产物：** 指标口径、表血缘、数据质量状态、Power BI TMDL 与查询历史均通过自动化流水线编译进上下文层，禁止手工另起一套容易漂移的孤立文档[cite: 8]。
* **零成本硬护栏与确定性缓存：** 所有查询前置 `dry_run` 与字节上限拦截，SQL 结果与 LLM 响应按哈希写入本地缓存，确保反复跑评估集不消耗云端免费额度[cite: 6]。
* **权限与安全贯穿全链路：** 用户身份（身份上下文/ACL 角色）从入口透传至文档检索、元数据过滤与 SQL 执行层，生产环境无缝对接 RLS/CLS 与脱敏策略[cite: 8]。
* **单变量演进与量化门禁：** 每个里程碑只引入一个核心能力，在同一份黄金测试集（Golden Set）上对比指标；未带来准确率、忠实度或延迟收益的模块禁止合入主干[cite: 5]。

---

## 2. 系统总体架构与技术选型

### 2.1 逻辑分层架构

```text
+-------------------------------------------------------------------------------+
| 消费与观测层 (Consumption & Observability)                                     |
| [Chat UI: Streamlit / CLI]  [Power BI: 认证经营看板 & Agent 监控看板]  [定时告警] |
+---------------------------------------+---------------------------------------+
                                        | (User Identity / Role Context)
+---------------------------------------v---------------------------------------+
| Layer 3: Data Analytics Agent (纯 Python 轻量编排，无重框架锁定)                 |
|  [Planner / Router] -> [Sub-agents: SQL分析 | 文档调研 | Python计算] -> [Verifier] |
+---------------------------------------+---------------------------------------+
                                        | (Standard MCP Protocol)
+---------------------------------------v---------------------------------------+
| Tool Gateway: 自建 Python MCP Server (强制权限过滤 / dry_run / 沙箱落盘 / 审计) |
|  [list_certified_assets] [run_metric] [run_sql] [search_context] [sandbox_py] |
+---------------------------------------+---------------------------------------+
                                        |
+---------------------------------------v---------------------------------------+
| Layer 2: Context Engineering (离线编译 + 在线组装)                              |
|  在线运行时: Prefix顺序编排 | Token预算控制 | 结果压缩(Top-N+统计) | Hash缓存    |
|  离线管线与存储 (store/knowledge.duckdb + Git):                                |
|   [Hybrid检索: BM25+Vector] [最小树索引/Wiki] [NetworkX血缘+本体图] [长短期记忆] |
+---------------------------------------+---------------------------------------+
                                        | (CI 自动同步 manifest / TMDL / tests)
+---------------------------------------v---------------------------------------+
| Layer 1: AI-Ready Data Platform (认证数据底座)                                 |
|  [BigQuery Sandbox: dbt Staging(View)->Marts(Table)+Contracts+Freshness]      |
|  [本地 MetricFlow 语义层]  [Power BI PBIP/TMDL]  [合成业务文档: Policies/SOPs]  |
+-------------------------------------------------------------------------------+
```

### 2.2 双轨技术选型矩阵（免费起步 → 生产演进）

| 架构模块 | 免费开发 / MVP 选型 | 生产级平滑演进目标 | 选型与避坑说明 |
| :--- | :--- | :--- | :--- |
| **云端数仓与建模** | BigQuery Sandbox + `dbt Core` | BigQuery 正式项目 + BigLake / Iceberg | Sandbox 存在 **60 天过期、无 DML、10 GiB 存储上限与月 1 TiB 查询额度**，因此 `staging` 必须为 `view`、`marts` 必须为 `table`，禁用 `incremental`/`snapshot`，支持随时 `dbt build` 重建[cite: 4, 5]。 |
| **语义层与 BI 对齐** | 本地开源 `MetricFlow` (Apache 2.0) + Power BI Desktop (PBIP/TMDL) | 托管 Semantic Layer (OSI 标准) + Power BI Service | 托管语义 API 为付费功能，MVP 阶段由 Python 直接调用本地 `MetricFlow` CLI/SDK 编译 SQL[cite: 5]；Power BI 以 dbt 指标为单一真相源，同时作为人工核数基准[cite: 4, 9]。 |
| **统一本地存储与沙箱** | 单文件 `DuckDB` (`store/knowledge.duckdb`) + Parquet | 托管向量库 + 独立隔离微虚拟机沙箱 | 单文件 DuckDB 同时充当文档块存储、暴力余弦检索、查询/LLM 缓存、长短期记忆与评测日志库，大幅降低运维复杂度[cite: 5, 7]。 |
| **检索引擎与知识组织** | `rank_bm25` + `jieba` + 本地 Embedding (`bge-m3`) + `NetworkX` | 混合检索服务 + 托管图/目录 (OpenMetadata / DataHub) | M6 阶段在同一批文档上对“向量 / Markdown 标题最小树索引 / LLM Wiki”做 A/B 对比，避免盲目上重型组件[cite: 5, 6, 9]。 |
| **工具协议层** | 自建 Python `FastMCP` Server | 官方 BigQuery MCP (已 GA) + 企业级 MCP Gateway | 初期自写轻量 MCP Server 可完全掌控 `certified` 过滤、缓存和沙箱落盘逻辑，后期可无缝挂载官方托管 MCP[cite: 5, 9]。 |
| **LLM 与编排层** | 纯 Python (`llm.py` 抽象层) + Gemini API 免费层 + Ollama 兜底 | 模型路由网关 + 容器化多 Agent 服务 | 纯 Python 极易被 Antigravity 维护和单测；免费层输入仅限公开/合成数据，禁止传入真实商业敏感数据[cite: 5, 6]。 |
| **观测与评测** | JSONL → DuckDB → Parquet/CSV → Power BI 监控页 + `pytest` | OpenTelemetry / Langfuse + CI 门禁 | 复用 Power BI 能力，免费构建 Agent 准确率、Token 成本、缓存命中率与延迟看板[cite: 5]。 |

---

## 3. 核心契约与数据模型设计

为了让 Antigravity 在各阶段生成的代码严丝合缝，以下四类核心契约在项目初始化时即锁定，后续迭代只能向后兼容扩展。

### 3.1 AI-Ready 数据产品契约（`dbt` 配置规范）

所有面向 Agent 暴露的 `mart_` 模型必须满足以下三条硬规则：开启模型契约（`contract.enforced: true`）、声明 `certified: true` 元数据、并配置质量测试与最大扫描护栏[cite: 6, 9]。

**`dbt/profiles.yml` 强制安全配置：**
```yaml
ecom_copilot:
  target: dev
  outputs:
    dev:
      type: bigquery
      method: oauth # 或 service-account
      project: "{{ env_var('BQ_PROJECT_ID') }}"
      dataset: ecom_marts_dev
      location: US
      maximum_bytes_billed: 524288000 # 强制单次 500 MB 上限，保护月 1 TiB 免费额度
      threads: 4
```

**`dbt/models/marts/schema.yml` 认证数据产品契约示例：**
```yaml
models:
  - name: mart_order_items
    description: "订单明细级认证宽表，包含营收、成本、毛利与退货状态。Power BI 与 AI Agent 唯一可信数据源。"
    config:
      materialized: table # 适配 Sandbox 无 DML 限制，60 天到期后 dbt build 一键重建
      contract:
        enforced: true
    meta:
      certified: true
      owner: analytics_eng
      domain: ecommerce_core
      allowed_roles: ["analyst", "exec", "ops"] # 供 MCP 工具层做权限过滤
      freshness_sla_hours: 24
    columns:
      - name: order_item_id
        data_type: int64
        tests: [not_null, unique]
      - name: net_revenue
        data_type: numeric
        description: "扣除取消与退货后的净销售额（USD）"
```

### 3.2 单文件 DuckDB 数据库 Schema（`store/knowledge.duckdb`）

所有非数仓持久化数据集中在单个 DuckDB 文件中管理，核心表定义如下：

```sql
-- 1. 非结构化文档切片与向量索引 (M3)
CREATE TABLE IF NOT EXISTS doc_chunks (
    chunk_id VARCHAR PRIMARY KEY,
    doc_path VARCHAR,
    section_path VARCHAR,       -- 供最小树索引使用，如 "退货政策 > 女装特殊条款"
    acl_roles VARCHAR[],        -- 文档访问权限标签
    content TEXT,
    tokens_list VARCHAR[],      -- jieba 分词结果供 BM25 使用
    embedding FLOAT[],          -- 本地 bge-m3 向量
    content_hash VARCHAR,
    updated_at TIMESTAMP
);

-- 2. 确定性缓存表：防止重跑测试消耗 BigQuery 与 LLM 免费额度 (M2)
CREATE TABLE IF NOT EXISTS execution_cache (
    cache_key VARCHAR PRIMARY KEY, -- sha256(cache_type + normalized_input)
    cache_type VARCHAR,            -- 'llm' | 'bq_sql' | 'metricflow'
    response_json JSON,
    bytes_billed BIGINT DEFAULT 0,
    created_at TIMESTAMP
);

-- 3. 长期记忆与已验证黄金查询回流表 (M5)
CREATE TABLE IF NOT EXISTS verified_queries (
    query_id VARCHAR PRIMARY KEY,
    question TEXT,
    intent_type VARCHAR,        -- 'metric' | 'sql' | 'hybrid'
    canonical_sql TEXT,
    metrics_used VARCHAR[],
    question_embedding FLOAT[],
    verified_by VARCHAR,
    created_at TIMESTAMP
);

CREATE TABLE IF NOT EXISTS user_memory (
    memory_id VARCHAR PRIMARY KEY,
    user_id VARCHAR,
    memory_type VARCHAR,        -- 'preference' | 'confirmed_definition'
    content TEXT,
    updated_at TIMESTAMP
);

-- 4. 全链路评测与可观测性日志表，直接导出 Parquet 供 Power BI 读取 (M2-M8)
CREATE TABLE IF NOT EXISTS agent_traces (
    trace_id VARCHAR PRIMARY KEY,
    session_id VARCHAR,
    user_role VARCHAR,
    question TEXT,
    route_intent VARCHAR,
    tools_called VARCHAR[],
    sql_executed TEXT,
    bq_bytes_scanned BIGINT,
    cache_hit BOOLEAN,
    prompt_tokens INTEGER,
    completion_tokens INTEGER,
    latency_ms INTEGER,
    verifier_confidence VARCHAR, -- 'HIGH' | 'MEDIUM' | 'LOW'
    eval_pass BOOLEAN,           -- 跑黄金集时填充
    created_at TIMESTAMP
);
```

### 3.3 统一 MCP Server 工具接口契约（`agent/mcp_server.py`）

Agent 严禁直接实例化 BigQuery Client 或读取本地文件，所有外部交互必须通过以下 6 个标准 MCP 工具完成：

| 工具名 | 引入阶段 | 输入参数（精简） | 返回结构与强制护栏 |
| :--- | :--- | :--- | :--- |
| `list_certified_assets` | M2 | `asset_type`: `"metrics" \| "tables" \| "wiki_index"`, `role`: `str` | 渐进式披露入口。只返回当前 `role` 有权访问且 `meta.certified == true` 的资产名称、一句话描述与最新 `dbt test` 状态。 |
| `run_metric` | M2 | `metrics`: `list[str]`, `group_by`: `list[str]`, `where`: `str?` | 调用本地 `MetricFlow` 编译并执行，返回 `{compiled_sql, row_count, data_preview, summary_stats}`；自动查写 DuckDB 缓存。 |
| `run_sql` | M2 | `sql`: `str`, `reason`: `str` | **四重护栏：** ① 仅允许 `SELECT`（AST 校验禁 DML/DDL）；② 仅允许引用 `certified` 表；③ BigQuery `dry_run` 校验扫描量 `< 500 MB`；④ 强制 `LIMIT 1000`。若结果 >20 行，完整落盘 DuckDB 临时表并只返回 `table_ref + 前 10 行 + 统计摘要`。 |
| `search_context` | M3 / M6 | `query`: `str`, `strategy`: `"hybrid" \| "tree" \| "wiki"`, `top_k`: `int`, `role`: `str` | 按 `role` 过滤权限，返回带 `doc_path` 与 `section_path` 的引用片段；支持在 M6 无缝切换检索后端进行 A/B 实验。 |
| `query_lineage_graph` | M7 | `entity_name`: `str`, `hops`: `int` | 查询基于 `dbt manifest.json` + `ontology.yml` 构建的 `NetworkX` 图，返回指标拆解树、上游表血缘与业务同义词。 |
| `run_python_sandbox` | M4 / M8 | `table_ref`: `str`, `code`: `str` | 在受限本地子进程读取沙箱临时表执行贡献度拆解/相关性计算，返回结构化 JSON 结论与图表路径，避免大明细污染主上下文。 |

### 3.4 运行时上下文组装契约（`agent/context.py`）

每次调用 LLM 必须严格遵守 **Prefix Caching 友好顺序** 与 **Token 预算分配**（以 32K 有效工作窗口为例，避免 Context Rot 与 Lost in the Middle）：

1. **静态前缀区（固定不变，命中缓存，预算 ≤ 15%）：** 系统角色规则、工具路由铁律（“查指标必走 `run_metric`”）、全局术语表摘要。
2. **结构化语义与记忆区（按意图动态加载，预算 ≤ 25%）：** 命中的认证表 Schema / MetricFlow 指标定义、Top-3 相似 `verified_queries`、当前用户的 `user_memory` 偏好、本体拆解路径。
3. **检索证据与沙箱摘要区（高压缩比，预算 ≤ 35%）：** 重排后的文档片段（附带出处）、`run_sql` 压缩后的前 10 行与列统计描述、子智能体返回的精炼结论。
4. **近期对话与当前任务区（动态裁剪，预算 ≤ 25%）：** 最近 3 轮原始对话（超出部分触发摘要 Compaction，历史大工具输出自动裁剪替换为一行引用占位符）+ 当前用户问题。

---

## 4. Monorepo 仓库结构与 Antigravity 协作规范

### 4.1 标准化目录结构

将完整目录提交至 Git，便于 Antigravity 全局索引并按模块增量生成代码：

```text
ai-analytics-platform/
├── AGENTS.md                        # Antigravity 最高优先级工程约束规则
├── Makefile                         # 统一入口：init / dbt-build / sync-ctx / eval / ui
├── pyproject.toml                   # Python 依赖管理 (uv / pip)
├── .env.example                     # BQ_PROJECT_ID, GEMINI_API_KEY, OLLAMA_MODEL
├── docs/
│   ├── EDD_v1.md                    # 本文档
│   └── business_docs/               # 合成业务文档（大促政策、退货规则、复盘、SOP）
│       ├── index.md                 # LLM Wiki 全局目录入口 (M6)
│       ├── policies/
│       └── postmortems/
├── dbt/                             # Layer 1: AI-Ready 数据底座
│   ├── dbt_project.yml
│   ├── profiles.yml                 # 含 maximum_bytes_billed 保护
│   ├── models/
│   │   ├── staging/                 # view 物化，清洗 thelook_ecommerce
│   │   └── marts/                   # table 物化 + contract + meta.certified
│   └── semantic_models/             # MetricFlow 实体与指标定义
├── powerbi/                         # Power BI PBIP 工程与导出的 TMDL 元数据
│   ├── business_dashboard.pbip/     # 经营看板（人工核数基准）
│   └── agent_monitor.pbip/          # Agent 观测看板（直连导出 Parquet）
├── context_engine/                  # Layer 2: 离线编译与上下文运行时
│   ├── sync_metadata.py             # 解析 dbt manifest + TMDL -> DuckDB/Graph
│   ├── lint_context.py              # 校验 Wiki/Docs 与 dbt 口径是否冲突
│   ├── ontology.yml                 # 业务本体、指标归因拆解树、同义词 (M7)
│   ├── lineage_graph.py             # dbt血缘 + ontology -> NetworkX (M7)
│   ├── retrieval/
│   │   ├── chunker.py               # 文档切分与元数据提取
│   │   ├── hybrid.py                # BM25 (jieba) + 向量余弦 + 重排 (M3)
│   │   ├── tree_index.py            # Markdown 标题最小树检索 (M6)
│   │   └── wiki_compiler.py         # LLM Wiki 预编译与增量更新 (M6)
│   └── context_assembler.py         # 静态前缀排布、Token 预算与 Compaction (M4)
├── agent/                           # Layer 3: 纯 Python 数据分析智能体
│   ├── llm.py                       # Gemini 免费层 + Ollama 兜底 + 指数退避 + 缓存
│   ├── guards.py                    # SQL AST 校验、certified 白名单、dry_run 拦截
│   ├── mcp_server.py                # 自建 FastMCP 服务（6 大标准工具）
│   ├── router.py                    # 意图路由（查指标 / 明细下钻 / 文档 / 混合归因）
│   ├── subagents.py                 # SQL 分析员 / 文档调研员 / Python 沙箱隔离 (M8)
│   ├── verifier.py                  # 量级校验、证据链组装与置信度评级
│   └── orchestrator.py              # 主控入口与会话记忆读写 (M5)
├── store/                           # 本地运行时文件（加入 .gitignore）
│   ├── knowledge.duckdb             # 统一检索、缓存、记忆与追踪库
│   └── exports/                     # 定时导出 Parquet 供 Power BI 监控看板读取
├── eval/                            # 评测与回归门禁
│   ├── golden_set.yaml              # 分层黄金测试集（持续增长）
│   ├── run_eval.py                  # 一键跑分并写入 agent_traces
│   └── compare_runs.py              # A/B 实验对比报表脚本
└── app/
    └── streamlit_app.py             # 双栏交互前端（对话证据链 + 图表/SQL 展示）
```

### 4.2 给 Antigravity 的 `AGENTS.md` 核心约束模板

在开工前，先在仓库根目录放入 `AGENTS.md`，防止 AI 编码助手在生成代码时踩坑：

```markdown
# AGENTS.md — 项目开发硬性规范

1. **BigQuery Sandbox 铁律**：
   - `dbt/models/staging/` 必须使用 `materialized='view'`；`dbt/models/marts/` 必须使用 `materialized='table'`。
   - 严禁使用 dbt `incremental`、`snapshot` 或任何 BigQuery DML（INSERT/UPDATE/DELETE/MERGE）。
   - 所有 Python 执行的 BigQuery 查询必须先执行 `dry_run=True`，预估扫描量超过 500MB 时直接抛异常拒绝执行。
2. **零重型框架原则**：
   - Agent 编排层仅使用标准 Python + Pydantic + MCP Python SDK，禁止引入 LangChain/LangGraph 等重型抽象框架。
   - 所有 LLM 调用必须通过 `agent/llm.py` 统一发出，并强制开启 DuckDB 哈希缓存与指数退避重试。
3. **单一真相源与认证白名单**：
   - Agent 只能查询在 `dbt/target/manifest.json` 中标记 `meta.certified == true` 的模型，禁止硬编码表名列表。
4. **测试与提交门禁**：
   - 每次完成一个 Milestone 必须同步更新 `Makefile` 对应目标，并提供可独立运行的 `pytest` 单元测试与验收命令。
```

---

## 5. 分阶段迭代路线图（面向 Antigravity 逐阶段交付）

以下将整个工程拆分为 **9 个高内聚阶段（M1–M8 + 平台加固）**。建议每次只向 Antigravity 下发**单个阶段的上下文与验收目标**，前序阶段未通过验收门禁前不进入下一阶段[cite: 5, 6]。

### M1：AI-Ready 数据底座与认证数据产品（Base Platform）
* **范围：** 搭建 BigQuery Sandbox 连接与 `dbt` 项目；基于 `thelook_ecommerce` 构建 `stg_orders`、`stg_order_items`、`stg_products`、`stg_users`（View）与 `mart_orders`、`mart_order_items`、`mart_customer_cohort`（Table）；补齐 `schema.yml` 字段描述、基础 `tests`、`contract.enforced: true` 及 `meta.certified: true`；搭建 1 页 Power BI 经营看板并存为 PBIP 格式[cite: 6, 9]。
* **Antigravity 交付物：** `dbt/` 完整骨架、`Makefile` 的 `dbt-build` 目标、`powerbi/business_dashboard.pbip`。
* **验收门禁（DoD）：** `dbt build` 100% 通过（所有测试与契约无报错）；确认 60 天过期后删除表再执行 `dbt build` 可完整恢复[cite: 5, 6]；Power BI 看板能无报错刷新出核心 GMV 与退货率。

### M2：本地语义层、受控 Text-to-SQL 与黄金测试集基线
* **范围：** 编写 `dbt/semantic_models/` 定义 6–8 个核心指标（GMV、净营收、退货率、毛利率、客单价、复购率）并打通本地 `MetricFlow`；实现 `agent/llm.py`（Gemini 免费层 + Ollama 兜底 + 缓存）、`agent/guards.py`（只读 AST 校验 + certified 白名单 + `dry_run` + 自动纠错重试）、`context_engine/sync_metadata.py`；建立首批 30 题 `eval/golden_set.yaml`（纯查数与指标题）[cite: 5, 6]。
* **Antigravity 交付物：** `dbt/semantic_models/`、`agent/llm.py`、`agent/guards.py`、`eval/golden_set.yaml`、`eval/run_eval.py`。
* **验收门禁（DoD）：** 30 题黄金测试集执行成功率 ≥ 85%，核心指标计算结果与 Power BI 看板 100% 精确一致[cite: 6]；故意构造 `DELETE` 语句或全表超限扫描时被 `guards.py` 100% 拦截；二次重跑评测时缓存命中率 100%、BigQuery 扫描量为 0[cite: 6]。

### M3：非结构化知识摄取与混合检索（Hybrid RAG）
* **范围：** 创建 8–10 份贴合 `thelook_ecommerce` 数据的合成业务文档（如大促满减政策、女装尺码变更公告、物流商切换说明、指标口径变更史、历史复盘）[cite: 4, 7]；实现切片与元数据提取、DuckDB 存储、BM25（`jieba`）+ 本地向量（`bge-m3`）混合检索、轻量重排与带来源引用的回答生成；在黄金集扩充 15 道文档问答题[cite: 5, 6]。
* **Antigravity 交付物：** `docs/business_docs/`、`context_engine/retrieval/chunker.py` & `hybrid.py`。
* **验收门禁（DoD）：** 文档题 `recall@5 ≥ 0.85`，回答忠实度（每条业务结论必须带正确文档路径与章节引用）≥ 90%[cite: 6]。

### M4：统一 MCP 封装、意图路由与运行时上下文组装
* **范围：** 将 `list_certified_assets`、`run_metric`、`run_sql`、`search_context` 与 `run_python_sandbox` 统一封装进 `agent/mcp_server.py`[cite: 6, 7]；实现 `agent/router.py`（区分指标查数、明细下钻、纯文档、混合归因）与 `context_engine/context_assembler.py`（固定 Prefix 顺序、Token 预算配额、查询结果 >20 行自动落盘 DuckDB 临时表并只返回 Top-10 + 描述统计）[cite: 6]；扩充 15 道“数据+文档”混合归因题。
* **Antigravity 交付物：** `agent/mcp_server.py`、`agent/router.py`、`context_engine/context_assembler.py`、`agent/orchestrator.py`。
* **验收门禁（DoD）：** 混合归因题（如“上月某品类退货率异常原因是什么”）能自动联动 `run_metric` + `run_sql` + `search_context` 并给出正确因果链；返回 500 行明细的查询不会导致主 Prompt Token 异常暴涨。

### M5：长短期记忆、查询回流与上下文口径 Lint
* **范围：** 在 DuckDB 实现会话状态（含超长对话自动 Compaction）与 `user_memory`（用户汇报偏好与已确认业务口径）；实现反馈闭环接口：用户点选“确认正确”的查询自动写入 `verified_queries` 表并在后续提问中作为动态 Few-shot 召回[cite: 6, 9]；实现 `context_engine/lint_context.py`，自动比对 `docs/business_docs/`、Power BI TMDL 与 `dbt manifest.json` 的指标口径冲突。
* **Antigravity 交付物：** `context_engine/lint_context.py`、`verified_queries` 读写链路与记忆模块。
* **验收门禁（DoD）：** 写入 10 条 `verified_queries` 后重跑 M4 同款复杂测试集，SQL 一次通过率与平均响应速度较 M4 产生可量化提升[cite: 6]；故意在文档中写入错误指标公式时，`lint_context.py` 能准确告警。

### M6：知识组织三方 A/B 实验（Vector vs. 最小树索引 vs. LLM Wiki）
* **范围：** 对同一批 `docs/business_docs/` 实现另外两种组织形态：① `tree_index.py`（模仿 PageIndex 思路，直接解析 Markdown 标题层级生成目录树并由 LLM 推理定位章节，避免建索引时消耗高额免费 LLM 额度）；② `wiki_compiler.py`（Karpathy LLM Wiki 思路：将原始资料预编译为带交叉链接与 `index.md` 的合成页面，并支持增量更新）[cite: 6]。
* **Antigravity 交付物：** `tree_index.py`、`wiki_compiler.py`、`eval/compare_runs.py`。
* **验收门禁（DoD）：** 在同一批黄金集上跑完三组 A/B 对比，输出准确率、忠实度、Token 消耗与延迟四维对比表；**只将实测胜出的组合策略设为默认配置**，其余作为可插拔实验项保留[cite: 5, 6]。

### M7：业务本体、血缘知识图谱与多跳推理
* **范围：** 编写 `context_engine/ontology.yml`（定义核心实体关系、净毛利/退货率归因拆解树、业务同义词）；实现 `lineage_graph.py`，自动合并 `dbt manifest.json` 表/列级血缘与 `ontology.yml` 生成 `NetworkX` 有向图，并通过 `query_lineage_graph` MCP 工具暴露；在黄金集新增 10 道跨表血缘与多跳归因题（例如“这个指标依赖哪些底层表？如果某仓库延迟会影响哪几个核心指标？”）[cite: 6]。
* **Antigravity 交付物：** `context_engine/ontology.yml`、`context_engine/lineage_graph.py`。
* **验收门禁（DoD）：** 10 道多跳血缘与因子拆解题准确率较 M6 基线显著提升，图谱构建随 `make sync-ctx` 全自动更新。

### M8：多智能体隔离、校验器与观测闭环上线
* **范围：** 将主控逻辑拆分为独立上下文窗口的子智能体：`SQL Analyst`（隔离多轮 SQL 纠错噪音）、`Doc Researcher`（隔离长文档翻查）、`Python Sandbox Analyst`（隔离统计计算与图表绘制），并新增 `agent/verifier.py` 对最终答案进行量级检查、证据链核验与置信度（HIGH/MEDIUM/LOW）评级[cite: 6]；打通 `agent_traces` 导出 Parquet 至 `powerbi/agent_monitor.pbip` 监控看板；搭建 `app/streamlit_app.py` 交互界面并接入 GitHub Actions 轻量 CI 回归[cite: 5, 6]。
* **Antigravity 交付物：** `agent/subagents.py`、`agent/verifier.py`、`app/streamlit_app.py`、`powerbi/agent_monitor.pbip`。
* **验收门禁（DoD）：** 连续 10 轮深度追问下主窗口 Token 保持平稳无降智；每条输出强制附带可展开的 SQL、指标口径、文档出处与置信度；Power BI 监控页能可视化呈现历史每次迭代（M2→M8）的准确率与成本曲线。

### M9（演进扩展）：平台治理加固与多域规模化
当单域闭环稳定并准备向真实团队或生产环境推广时，按需开启以下加固项（架构零重写）[cite: 9]：
* **权限穿透：** 将模拟 `role` 参数替换为真实企业 SSO/IAM 身份，对接 BigQuery 行级/列级安全策略（RLS/CLS）与敏感字段脱敏[cite: 8, 9]。
* **平台元数据升级：** 将 `dbt manifest.json` 本地同步升级为 OpenMetadata / DataHub，接入定时数据新鲜度告警与查询历史日志挖掘（自动发现高频未建指标的需求）[cite: 8, 9]。
* **MCP 与多域扩展：** 评估直接挂载官方 GA 版 BigQuery MCP Server[cite: 9]，引入第二个业务域（如营销投放或供应链库存）验证语义层复用与分用户成本配额治理[cite: 9]。

---

## 6. 评估飞轮与双用途 Power BI 观测设计

为了防止 Context Engineering 陷入“凭感觉调 Prompt”的泥潭，系统把**评测集**与**Power BI 观测**作为与业务代码同等重要的一等公民。

### 6.1 黄金评测集规范（`eval/golden_set.yaml`）

```yaml
- id: Q001
  stage: M2
  intent: metric
  role: analyst
  question: "2024年第四季度各商品大类的净营收和退货率分别是多少？"
  expected_tools: ["run_metric"]
  expected_metrics: ["net_revenue", "return_rate"]
  reference_sql: "SELECT category, ... FROM ecom_marts_dev.mart_order_items ..."
  tolerance_pct: 0.01 # 允许 0.01% 浮点误差

- id: Q046
  stage: M4
  intent: hybrid_attribution
  role: ops
  question: "为什么上个月女装品类退货率明显升高？请结合业务政策说明。"
  expected_tools: ["run_metric", "run_sql", "search_context"]
  must_cite_docs: ["docs/business_docs/policies/womens_sizing_change.md"]
  required_facts: ["尺码表调整", "特定 SKU 退货占比"]
```

### 6.2 Power BI 双看板体系

1. **业务认证看板（`business_dashboard.pbip`）：** 直连 BigQuery `mart_` 表，提供月度 GMV、净营收、毛利率、退货率趋势。开发测试期间，AI 算出的任何关键数字均可与看板一键比对，杜绝“逻辑看似合理但口径全错”的隐性 Bug[cite: 4, 6]。
2. **Agent 工程观测看板（`agent_monitor.pbip`）：** 直连 `store/exports/agent_traces.parquet`，核心监控 5 项工程指标——**分意图执行准确率**、**文档引用忠实度**、**单次问答平均 Token 与延迟**、**BigQuery 累计扫描量与缓存命中率**、以及 **M2–M8 各版本迭代回归趋势**[cite: 4, 5]。

---

## 7. 在 Antigravity 中启动开发的执行清单

建议按以下四步在 Antigravity 中直接冷启动项目，避免一次性生成过多失控代码：

1. **初始化仓库与规则：** 在 Antigravity 新建工作区 `ai-analytics-platform/`，先将本文档保存为 `docs/EDD_v1.md`，并将第 4.2 节内容保存为根目录 `AGENTS.md`。
2. **锁定环境与凭证：** 申请免绑卡 BigQuery Sandbox 项目与 Gemini API Free Key，本地安装 `uv`、`dbt-bigquery`、`duckdb` 与 `Ollama`（拉取一个本地兜底模型如 Qwen/Llama），配置 `.env`。
3. **逐阶段下发指令：** 每个阶段给 Antigravity 下发统一结构的任务指令——`“请阅读 docs/EDD_v1.md 中的第 3 节契约与 M1 目标，严格遵守 AGENTS.md，仅实现 M1 所需代码、Makefile 目标与验收测试，完成后运行验收命令并汇报结果。”`
4. **严守门禁不跳步：** 只有在当前阶段 `make eval` 达到 DoD 且结果写入 `agent_traces` 后，再提交 Git Tag（如 `v0.1-m1`）并进入下一个里程碑。
