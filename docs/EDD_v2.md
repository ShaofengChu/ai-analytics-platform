# 工程设计文档（EDD v2.0）：AI-Ready Data Platform & Analytics Agent

**文档版本：** v2.0（生产级开源直上 · 日英双语优化版）  
**适用场景：** 跨国电商经营分析与异常归因（基准数据集：`bigquery-public-data.thelook_ecommerce` + 日/英合成业务文档）  
**开发模式：** 生产级开源组件零迁移起步 + 云端免费额度硬顶锁死；面向 **Antigravity** 分阶段交付优化  

---

## 0. v1.0 → v2.0 核心架构选型变更摘要

本次重构彻底剔除“先写玩具过渡、未来再重构迁移”的债务，落实**生产级开源直上**、**日英双语检索优先**与**BigQuery 正式免费层**三大原则：

| 变更模块 | v1.0 原选型 | v2.0 新选型（生产级开源直上） | 变更理由与工程收益 |
| :--- | :--- | :--- | :--- |
| **云端数仓** | BigQuery Sandbox（无 DML、60 天过期） | **BigQuery Always-Free Tier**（绑结算账号 + 每日硬配额锁死）<br>*零绑卡开源平替：`DuckDB + Apache Iceberg + MinIO`* | 解除 60 天过期与无 DML 枷锁，完整解锁 dbt `incremental`、`snapshot` 与正式表治理；同时用 GCP 自定义配额物理锁死 $0 账单。 |
| **混合检索与分词** | DuckDB 暴力余弦 + `rank_bm25` + `jieba`（中文） | **Qdrant (Docker)** + **SudachiPy（日文形态素）** + 英文词干归一化 + **Gemini Embedding 免费层** | 彻底去除中文专用组件；Qdrant 原生支持 Dense + Sparse BM25 + RRF 融合与 Payload ACL 权限过滤，开发即生产。 |
| **状态、缓存与记忆库** | 单文件 DuckDB 兼职所有存储 | **PostgreSQL (Docker)** 承接状态/缓存/记忆；**DuckDB** 回归纯分析沙箱 | 避免 DuckDB 单写锁与非事务场景短板；PostgreSQL 原生支撑 LangGraph 持久化 Checkpointer 与高并发读写。 |
| **本体与血缘图谱** | 内存版 `NetworkX` | **Neo4j Community Edition (Docker)** | 原生 Cypher 多跳图查询与可视化，直接对接 dbt 血缘与业务本体（Ontology），零重构平滑上线。 |
| **LLM 与编排框架** | 纯 Python + Gemini 免费层 + Ollama 兜底 | **LangGraph (MIT)** + **仅 Gemini API 免费层**（分层模型路由 + 令牌桶限流 + Postgres 缓存） | 彻底移除 Ollama 本地部署负担；直接采用工业级状态机框架 LangGraph，原生支持子智能体隔离、Compaction 与人工审批流。 |
| **MCP 协议网关** | 全部手写 `FastMCP` | **Google `MCP Toolbox for Databases`** + **`dbt-mcp`** + 轻量自建 `context-mcp` | 复用官方生产级开源 MCP Server 接管 BigQuery 与 dbt 交互，自研代码量削减 60%。 |
| **元数据与可观测性** | 手搓 JSONL + 本地脚本 | **Langfuse (MIT 自托管)** + **OpenMetadata (Apache 2.0)** + Power BI 监控看板 | 一步到位获得生产级 LLM Trace、Dataset 评测集、Prompt 版本管理与企业级数据血缘目录。 |

---

## 1. 设计总纲与核心架构红线

全系统遵循五条不可违背的工程红线：

1. **开发即生产（Zero-Rewrite OSS）：** 凡是生产级目标本身开源免费（如 Qdrant、PostgreSQL、Neo4j CE、LangGraph、Langfuse、OpenMetadata、MCP Toolbox），全部在开发期通过模块化 `docker-compose.yml` 直接启用，杜绝过渡期抛弃型代码。
2. **仅暴露认证资产（Certified-Only Surface）：** Agent 禁止直接读取 Raw/Staging 层原始表，只能消费带 `certified: true` 认证标记的 `dbt` Marts 数据产品与 `MetricFlow` 语义层。
3. **零费用物理硬锁死（Zero-Bill Hard Cap）：** BigQuery 账号级每日查询配额与代码级 `dry_run` 双重锁死，确保月查询量绝不超过 1 TiB 免费线、存储不超过 10 GiB 免费线；Gemini API 免费层强制前置确定性哈希缓存与速率控制，且**严禁输入真实商业敏感数据**（仅限公开数据集与合成日/英业务文档）。
4. **日英双语检索工程化：** 所有文档切片、形态素分析、同义词归一化与嵌入检索均以 **Japanese（JA）+ English（EN）** 混排企业场景为一等公民设计，特别针对日文无空格分词、全半角与长音符号（如 `ユーザ`/`ユーザー`）做标准化预处理。
5. **单变量演进与量化门禁：** 每个里程碑只引入一个核心能力，通过 Langfuse Datasets + `pytest` 在同一份日英黄金测试集上对比指标，未带来准确率或延迟净收益的改动禁止合入主干。

---

## 2. 系统总体架构与生产级开源选型

### 2.1 逻辑分层架构

```text
+----------------------------------------------------------------------------------+
| 消费与观测层 (Consumption & Observability)                                        |
| [Streamlit / CLI (JA/EN)]  [Power BI: 认证经营看板 & AI 运维监控]  [Langfuse UI]   |
+----------------------------------------+-----------------------------------------+
                                         | (User Identity / ACL Role + OTel Trace)
+----------------------------------------v-----------------------------------------+
| Layer 3: Data Analytics Agent (LangGraph MIT 生产级状态机编排)                    |
|  [Planner/Router] -> [Sub-agents: SQL分析 | 日英文档调研 | Python沙箱] -> [Verifier] |
|  LLM 路由网关 (仅 Gemini API Free Tier: Flash-Lite / Flash / Pro + 限流 + 缓存)    |
+----------------------------------------+-----------------------------------------+
                                         | (Standard MCP Protocol)
+----------------------------------------v-----------------------------------------+
| Tool Gateway: 生产级开源 MCP 集群                                                 |
|  [MCP Toolbox for Databases (BigQuery)]  [dbt-mcp (Local)]  [context-mcp (自研)] |
+----------------------------------------+-----------------------------------------+
                                         |
+----------------------------------------v-----------------------------------------+
| Layer 2: Context Engineering (全生产级开源底座，Docker Compose 分级拉起)           |
|  [PostgreSQL]: LangGraph状态 / 哈希缓存 / Verified Queries / User Memory          |
|  [Qdrant]: 日英 Hybrid 检索 (Gemini Embedding + SudachiPy BM25 + RRF + ACL过滤)   |
|  [Neo4j CE]: 业务本体 (Ontology) + dbt 表/列级血缘多跳图谱                         |
|  [DuckDB]: 专职大数据明细分析沙箱 (受限 Python 子进程读取 Parquet/内存表)           |
+----------------------------------------+-----------------------------------------+
                                         | (CI 自动同步 manifest / TMDL / OpenMetadata)
+----------------------------------------v-----------------------------------------+
| Layer 1: AI-Ready Data Platform                                                  |
|  [BigQuery Free Tier (10 GiB/月 + 1 TiB/月, 支持 DML/Incremental/Snapshot)]       |
|   *零绑卡平替: [DuckDB + Apache Iceberg + MinIO (本地 S3)]*                       |
|  [dbt Core + 本地 MetricFlow]  [OpenMetadata Catalog]  [Power BI PBIP/TMDL]      |
+----------------------------------------------------------------------------------+
```

### 2.2 完整技术选型矩阵（生产级开源直上）

| 架构模块 | 选定组件与开源协议 | Docker Profile / 运行形态 | 核心职责与生产无缝性说明 |
| :--- | :--- | :--- | :--- |
| **云端数仓** | **BigQuery Always-Free Tier**（备选开源：**DuckDB + Apache Iceberg + MinIO**） | 云端托管（或本地 `profile: lakehouse`） | 每月免费 10 GiB 存储 + 1 TiB 查询，无 60 天过期且支持 DML；若拒绝绑卡，一键切换 `dbt-duckdb` + Iceberg 本地湖仓。 |
| **数仓建模与语义层** | **dbt Core** (Apache 2.0) + **MetricFlow** (Apache 2.0) + **Power BI PBIP** | 本地 CLI / Python 进程 | 完整使用 `incremental`、`snapshot`、模型契约（Contracts）与 `MetricFlow` 本地 SQL 编译；Power BI TMDL 反向同步做口径核验。 |
| **元数据目录** | **OpenMetadata** (Apache 2.0) | `profile: catalog`（按需启动） | 企业级统一元数据、数据质量与跨工具血缘目录，原生提供 BigQuery、dbt 与 Power BI 连接器。 |
| **状态、缓存与记忆** | **PostgreSQL 16** (PostgreSQL License) | `profile: core`（常驻） | 承载 LangGraph `PostgresSaver` 检查点、LLM/SQL 确定性缓存表、`verified_queries` 与 `user_memory`。 |
| **混合检索向量库** | **Qdrant** (Apache 2.0) | `profile: core`（常驻） | 生产级 Rust 向量库；单 Collection 同时存 Dense（Gemini）与 Sparse（SudachiPy BM25）向量，原生 RRF 融合与 ACL 过滤。 |
| **日英分词与嵌入** | **SudachiPy** (Apache 2.0) + **Gemini Embedding API** (`gemini-embedding-001`) | Python 库 + 云端免费 API | SudachiPy 负责日文形态素解析与正则归一化；`gemini-embedding-001` 免费层提供顶级英/日多语言语义检索（推荐 768 或 1536 维）。 |
| **知识图谱与本体** | **Neo4j Community Edition** (GPLv3) | `profile: graph`（M7 启动） | 持久化存储 `ontology.yml` 业务拆解树与 dbt 表/列血缘，支持 Cypher 多跳路径与影响面分析。 |
| **数据分析沙箱** | **DuckDB** (MIT) + 受限 Python 子进程 | 进程内按需创建临时库 | SQL 明细超过 20 行时自动落盘临时 DuckDB/Parquet，避免撑爆 LLM 上下文窗口；专职高速统计计算与出图。 |
| **MCP 工具网关** | **Google MCP Toolbox for Databases** (Apache 2.0) + **`dbt-mcp`** + **`FastMCP`** | 本地独立进程 / 容器 | MCP Toolbox 通过 YAML 声明式管控 BigQuery 工具；`dbt-mcp` 自托管模式直接对接本地 dbt 工程；`context-mcp` 暴露语义与检索工具。 |
| **LLM 与编排层** | **LangGraph** (MIT) + **Gemini API Free Tier**（无 Ollama） | Python 进程 | LangGraph 显式掌控 Context 拼装、子智能体状态隔离与 SQL 人工中断审批；纯 Gemini API 免费层配限流器与缓存。 |
| **可观测与评测** | **Langfuse** (MIT 自托管) + **`pytest`**<br>*低内存备选：`Arize Phoenix` (Apache 2.0)* | `profile: observability` | Langfuse 自托管版（Docker Compose）覆盖 Trace、Prompt 管理与黄金集打分；本机内存 < 16GB 时可无缝换为单容器 Phoenix（约 300MB RAM，同走 OTel）。 |

---

### 2.3 BigQuery 免费额度 3 层硬锁死方案 & 零绑卡开源平替

BigQuery 的 Always-Free Tier 需要关联结算账号（信用卡/借记卡），但只要落实现实中的**三道硬锁死护栏**，即可在享受正式版 DML/Incremental/永不过期能力的同时，确保月账单严格为 `$0`：

1. **第一道（GCP 平台级物理硬顶）：** 在 Google Cloud Console → `IAM & Admin` → `Quotas` 中，将 BigQuery 的 `QueryUsagePerDay` 自定义配额从默认 200 TiB 下调为 **`30 GiB / day`**。按每月 31 天计算，极限扫描上限为 `930 GiB < 1 TiB`，从物理上杜绝产生 `$6.25/TiB` 超额查询费的可能。
2. **第二道（工具与代码级拦截）：** `dbt/profiles.yml` 强制配置 `maximum_bytes_billed: 524288000`（500 MB）；所有动态 SQL 执行前强制触发 `dry_run=True` 预估字节数，超限直接拒跑并提示 Agent 补充时间分区过滤条件。同时禁用 Streaming Insert（改用免费批量 Load/SQL），确保月活跃存储总量维持在 `10 GiB` 以下。
3. **第三道（账单预警 + 哈希缓存）：** 在 GCP Billing 设置 `$1` 预算邮件告警；所有 SQL 执行结果写入 PostgreSQL 缓存表，反复跑黄金测试集时 BigQuery 扫描量为 `0`。

**零绑卡开源湖仓平替（`USE_LOCAL_LAKEHOUSE=true`）：**  
若完全不希望在 GCP 绑定结算方式，系统支持通过单一环境变量无缝切换至 **DuckDB + Apache Iceberg + MinIO（本地 S3 兼容对象存储）**。使用 `dbt-duckdb` 适配器将 `thelook_ecommerce` 一次性导出为本地 Parquet/Iceberg 表写入 MinIO，即可在纯离线零成本环境下完整跑通增量建模、时间旅行（Time Travel）与 Power BI（经 DuckDB ODBC / Parquet）直连，上层 Context 与 Agent 代码零改动。

---

### 2.4 日英双语检索管线专项设计（JA + EN）

针对日文与英文混排的企业运营文档（如日文业务规程、英文 SKU/系统日志与双语指标说明），放弃所有中文工具，采用以下工业级双语检索流水线：

* **文本归一化层（Normalization）：** 在切分与检索双端统一执行 `unicodedata.normalize("NFKC", text)`（统一全角/半角英数与片假名，如 `ＡＢＣ１２３` → `ABC123`）、英文小写化、以及日文外来语长音符号/同义词词典映射（如 `ユーザ`/`ユーザー`、`サーバ`/`サーバー`），消除日文表记摇摆导致的 BM25 漏召回。
* **稀疏向量路径（BM25 / Lexical）：** 使用 **SudachiPy**（采用 `SplitMode.C` 保留复合专有名词，同时对长词补充 `SplitMode.A` 短单位切片以兼顾召回）进行日文形态素解析，提取实词原型（Dictionary Form）并剔除日/英停用词，构建带 TF-IDF/BM25 权重的 Sparse Vector 写入 Qdrant。精准捕获 SKU 编号、错误码、SQL 表名与日文专有制度词。
* **稠密向量路径（Dense / Semantic）：** 调用 **Gemini Embedding API 免费层**（`gemini-embedding-001`，`output_dimensionality=1536`；文档入库时指定 `task_type="RETRIEVAL_DOCUMENT"`，查询时指定 `task_type="RETRIEVAL_QUERY"`）。若后续引入日文扫描件 PDF 或看板截图，直接升级为原生多模态的 `gemini-embedding-2`。
* **融合与重排（Hybrid RRF + Rerank）：** 在 Qdrant 单次 `query_points` 请求中并行召回 Top-50 Dense 与 Top-50 Sparse 候选，使用 **RRF（Reciprocal Rank Fusion）** 融合（注意显式核验 Qdrant 的 RRF 参数行为，避免直接叠加未归一化的 BM25 与余弦分数），并前置 Payload `acl_roles` 过滤；高难度归因题再将 Top-15 候选送入缓存保护的 Gemini Flash-Lite 做轻量 Listwise Rerank，精选 Top-5–8 片段注入上下文。

---

### 2.5 纯 Gemini API 免费层限流与稳定性设计（无 Ollama）

彻底移除 Ollama 后，核心工程挑战是**在不触发 Gemini API 免费层 RPM/RPD 限流的前提下保证多轮分析与评测集稳定运行**：

* **模型分级路由（Model Tiering）：** 在 `agent/llm.py` 中抽象 `tier` 概念——`fast` 档（Gemini Flash-Lite / Flash 免费高配额模型）处理意图路由、文档 Rerank、对话摘要压缩与简单语法修复；`reasoning` 档（Gemini Pro / Flash Thinking 免费层高推理模型）仅用于主控规划、复杂多表 SQL 编写与最终归因综述。
* **确定性缓存优先（Cache-First）：** 每次 LLM 调用按 `sha256(model + system_hash + messages + temperature=0)` 查询 PostgreSQL `execution_cache` 表，命中即 0ms 返回、0 配额消耗。
* **异步令牌桶 + 指数退避：** 内置基于每分钟请求数（RPM）与每分钟 Token 数（TPM）的本地令牌桶限流器；遇到 `429 Resource Exhausted` 时自动解析重试头并执行带抖动的指数退避（Exponential Backoff + Jitter）。
* **评测集增量切片执行：** 日常开发跑 `make eval` 时支持按标签只跑受影响的题集（如 `make eval TAG=M3`），仅在里程碑验收合并前跑全量回归。

---

## 3. 核心契约与数据模型设计

### 3.1 AI-Ready 数据产品契约（`dbt` 正式特性解锁）

告别 Sandbox 限制后，`dbt` 层直接采用生产级 Medallion 建模规范：

* **`staging/`：** `materialized: view`，完成源表字段重命名、类型转换与时区标准化。
* **`marts/`：** 大事实表（如 `mart_order_items`）支持 **`materialized: incremental`**（按 `created_at` 天分区 + `category` 聚簇，显著降低查询扫描字节数），维表支持 **`dbt snapshot`（SCD Type 2）** 以保留历史商品定价与类目变更轨迹。
* **认证门禁与契约（`dbt/models/marts/schema.yml`）：**

```yaml
models:
  - name: mart_order_items
    description: "Certified order-item fact table (EN/JA). Single source of truth for Power BI and Analytics Agent."
    config:
      materialized: incremental
      unique_key: order_item_id
      partition_by:
        field: created_date
        data_type: date
        granularity: day
      cluster_by: ["product_category", "order_status"]
      contract:
        enforced: true
    meta:
      certified: true
      tier: "Tier1" # 同步至 OpenMetadata 资产等级
      owner: "analytics_eng"
      domain: "ecommerce_core"
      allowed_roles: ["analyst", "exec", "ops"]
      freshness_sla_hours: 24
    columns:
      - name: order_item_id
        data_type: int64
        tests: [not_null, unique]
      - name: created_date
        data_type: date
        description: "Order creation date (UTC). Required filter for cost-safe queries."
      - name: net_revenue
        data_type: numeric
        description: "Net revenue excluding cancelled and returned items (USD) / キャンセル・返品除外後の純売上"
```

### 3.2 PostgreSQL 与 Qdrant 核心 Schema

**PostgreSQL (`postgres:16`) 核心表结构（LangGraph Checkpointer 表由 `PostgresSaver.setup()` 自动建表）：**

```sql
-- 1. 确定性缓存表（LLM / Embedding / BigQuery SQL / MetricFlow 共用）
CREATE TABLE IF NOT EXISTS execution_cache (
    cache_key TEXT PRIMARY KEY,          -- sha256(namespace + canonical_payload)
    namespace TEXT NOT NULL,             -- 'llm' | 'embedding' | 'bq_sql' | 'metricflow'
    model_or_target TEXT,
    response_json JSONB NOT NULL,
    bytes_billed BIGINT DEFAULT 0,
    tokens_saved INTEGER DEFAULT 0,
    created_at TIMESTAMPTZ DEFAULT NOW()
);

-- 2. 已验证黄金查询库（人工确认后回流，作为动态 Few-Shot 资产）
CREATE TABLE IF NOT EXISTS verified_queries (
    query_id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    question TEXT NOT NULL,
    lang VARCHAR(8) NOT NULL,            -- 'ja' | 'en'
    intent_type VARCHAR(32) NOT NULL,    -- 'metric' | 'sql' | 'hybrid'
    canonical_sql TEXT NOT NULL,
    metrics_used TEXT[],
    verified_by TEXT,
    qdrant_point_id UUID,                -- 同步在 Qdrant 建立向量索引供语义召回
    created_at TIMESTAMPTZ DEFAULT NOW()
);

-- 3. 长期用户记忆表（汇报语言偏好、确认过的业务口径）
CREATE TABLE IF NOT EXISTS user_memory (
    memory_id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    user_id TEXT NOT NULL,
    memory_type VARCHAR(32) NOT NULL,    -- 'preference' | 'confirmed_definition'
    content TEXT NOT NULL,
    updated_at TIMESTAMPTZ DEFAULT NOW()
);

-- 4. 评测与成本审计快照表（同步导出 Parquet 供 Power BI 看板消费）
CREATE TABLE IF NOT EXISTS eval_runs (
    run_id TEXT PRIMARY KEY,
    milestone VARCHAR(16) NOT NULL,
    strategy_tag TEXT NOT NULL,          -- 如 'M6_hybrid_rrf' / 'M6_tree_index' / 'M6_llm_wiki'
    question_id TEXT NOT NULL,
    lang VARCHAR(8),
    passed BOOLEAN,
    faithfulness_score FLOAT,
    bq_bytes_scanned BIGINT,
    cache_hit BOOLEAN,
    total_tokens INTEGER,
    latency_ms INTEGER,
    langfuse_trace_id TEXT,
    created_at TIMESTAMPTZ DEFAULT NOW()
);
```

**Qdrant Collection Schema（`business_docs_ja_en`）：**
* **Named Vectors：**
  * `dense`: `size=1536`, `distance=Cosine`（由 `gemini-embedding-001` 生成）
  * `sparse_bm25`: `SparseVectorParams(modifier=Modifier.IDF)`（由 `SudachiPy` + 英文归一化词表映射生成）
* **Payload 索引字段（用于毫秒级过滤）：**
  * `doc_path` (`keyword`)、`section_path` (`keyword`)、`lang` (`keyword`: `ja`/`en`)、`acl_roles` (`keyword[]`，权限过滤核心)、`doc_type` (`keyword`: `policy`/`sop`/`postmortem`/`wiki`)、`content_hash` (`keyword`)。

### 3.3 生产级开源 MCP 工具矩阵

系统通过三个标准 MCP Server 解耦 Agent 与底层平台，严禁 Agent 业务代码中直接硬编码数据库驱动：

| MCP Server | 来源与部署 | 暴露的核心工具与护栏 |
| :--- | :--- | :--- |
| **`mcp-toolbox` (BigQuery)** | Google 开源 `MCP Toolbox for Databases` (`tools.yaml` 配置) | 预定义受控只读元数据工具（`bq_get_certified_table_info`）与高频参数化查询模板（防止自由拼写 SQL 失控）；自带连接池与 OpenTelemetry 埋点。 |
| **`dbt-mcp`** | dbt Labs 开源自托管（`uvx dbt-mcp` 本地模式） | 暴露本地 dbt 模型元信息、列描述、测试状态与构建命令，保证数据工程变更实时对 Agent 可见。 |
| **`context-mcp`** | 自建轻量 `FastMCP` Server (`agent/mcp/context_server.py`) | ① `list_certified_assets(role)`：按权限与 `meta.certified` 过滤资产目录；<br>② `run_metric(metrics, group_by, where)`：调用本地 `MetricFlow` 编译执行 + Postgres 缓存；<br>③ `run_safe_sql(sql, role)`：AST 只读校验 + `certified` 白名单 + `dry_run < 500MB` + 超过 20 行自动落盘 DuckDB 沙箱仅返 Top-10 摘要；<br>④ `search_context(query, strategy, role)`：Qdrant 日英混合检索 / 最小树索引 / LLM Wiki 统一入口；<br>⑤ `query_lineage_graph(entity, hops)`：查询 Neo4j CE 本体与血缘多跳路径；<br>⑥ `run_python_sandbox(table_ref, code)`：在受限子进程基于 DuckDB 临时表做归因统计与图表生成。 |

### 3.4 LangGraph 状态机与运行时上下文组装契约

在 `agent/graph/state.py` 中显式定义全局状态，并在 `context_engine/assembler.py` 中严格执行 **Prefix Caching 友好排布** 与 **32K 工作窗口预算控制**：

1. **静态前缀区（固定不变，最大化 Gemini Implicit/Explicit Context Caching 命中，≤ 15%）：** 系统规则、双语回复约束（跟随用户提问语言 JA/EN 回复）、工具调用铁律（查标准指标必须优先调用 `run_metric`）。
2. **结构化语义与记忆区（按意图动态加载，≤ 25%）：** 命中的认证表 Schema、MetricFlow 指标定义、Neo4j 返回的指标拆解路径、Top-3 相似 `verified_queries` 及 `user_memory`。
3. **压缩证据与沙箱摘要区（≤ 35%）：** RRF 重排后的日英文档片段（附 `doc_path` + `section_path`）、`run_safe_sql` 压缩后的 Top-10 样本与列统计描述、Sub-agent 返回的精炼结构化结论。
4. **对话轨迹与当前任务区（≤ 25%）：** 最近 3 轮原始对话；超过阈值由 LangGraph 专用 `compact_memory` 节点调用 `fast` 档模型压缩旧轮次，并将历史大工具输出替换为一行引用占位符（如 `[Stored in sandbox: tmp_tbl_01, 420 rows]`）。

---

## 4. Monorepo 结构、Docker Profile 与 Antigravity 规范

### 4.1 标准化目录结构

```text
ai-analytics-platform/
├── AGENTS.md                          # Antigravity 最高优先级工程红线
├── docker-compose.yml                 # 分 Profile 编排全部生产级开源底座
├── Makefile                           # 统一命令：up-core / dbt-build / sync-ctx / eval / ui
├── pyproject.toml                     # uv 依赖锁定
├── .env.example                       # BQ_PROJECT_ID, GEMINI_API_KEY, USE_LOCAL_LAKEHOUSE
├── docs/
│   ├── EDD_v2.md                      # 本文档
│   └── business_docs/                 # 日/英双语合成业务文档 (JA + EN)
│       ├── index.md                   # LLM Wiki 全局目录入口 (M6)
│       ├── ja/                        # 日文运营规程、促销日历、尺码变更与复盘
│       └── en/                        # 英文物流 SLA、全球定价策略、KPI 变更史
├── dbt/                               # Layer 1: AI-Ready 数据底座
│   ├── dbt_project.yml
│   ├── profiles.yml                   # BigQuery Free Tier (500MB 上限) + DuckDB/Iceberg 双 Target
│   ├── models/
│   │   ├── staging/                   # view: 清洗 thelook_ecommerce
│   │   └── marts/                     # incremental/table + contract + meta.certified
│   ├── snapshots/                     # SCD Type 2 商品/定价历史快照
│   └── semantic_models/               # MetricFlow 实体与指标 YAML
├── powerbi/
│   ├── business_dashboard.pbip/       # 认证经营看板（人工核数基准）
│   └── agent_monitor.pbip/            # Agent 监控看板（消费 Langfuse/Postgres 导出 Parquet）
├── mcp_config/
│   └── toolbox_tools.yaml             # Google MCP Toolbox for Databases (BigQuery) 声明配置
├── context_engine/                    # Layer 2: 离线编译与上下文运行时
│   ├── sync_metadata.py               # dbt manifest + Power BI TMDL -> Postgres / Neo4j / OpenMetadata
│   ├── lint_context.py                # 校验日/英文档、TMDL 与 dbt 指标口径冲突
│   ├── ontology.yml                   # 业务本体（实体关系、净毛利/退货率拆解树、日英同义词）
│   ├── graph_neo4j.py                 # ontology.yml + dbt 血缘 -> Neo4j CE Cypher 写入与查询
│   ├── retrieval/
│   │   ├── tokenizer_ja_en.py         # NFKC 归一化 + SudachiPy 日文形态素 + 英文预处理
│   │   ├── qdrant_hybrid.py           # Qdrant Dense + Sparse BM25 + RRF + ACL 检索
│   │   ├── tree_index.py              # Markdown 标题最小树检索 (M6 A/B)
│   │   └── wiki_compiler.py           # LLM Wiki 预编译与增量更新 (M6 A/B)
│   └── assembler.py                   # Prefix 顺序排布、Token 预算与 Compaction
├── agent/                             # Layer 3: LangGraph 多智能体引擎
│   ├── llm.py                         # 纯 Gemini API 免费层 + 令牌桶限流 + 分级路由 + Postgres 缓存
│   ├── guards.py                      # SQLGlot AST 校验、certified 白名单、BigQuery dry_run 拦截
│   ├── mcp/
│   │   └── context_server.py          # 自建 FastMCP（MetricFlow / 沙箱 SQL / Qdrant / Neo4j）
│   ├── graph/
│   │   ├── state.py                   # LangGraph State / Sub-agent 隔离状态定义
│   │   ├── nodes.py                   # Planner / SQL Sub-agent / Doc Sub-agent / Sandbox / Verifier
│   │   └── workflow.py                # StateGraph 编排 + PostgresSaver + Langfuse OTel Callback
│   └── memory.py                      # 会话记忆与 Verified Queries 闭环回流
├── eval/
│   ├── golden_set_ja_en.yaml          # 日英双语分层黄金评测集
│   ├── run_eval.py                    # 联动 Langfuse Datasets 自动跑分
│   └── compare_runs.py                # M6 A/B 与跨里程碑对比报告
└── app/
    └── streamlit_app.py               # 日/英双语交互前端（证据链折叠 + 沙箱图表 + 一键确认回流）
```

### 4.2 模块化 `docker-compose.yml` 分级启动策略（防本机内存溢出）

为确保个人开发机（16GB 内存）也能流畅运行全部生产级开源底座，所有基础设施均按 **Docker Compose Profiles** 分级管理：

* **`make up-core`（约 1 GB RAM，M1 起常驻）：** 启动 `postgres:16` 与 `qdrant/qdrant`。
* **`make up-obs`（约 2–3 GB RAM，M2 起按需）：** 启动自托管 `Langfuse`（Web/Worker/ClickHouse/Redis/MinIO，复用核心 Postgres）；若本机内存紧张，执行 `make up-obs-lite` 启动单容器 `Arize Phoenix`（约 300 MB RAM，同样通过 OpenTelemetry 接收 LangGraph 追踪）。
* **`make up-graph`（约 1 GB RAM，M7 启动）：** 启动 `neo4j:community`（开启 APOC 插件）。
* **`make up-catalog`（约 4 GB RAM，M8/M9 启动）：** 启动 `OpenMetadata`（采集 BigQuery、dbt 与 Power BI 元数据）。
* **`make up-lakehouse`（可选，零绑卡平替模式）：** 启动 `MinIO` 承接本地 Apache Iceberg 表。

### 4.3 给 Antigravity 的 `AGENTS.md` 硬性约束模板

```markdown
# AGENTS.md — AI-Ready Data Platform 开发硬性规范

1. **生产级开源直上原则**：
   - 严禁使用 SQLite、内存暴力向量检索或手写裸循环替代架构指定组件。
   - 编排必须使用 LangGraph (`PostgresSaver`)；检索必须使用 Qdrant (Dense + Sparse BM25)；图谱必须使用 Neo4j CE；观测必须接入 OpenTelemetry / Langfuse。
2. **日英双语优先（零中文工具）**：
   - 严禁引入 `jieba` 或中文专用分词/模型。
   - 日文与英文混合文本处理必须统一经过 `context_engine/retrieval/tokenizer_ja_en.py`（NFKC 归一化 + SudachiPy + 英文词干/停用词过滤）。
3. **纯 Gemini API 免费层与零成本红线**：
   - 严禁引入 Ollama 或本地大语言模型推理代码。
   - 所有 Gemini LLM 与 Embedding 请求必须经由 `agent/llm.py` 发出，强制开启 PostgreSQL 哈希缓存、本地令牌桶限流与指数退避重试。
   - 所有动态 BigQuery 查询必须经由 `agent/guards.py` 执行 SQLGlot AST 只读校验、`meta.certified` 白名单检查及 `dry_run < 500MB` 拦截。
4. **认证数据产品与单一真相源**：
   - `dbt/models/marts/` 必须启用 `contract.enforced: true` 与 `meta.certified: true`，大事实表采用 `incremental` + 日期分区。
   - 严禁在 Agent 代码中硬编码物理表名，必须从 `dbt manifest.json` 或 MCP 元数据动态读取。
5. **验收驱动交付**：
   - 每个 Milestone 完成后必须补充对应 `Makefile` 目标与 `pytest` 测试，确保 `make eval` 通过门禁后再推进下一阶段。
```

---

## 5. 分阶段迭代路线图（M1–M8，面向 Antigravity 逐阶段交付）

严格遵循“每次只给 Antigravity 下发单个阶段，跑通验收门禁并打 Git Tag 后再进入下一阶段”的节奏：

### M1：AI-Ready 数据底座、GCP 零费用护栏与 Core 基础设施
* **范围：** 在 GCP 完成 BigQuery Always-Free 项目初始化并将 `QueryUsagePerDay` 配额锁死至 `30 GiB/day`（或启用本地 DuckDB + Iceberg 平替）；拉起 `docker-compose` `core` profile（PostgreSQL + Qdrant）；基于 `thelook_ecommerce` 构建 `dbt` `staging/`（View）、`marts/`（`incremental` 分区表 + `contract.enforced` + `meta.certified`）与 `snapshots/`；创建 1 页 Power BI 认证经营看板并存为 PBIP/TMDL。
* **验收门禁（DoD）：** `dbt build` 100% 通过；验证第二次运行 `dbt build` 触发 `incremental` 增量合并且单次扫描量远低于 500 MB；Power BI 刷新出准确的月度 GMV、净营收与退货率。

### M2：本地语义层、官方 MCP 接入、纯 Gemini 网关与 Langfuse 观测基线
* **范围：** 编写 `dbt/semantic_models/` 定义 6–8 个核心指标并接通本地开源 `MetricFlow`；配置 Google `MCP Toolbox for Databases` (`toolbox_tools.yaml`) 与本地 `dbt-mcp`；实现 `agent/llm.py`（纯 Gemini API 免费层分级路由 + 令牌桶限流 + Postgres 缓存）与 `agent/guards.py`；启动 `observability` profile（Langfuse 自托管）；编写首批 **30 题日英混合黄金集**（15 题日文 + 15 题英文纯查数/指标题）。
* **验收门禁（DoD）：** 30 题黄金集执行成功率 ≥ 85%，指标数值与 Power BI 看板误差 < 0.01%；在 Langfuse UI 可完整查看每次调用的 Trace、Token 与耗时；连续重跑两遍 `make eval` 时第二次缓存命中率 100%、BigQuery 扫描量为 0、Gemini API 调用为 0。

### M3：日英双语知识摄取与 Qdrant 生产级混合检索
* **范围：** 编写 10–12 份高质量日文/英文合成业务文档（如 `ja/womens_sizing_change.md` 日文女装尺码变更通知、`ja/promo_calendar_2025.md`、`en/logistics_sla_update.md`、`en/kpi_changelog.md`）；实现 `tokenizer_ja_en.py`（NFKC + SudachiPy + 同义词归一化）与 `qdrant_hybrid.py`（Gemini Embedding `gemini-embedding-001` + Qdrant Sparse BM25 + RRF + Payload `acl_roles` 过滤）；在黄金集扩充 15 道日/英跨语言文档题（含英文提问查日文制度、日文提问查英文 SLA）。
* **验收门禁（DoD）：** 文档题 `Recall@5 ≥ 0.85`，跨语言检索与日文专有名词（SKU/长音变体）准确召回；携带非授权 `role` 检索敏感策略文档时 100% 被 Qdrant Payload 过滤拦截。

### M4：LangGraph 状态机编排、上下文组装与 DuckDB 沙箱
* **范围：** 完成 `context-mcp` 全部核心工具封装；使用 **LangGraph** 构建 `Router → Tool Execution → Context Assembler → Synthesis` 主图；实现 `context_engine/assembler.py`（严格 Prefix 排布与 Token 预算控制）；实现 `run_safe_sql` 超过 20 行自动写入 DuckDB 临时表并只向主上下文返回 Top-10 + 列统计摘要，配套 `run_python_sandbox` 执行归因计算与出图；扩充 15 道日/英混合归因题。
* **验收门禁（DoD）：** 混合归因题（如「先月のレディースカテゴリの返品率が急上昇した原因を分析してください」）能自动联动 `run_metric` + `run_safe_sql` + `search_context` 输出带完整 SQL 与文档路径引用的日文分析报告；500 行明细查询不引发主窗口 Token 激增。

### M5：PostgreSQL 持久化记忆、黄金查询回流与口径 Lint
* **范围：** 接入 LangGraph 原生 `PostgresSaver` 实现跨轮会话持久化与超长对话自动 Compaction；实现 `user_memory`（记录用户偏好语言 JA/EN 与汇报风格）与 `verified_queries` 回流闭环（人工在 UI 点击“确认正确”后同时写入 Postgres 与 Qdrant 供后续动态 Few-Shot 召回）；实现 `context_engine/lint_context.py`，自动比对 `docs/business_docs/`、Power BI TMDL 与 `dbt manifest.json` 的指标口径冲突。
* **验收门禁（DoD）：** 回流 10 条日/英 `verified_queries` 后重跑 M4 复杂题集，Langfuse 统计显示 SQL 一次通过率与平均延迟较 M4 可量化改善；故意在日文制度文档写入与 `MetricFlow` 冲突的净营收公式时，`lint_context.py` 准确报错。

### M6：知识组织三方 A/B 科学实验（Hybrid vs. 最小树索引 vs. LLM Wiki）
* **范围：** 在同一批日英业务文档上补齐两种对照方案并接入 `search_context(strategy=...)`：① `tree_index.py`（解析 Markdown 标题树 + Gemini `fast` 档推理定位章节，模拟无向量 PageIndex 思路）；② `wiki_compiler.py`（Karpathy LLM Wiki 模式，预编译交叉链接页面与 `index.md`）。运行 `eval/compare_runs.py` 将三组指标（准确率、忠实度、Token 消耗、延迟）统一写入 Langfuse 与 `eval_runs`。
* **验收门禁（DoD）：** 产出基于 60 题黄金集的量化 A/B 对比报告；仅将实测综合最优策略设为默认路由，其余保留为可插拔配置。

### M7：Neo4j CE 业务本体与 dbt 血缘多跳知识图谱
* **范围：** 启动 `docker-compose` `graph` profile（Neo4j Community Edition）；编写 `context_engine/ontology.yml`（定义指标归因拆解树，如 `Net Margin = Net Revenue - COGS - Return Loss`，以及日英双语业务同义词）；实现 `graph_neo4j.py`，随 `make sync-ctx` 自动将 `dbt manifest.json` 表/列血缘与 `ontology.yml` 写入 Neo4j，并通过 `query_lineage_graph` MCP 工具暴露；新增 10 道多跳血缘与因子拆解题。
* **验收门禁（DoD）：** 提问“Which upstream tables and fulfillment centers impact `net_margin`?”或日文同义问句时，Agent 能通过 Cypher 多跳路径给出精确血缘与拆解因子，多跳题准确率较 M6 明显提升。

### M8：多智能体隔离、Verifier 校验、OpenMetadata 接入与双看板上线
* **范围：** 将 LangGraph 升级为多子图隔离架构——`SQL Analyst Sub-graph`（独立窗口消化 SQL 重试报错）、`Doc Researcher Sub-graph`（独立窗口做多文档翻查）、`Python Sandbox Sub-graph`（独立执行统计建模与图表生成），并加入 `Verifier` 节点核验量级与证据链、输出置信度评级（`HIGH/MEDIUM/LOW`）及高成本 SQL 的 LangGraph `interrupt` 人工审批钩子；按需启动 `catalog` profile 接入 **OpenMetadata** 同步 BigQuery + dbt + Power BI 全链路元数据；上线双语 `Streamlit` 前端并打通 `eval_runs` 导出 Parquet 至 Power BI 监控看板。
* **验收门禁（DoD）：** 连续 10 轮日英混杂深度追问下主窗口 Token 稳定不降智；Power BI 运维监控页能直观展示 M2→M8 准确率、忠实度、BigQuery 累计扫描量与缓存命中率趋势；全套评估接入 GitHub Actions 回归门禁。

---

## 6. 日英双语黄金评测集与观测体系

### 6.1 `eval/golden_set_ja_en.yaml` 规范示例

```yaml
- id: Q001_JA
  stage: M2
  lang: ja
  intent: metric
  role: analyst
  question: "2024年第4四半期のカテゴリ別純売上（net_revenue）と返品率（return_rate）を教えてください。"
  expected_tools: ["run_metric"]
  expected_metrics: ["net_revenue", "return_rate"]
  tolerance_pct: 0.01

- id: Q046_JA_EN
  stage: M4
  lang: ja
  intent: hybrid_attribution
  role: ops
  question: "先月のレディース（Women）カテゴリの返品率が上昇した要因を、最新のサイズ改定ポリシーと物流SLAを踏まえて分析してください。"
  expected_tools: ["run_metric", "run_safe_sql", "search_context"]
  must_cite_docs:
    - "docs/business_docs/ja/womens_sizing_change.md"
    - "docs/business_docs/en/logistics_sla_update.md"
  required_facts: ["サイズ表改定", "対象SKUの返品構成比"]
```

### 6.2 Langfuse + Power BI 双层观测体系

* **研发排障层（Langfuse UI）：** 实时查看每一次 LangGraph 节点跳转、Qdrant 召回片段得分、Gemini Prompt/Response 缓存命中状态及单步 Token 开销，直接用于定位检索漏召回与 Prompt 退化。
* **业务与管理视角（Power BI 双看板）：**
  1. `business_dashboard.pbip`：直连 BigQuery 认证 `marts` 表，作为开发期人工核对 AI 计算准确性的黄金基准。
  2. `agent_monitor.pbip`：读取 PostgreSQL `eval_runs` 导出的 Parquet，集中追踪 M2–M8 各版本迭代的日/英分语言准确率、BigQuery 免费额度剩余水位与缓存节省率。

---

## 7. 在 Antigravity 中冷启动项目的执行清单

1. **初始化工程底座：** 在 Antigravity 创建工作区 `ai-analytics-platform/`，保存本文档至 `docs/EDD_v2.md`，并将第 4.3 节写入根目录 `AGENTS.md`。
2. **锁定云端零费用安全线（5 分钟）：** 在 GCP 开启 BigQuery Always-Free 项目，立即将 `QueryUsagePerDay` 自定义配额设为 `30 GiB` 并配置 `$1` 预算告警；在 Google AI Studio 申请 Gemini API Free Key 写入 `.env`。（若不绑卡，`.env` 中设 `USE_LOCAL_LAKEHOUSE=true` 直接走 DuckDB + Iceberg + MinIO）。
3. **验证本地容器环境：** 确认本机已安装 Docker Desktop、`uv` 与 Power BI Desktop（可选，Windows 环境）。
4. **逐阶段驱动 Antigravity：** 从 M1 起按固定指令模板推进：  
   > 「请先阅读 `docs/EDD_v2.md` 第 3–5 节与根目录 `AGENTS.md`。本轮仅实现 **M1 阶段** 的 `docker-compose.yml`（含全部 Profiles 定义）、`Makefile`、`dbt/` 完整模型与契约测试。完成后执行 `make up-core && make dbt-build`，确认所有测试通过并汇报结果。」