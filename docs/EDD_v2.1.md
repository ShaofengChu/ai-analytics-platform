# 工程设计文档（EDD v2.1）：AI-Ready Data Platform & Analytics Agent

**文档版本：** v2.1（生产级开源直上 · 批流一体 + 完整 RAG 管道 + 日英双语版）  
**适用场景：** 跨国电商经营分析、实时异常监控与归因（基准数据集：`bigquery-public-data.thelook_ecommerce` + 实时模拟事件流 + 日/英多格式合成业务文档）  
**开发模式：** 生产级开源组件零迁移起步 + 云端免费额度硬顶锁死；面向 **Antigravity** 分阶段交付优化  

---

## 0. v2.0 → v2.1 增量架构变更摘要

本版本保留 v2.0 全部既有选型（BigQuery 正式免费层、dbt Core + MetricFlow、PostgreSQL、Neo4j CE、DuckDB 沙箱、LangGraph + 纯 Gemini 免费层、Langfuse、OpenMetadata、日英双语优先），**仅新增并工程化落实现代数据与 AI 平台的两大核心管道**：

| 新增模块 | 选定免费开源组件与协议 | 接入位置 | 核心工程收益 |
| :--- | :--- | :--- | :--- |
| **1. 流式数据管道处理** | **Apache Kafka（KRaft 模式，Apache 2.0）** + **Apache Flink（Flink SQL / PyFlink，Apache 2.0）** + **BigQuery Storage Write API**（或 **Apache Iceberg Sink**） | Layer 1（数据底座） | 打通实时订单/退货/埋点事件流；用 Flink SQL 完成 5 分钟滑动窗口聚合与异常检测，既实时入仓（Storage Write API 享 **2 TiB/月免费额度**）又实时推送异常给 Agent，彻底打破 T+1 批处理盲区。 |
| **2. 完整 RAG 管道处理与向量数据库** | **Docling（MIT，多格式解析与日英 OCR）** + **CocoIndex（Apache 2.0，Rust 增量索引引擎）** + **Qdrant（Apache 2.0，生产级向量库）** | Layer 2（上下文引擎） | 从“简单脚本切 Markdown”升级为企业级 RAG 流水线：支持复杂 PDF/DOCX/PPTX 表格与日英 OCR 解析；CocoIndex 基于血缘只对变更文档增量重算，零浪费 Gemini Embedding 免费额度并原生同步 Qdrant。 |

---

## 1. 设计总纲与核心架构红线

全系统遵循六条不可违背的工程红线：

1. **开发即生产（Zero-Rewrite OSS）：** 凡是生产级目标本身开源免费（Kafka、Flink、Docling、CocoIndex、Qdrant、PostgreSQL、Neo4j CE、LangGraph、Langfuse、OpenMetadata、MCP Toolbox），全部在开发期通过模块化 `docker-compose.yml` 直接启用，杜绝过渡期抛弃型代码。
2. **仅暴露认证资产（Certified-Only Surface）：** Agent 禁止直接读取 Raw/Staging 层原始表，只能消费带 `certified: true` 认证标记的 `dbt` Marts 数据产品、`MetricFlow` 语义层及经 Flink 认证输出的实时聚合指标表。
3. **零费用物理硬锁死（Zero-Bill Hard Cap）：** BigQuery 账号级每日查询配额与代码级 `dry_run` 双重锁死（月查询 < 1 TiB、月存储 < 10 GiB）；实时写入**严禁使用收费的旧版 Legacy Streaming Insert (`insertAll`)，必须统一走 BigQuery Storage Write API（月免费 2 TiB）**；Gemini API 免费层强制前置确定性哈希缓存与速率控制，且仅使用公开/合成数据。
4. **日英双语检索与多模态文档解析：** 所有非结构化文档解析、OCR、形态素分析、同义词归一化与混合检索均以 **Japanese（JA）+ English（EN）** 混排企业文档为一等公民设计，彻底杜绝中文专用组件。
5. **增量确定性与零孤儿切片：** 流式入仓保证 Exactly-Once / 幂等去重；RAG 管道由 CocoIndex 自动追踪文件血缘与哈希，源文件增删改时自动增量更新或清理 Qdrant 向量，防止过期文档引发 Context Clash。
6. **单变量演进与量化门禁：** 每个里程碑只引入一个核心能力，通过 Langfuse Datasets + `pytest` 在同一份日英黄金测试集上对比指标，未带来准确率或延迟净收益的改动禁止合入主干。

---

## 2. 系统总体架构与生产级开源选型

### 2.1 逻辑分层架构

```text
+-------------------------------------------------------------------------------------+
| 消费与观测层 (Consumption & Observability)                                           |
| [Streamlit / CLI (JA/EN)]  [Power BI: 认证经营看板 & AI 运维监控]  [Langfuse UI]      |
+------------------------------------------+------------------------------------------+
                                           | (User Identity / ACL Role + OTel Trace)
+------------------------------------------v------------------------------------------+
| Layer 3: Data Analytics Agent (LangGraph MIT 生产级状态机编排)                       |
|  [Planner/Router] -> [Sub-agents: SQL分析 | 日英文档调研 | Python沙箱] -> [Verifier]  |
|  LLM 路由网关 (仅 Gemini API Free Tier: Flash-Lite / Flash / Pro + 限流 + 缓存)       |
+------------------------------------------+------------------------------------------+
                                           | (Standard MCP Protocol)
+------------------------------------------v------------------------------------------+
| Tool Gateway: 生产级开源 MCP 集群                                                    |
|  [MCP Toolbox for Databases (BigQuery)]  [dbt-mcp (Local)]  [context-mcp (自研)]    |
+------------------------------------------+------------------------------------------+
                                           |
+------------------------------------------v------------------------------------------+
| Layer 2: Context Engineering & RAG Pipeline (全生产级开源底座)                        |
|  [RAG 增量处理管道]: Docling (PDF/Office/JA-EN OCR) -> CocoIndex (增量切分/元数据/血缘)|
|                     -> SudachiPy(JA)/EN归一化 + Gemini Embedding                    |
|  [向量数据库]: Qdrant (Dense + Sparse BM25 + RRF + Payload ACL 权限过滤)             |
|  [状态/记忆/实时态]: PostgreSQL (LangGraph状态 / 缓存 / Verified SQL / Flink实时指标) |
|  [知识图谱与沙箱]: Neo4j CE (Ontology + dbt血缘图谱) | DuckDB (大数据分析沙箱)        |
+------------------------------------------+------------------------------------------+
                                           | (CI 自动同步 manifest / TMDL / 实时异常事件)
+------------------------------------------v------------------------------------------+
| Layer 1: AI-Ready Data Platform (批流一体认证数据底座)                                |
|  [流式数据管道]: Event Producer -> Apache Kafka (KRaft) -> Apache Flink (Flink SQL)  |
|                  ├─> BigQuery Storage Write API (2 TiB/月免费) / Iceberg Sink        |
|                  └─> PostgreSQL (5min 滑动窗口实时指标 & 实时异常告警表)              |
|  [批处理与语义层]: BigQuery Free Tier (10 GiB存储 + 1 TiB查询/月) *或 DuckDB+Iceberg* |
|                   [dbt Core + 本地 MetricFlow]  [OpenMetadata]  [Power BI PBIP/TMDL] |
+-------------------------------------------------------------------------------------+
```

### 2.2 完整技术选型矩阵（生产级开源直上）

| 架构模块 | 选定组件与开源协议 | Docker Profile / 运行形态 | 核心职责与生产无缝性说明 |
| :--- | :--- | :--- | :--- |
| **云端数仓** | **BigQuery Always-Free Tier**（备选开源：**DuckDB + Apache Iceberg + MinIO**） | 云端托管（或 `profile: lakehouse`） | 月免费 10 GiB 存储 + 1 TiB 查询 + 2 TiB Storage Write API 写入，支持 DML/Incremental/Snapshot；零绑卡场景一键切本地 Iceberg 湖仓。 |
| **流式数据管道（新增）** | **Apache Kafka (KRaft, Apache 2.0)** + **Apache Flink (Flink SQL / PyFlink, Apache 2.0)** | `profile: streaming`（M1.5 启动） | 无 ZooKeeper 轻量化部署；承载订单/退货/埋点实时流，Flink 执行有状态滑动窗口聚合与异常检测，双路输出至 BigQuery/Iceberg 与 PostgreSQL。 |
| **数仓建模与语义层** | **dbt Core** (Apache 2.0) + **MetricFlow** (Apache 2.0) + **Power BI PBIP** | 本地 CLI / Python 进程 | 批流融合建模（`incremental`、`snapshot`、Contracts）与本地 `MetricFlow` 语义编译；Power BI TMDL 反向同步做口径核验。 |
| **元数据目录** | **OpenMetadata** (Apache 2.0) | `profile: catalog`（按需启动） | 企业级统一元数据、数据质量与跨工具血缘目录，原生连接 BigQuery、Kafka、dbt 与 Power BI。 |
| **RAG 文档解析与增量管道（新增）** | **Docling** (IBM, MIT) + **CocoIndex** (Apache 2.0, Rust+Python) | Python 进程（元数据写入 Core Postgres） | Docling 解析 PDF/DOCX/PPTX 复杂表格并支持日英 OCR；CocoIndex 自动追踪增量变更与血缘，只对修改内容重新切块与嵌入，原生写入 Qdrant。 |
| **向量数据库（强化）** | **Qdrant** (Apache 2.0, Rust) | `profile: core`（常驻） | 生产级高性能向量库；单 Collection 同时维护 Dense 与 Sparse BM25 索引，原生支持 RRF 融合、标量量化与 Payload ACL 权限过滤。 |
| **日英分词与嵌入** | **SudachiPy** (Apache 2.0) + **Gemini Embedding API** (`gemini-embedding-001`) | Python 库 + 云端免费 API | SudachiPy 负责日文形态素解析与表记归一化；`gemini-embedding-001` 免费层提供顶级英/日多语言语义向量（1536 维）。 |
| **状态、缓存、记忆与实时指标库** | **PostgreSQL 16** (PostgreSQL License) | `profile: core`（常驻） | 统一承接 LangGraph Checkpointer、CocoIndex 增量状态库、LLM/SQL 哈希缓存、`verified_queries`、用户记忆及 Flink 实时聚合窗口表。 |
| **知识图谱与本体** | **Neo4j Community Edition** (GPLv3) | `profile: graph`（M7 启动） | 持久化存储 `ontology.yml` 业务拆解树与 dbt 血缘，支持 Cypher 多跳路径与影响面分析。 |
| **数据分析沙箱** | **DuckDB** (MIT) + 受限 Python 子进程 | 进程内按需创建临时库 | SQL 明细超过 20 行自动落盘临时 DuckDB/Parquet，避免撑爆主上下文窗口；专职高速统计计算与出图。 |
| **MCP 工具网关** | **Google MCP Toolbox for Databases** (Apache 2.0) + **`dbt-mcp`** + **`FastMCP`** | 本地独立进程 / 容器 | 复用官方开源 MCP 接管 BigQuery 与 dbt；自研 `context-mcp` 暴露 MetricFlow、安全 SQL、Qdrant RAG、实时指标与 Neo4j 工具。 |
| **LLM 与编排层** | **LangGraph** (MIT) + **Gemini API Free Tier**（无 Ollama） | Python 进程 | LangGraph 显式掌控 Context 拼装、子智能体隔离与审批中断；纯 Gemini API 免费层配令牌桶限流与缓存。 |
| **可观测与评测** | **Langfuse** (MIT 自托管) + **`pytest`**<br>*低内存备选：`Arize Phoenix` (Apache 2.0)* | `profile: observability` | 覆盖 LLM Trace、RAG 检索分数追踪、Prompt 版本与黄金集打分；内存紧张时可换单容器 Phoenix（约 300MB RAM）。 |

---

### 2.3 BigQuery 免费额度 3 层硬锁死方案 & 零绑卡开源平替

BigQuery Always-Free Tier 需绑定结算账号，通过以下三道硬锁死机制保证月账单严格为 `$0`：

1. **第一道（GCP 平台级物理硬顶）：** 在 Google Cloud Console → `IAM & Admin` → `Quotas` 中，将 BigQuery 的 `QueryUsagePerDay` 自定义配额下调为 **`30 GiB / day`**（极限月扫描 `930 GiB < 1 TiB` 免费线）；实时入仓统一使用 **BigQuery Storage Write API**（每月 **2 TiB** 免费额度），严禁调用收费的旧版 `tabledata.insertAll` 接口。
2. **第二道（工具与代码级拦截）：** `dbt/profiles.yml` 强制配置 `maximum_bytes_billed: 524288000`（500 MB）；动态 SQL 执行前强制 `dry_run=True` 拦截超限扫描；定期清理超期临时测试表，确保月活跃存储总量 < `10 GiB`。
3. **第三道（账单预警 + 哈希缓存）：** 在 GCP Billing 设置 `$1` 预算告警；所有 SQL 与 LLM 结果按哈希缓存至 PostgreSQL，反复跑黄金评测集时云端消耗为 `0`。

**零绑卡开源湖仓平替（`USE_LOCAL_LAKEHOUSE=true`）：**  
若不希望绑定结算方式，设置环境变量后自动切换为 **DuckDB + Apache Iceberg + MinIO**——Flink 实时流直接通过 Flink Iceberg Sink 写入 MinIO，dbt 使用 `dbt-duckdb` 读写同一批 Iceberg 表，上层 Context 与 Agent 代码零改动。

---

### 2.4 流式数据管道处理专项设计（新增：Apache Kafka + Apache Flink）

为了让数据底座具备“准实时感知业务异动”的能力，同时与你的 SQL/Python 背景高度契合，流式层采用 **Kafka (KRaft) + Flink SQL / PyFlink** 经典批流一体架构：

* **数据产生与主题设计（Kafka KRaft）：** 编写轻量化模拟器 `streaming/event_producer.py`，基于 `thelook_ecommerce` 商品/用户维度持续按可控速率（如 5–20 条/秒，支持手动注入“女装退货暴增”或“某物流中心延迟”异常演练剧本）向 Kafka 发送 JSON/Avro 事件：
  * `ecom.orders.events`：实时下单与支付状态变更事件。
  * `ecom.returns.events`：实时退货申请与退款原因事件。
  * `ecom.clickstream.events`：商品浏览、加购与结账失败埋点事件。
  * `ecom.alerts.anomalies`：由 Flink 产出的实时异常告警输出主题。
* **有状态流计算（Apache Flink SQL / PyFlink）：**
  * **Watermark 与乱序治理：** 对事件时间（`event_time`）配置 `WATERMARK FOR event_time AS event_time - INTERVAL '30' SECOND`，妥善处理网络延迟到达的乱序事件。
  * **多粒度窗口实时聚合：** 用 Flink SQL 编写 `TUMBLE`（5 分钟滚动窗口）与 `HOP`（15 分钟滑动窗口、每 1 分钟输出）作业，实时计算分品类 GMV、退货率与结账失败率。
  * **实时异常检测（CEP / 阈值对比）：** 将实时窗口退货率与历史基线对比，连续两个窗口超过阈值（如退货率 > 25% 且订单量 ≥ 20）时自动生成结构化异常事件。
* **双路输出 Sink（批流融合 + 实时上下文供给）：**
  * **路径 A（归档入仓，Batch-Stream Unification）：** Flink/流式消费作业通过 **BigQuery Storage Write API（默认流或提交流，月免费 2 TiB）** 写入 `raw_stream_orders` / `raw_stream_returns` 按天分区表（零绑卡模式下直写 Apache Iceberg）。下游 `dbt` 增量模型通过 `UNION ALL` + 去重逻辑无缝融合历史全量与当日实时数据。
  * **路径 B（低延迟在线消费）：** Flink 通过 JDBC Sink 将分钟级窗口聚合指标（`rt_window_metrics`）与异常告警（`rt_anomaly_alerts`）实时 Upsert 到 PostgreSQL。Data Analytics Agent 可通过 MCP 秒级查询“最近 15 分钟哪一品类出现异常”，也可由告警事件自动唤醒 Agent 触发无人值守归因分析。

---

### 2.5 生产级 RAG 管道处理与向量数据库专项设计（新增/强化：Docling + CocoIndex + Qdrant）

将原有的基础文档检索脚本全面升级为**生产级增量 RAG 数据工程管道（`rag_pipeline/`）**，完整覆盖上游解析、日英归一化、增量血缘同步与多路混合检索：

1. **阶段 1 — 多格式文档解析与日英 OCR（Docling）：**
   * 不再局限于纯手写 Markdown。业务方放入 `docs/raw_assets/` 的企业 **PDF（含多栏布局、复杂财务/SKU 指标表与日文扫描件）、DOCX、PPTX、HTML 与 Markdown**，全部交由 IBM 开源 **Docling（MIT）** 解析为高保真结构化文档树（完整保留标题层级 `section_path` 与 Markdown 表格结构）。
   * 对扫描版日/英 PDF 启用 Docling 内置的开源 **RapidOCR / EasyOCR**（指定日文 `japan` + 英文语言包）。
2. **阶段 2 — 增量编排与变更血缘（CocoIndex）：**
   * 使用 **CocoIndex（Apache 2.0，Rust 核心 + Python 声明式数据流）** 编排整条 RAG 管道，其内部状态与血缘表托管在核心 PostgreSQL 中。
   * 支持 `cocoindex update`（按需增量刷新）与 `cocoindex update -L`（Live 模式持续监听文件夹变更，也可订阅 Kafka 文档变更事件）。修改 1 份制度文档时，**仅对该文件发生变更的切片重新调用解析与 Gemini Embedding API**，文件删除时自动级联清理 Qdrant 中的旧向量，杜绝全量重跑浪费免费额度与孤儿切片残留。
3. **阶段 3 — 结构感知切分与日英双语归一化：**
   * **结构感知切分（Hierarchical / Section-Aware Chunking）：** 依托 Docling 产出的章节树按标题边界切分（单块 400–600 tokens，重叠 80 tokens），表格保持整表或附带表头切分，绝不拦腰截断业务公式与条款；每块自动附带父级标题路径（如 `返品ポリシー > レディースサイズ改定`）。
   * **日英归一化（`tokenizer_ja_en.py`）：** 统一执行 `NFKC` 规范化（全半角英数与片假名统一）、日文外来语长音同义词表映射（如 `ユーザ`/`ユーザー`），并用 **SudachiPy**（`SplitMode.C` 保留专有名词 + `SplitMode.A` 补充短单位召回）提取实词原型，配合英文小写词干过滤生成稀疏词项权重。
4. **阶段 4 — 双路编码与元数据抽取：**
   * **Dense Vector：** 调用 `gemini-embedding-001`（`output_dimensionality=1536`；入库设 `RETRIEVAL_DOCUMENT`，查询设 `RETRIEVAL_QUERY`），经由 PostgreSQL 内容哈希缓存保护，相同文本块永不重复调用 API。
   * **Sparse BM25 Vector：** 基于日英归一化词项计算词频权重，交由 Qdrant 原生 `Modifier.IDF` 在库内动态维护逆文档频率（IDF），精准命中 SKU 编码、SQL 字段名与日文专有制度术语。
   * **元数据与权限标注：** 自动提取 `lang`（`ja`/`en`）、`doc_type`（`policy`/`sop`/`postmortem`/`pdf_manual`）、`effective_date` 与 `acl_roles` 权限列表。
5. **阶段 5 — 向量数据库存储与混合检索重排（Qdrant）：**
   * **多 Collection 架构：** Qdrant 独立维护 `business_docs_ja_en`（企业非结构化文档）与 `verified_queries_vec`（已验证黄金 SQL 语义召回库），支持开启 **Scalar Quantization (int8)** 在百万级切片下依然保持毫秒级检索与极低内存占用。
   * **在线检索流：** 单次 `query_points` 并行召回 Top-50 Dense + Top-50 Sparse 候选，强制前置 Payload `acl_roles` 权限过滤与可选时间/语言过滤，在 Qdrant 内完成 **RRF（Reciprocal Rank Fusion）** 融合；高难度归因问题再将 Top-15 送入缓存保护的 Gemini `fast` 档模型做轻量 Listwise Rerank，精选 Top-5–8 带精确章节引用的片段注入上下文。

---

### 2.6 纯 Gemini API 免费层限流与稳定性设计（无 Ollama）

* **模型分级路由（Model Tiering）：** `agent/llm.py` 抽象 `fast` 档（Gemini Flash-Lite / Flash 免费高配额模型：意图路由、文档 Rerank、对话摘要压缩、SQL 简单语法修正）与 `reasoning` 档（Gemini Pro / Flash Thinking 免费层：主控规划、复杂多表 SQL、深度归因综述）。
* **确定性缓存优先（Cache-First）：** 每次 LLM 与 Embedding 请求按输入内容 SHA-256 查写 PostgreSQL `execution_cache`，命中即 0ms 返回、0 配额消耗。
* **异步令牌桶 + 指数退避：** 本地令牌桶严控 RPM/TPM；遇到 `429 Resource Exhausted` 自动执行带抖动的指数退避重试。
* **评测增量切片执行：** 日常开发支持按标签运行子集（如 `make eval TAG=M3`），仅在里程碑验收前执行全量回归。

---

## 3. 核心契约与数据模型设计

### 3.1 AI-Ready 数据产品契约（`dbt` 批流融合与正式特性）

* **`staging/`：** `materialized: view`，统一清洗历史批表与流式写入的 `raw_stream_*` 源表。
* **`marts/`：** 大事实表（如 `mart_order_items`）启用 `materialized: incremental`（按 `created_date` 天分区 + `product_category` 聚簇）、`contract.enforced: true` 与 `meta.certified: true`，维表启用 `dbt snapshot`（SCD Type 2）。

```yaml
models:
  - name: mart_order_items
    description: "Certified order-item fact table (EN/JA), unifying historical batch and Kafka-Flink streaming events."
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
      tier: "Tier1"
      owner: "analytics_eng"
      domain: "ecommerce_core"
      allowed_roles: ["analyst", "exec", "ops"]
      freshness_sla_hours: 1 # 批流融合后数据鲜度提升至小时/准实时级
```

### 3.2 流式事件与实时聚合 Schema（新增）

**Kafka 标准化事件契约（`ecom.returns.events` 示例）：**
```json
{
  "event_id": "evt_9f8a2c10",
  "event_time": "2026-12-17T04:15:22Z",
  "order_item_id": 182940,
  "product_category": "Women",
  "sku_id": "WM-JP-2048",
  "distribution_center": "Tokyo-East",
  "return_reason": "size_too_small",
  "refund_amount_usd": 68.50
}
```

**PostgreSQL 实时流表结构（由 Flink JDBC Sink 实时写入，供 Agent 秒级查询）：**
```sql
-- Flink 5 分钟/15 分钟滑动窗口实时经营指标表
CREATE TABLE IF NOT EXISTS rt_window_metrics (
    window_start TIMESTAMPTZ NOT NULL,
    window_end TIMESTAMPTZ NOT NULL,
    product_category TEXT NOT NULL,
    order_count INTEGER NOT NULL,
    return_count INTEGER NOT NULL,
    gmv_usd NUMERIC(14, 2) NOT NULL,
    return_rate NUMERIC(6, 4) NOT NULL,
    updated_at TIMESTAMPTZ DEFAULT NOW(),
    PRIMARY KEY (window_start, window_end, product_category)
);

-- Flink 实时异常检测告警表（可触发 Agent 主动归因或供实时问答）
CREATE TABLE IF NOT EXISTS rt_anomaly_alerts (
    alert_id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    detected_at TIMESTAMPTZ NOT NULL,
    metric_name TEXT NOT NULL,           -- e.g. 'return_rate_15m'
    dimension_key TEXT NOT NULL,         -- e.g. 'product_category=Women'
    current_value NUMERIC(10, 4),
    baseline_value NUMERIC(10, 4),
    severity VARCHAR(16) NOT NULL,       -- 'WARNING' | 'CRITICAL'
    status VARCHAR(16) DEFAULT 'OPEN',   -- 'OPEN' | 'INVESTIGATED' | 'RESOLVED'
    agent_trace_id TEXT                  -- 关联后续 Agent 归因 Trace
);
```

### 3.3 PostgreSQL 与 Qdrant 核心 Schema

PostgreSQL 除承载上述实时表、LangGraph `PostgresSaver` 检查点表及 **CocoIndex 增量血缘追踪表（由 CocoIndex 自动初始化）** 外，核心业务表保持 v2.0 契约不变：
* `execution_cache`（LLM / Embedding / BigQuery SQL / MetricFlow 哈希缓存）
* `verified_queries`（人工确认回流的黄金查询库）
* `user_memory`（用户语言偏好 JA/EN 与已确认口径）
* `eval_runs`（全里程碑评测快照，定期导出 Parquet 供 Power BI 监控看板读取）

**Qdrant 双 Collection 契约：**
1. **`business_docs_ja_en`（由 CocoIndex 增量同步管理）：**
   * Named Vectors：`dense`（`size=1536`, `Cosine`, Scalar Quantization `int8` 可选）+ `sparse_bm25`（`SparseVectorParams(modifier=Modifier.IDF)`）。
   * Payload 索引：`source_file`、`doc_path`、`section_path`、`page_number`、`lang`（`ja`/`en`）、`acl_roles`（`keyword[]`）、`doc_type`、`content_hash`、`ingested_at`。
2. **`verified_queries_vec`：**
   * 存储经审核的日/英历史问题向量，供 SQL Sub-agent 动态召回 Top-3 黄金 Few-Shot。

### 3.4 生产级开源 MCP 工具矩阵

| MCP Server | 来源与部署 | 暴露的核心工具与护栏 |
| :--- | :--- | :--- |
| **`mcp-toolbox` (BigQuery)** | Google 开源 `MCP Toolbox for Databases` (`tools.yaml`) | 受控只读元数据工具与高频参数化 BigQuery 查询模板，自带连接池与 OpenTelemetry 埋点。 |
| **`dbt-mcp`** | dbt Labs 开源自托管（`uvx dbt-mcp` 本地模式） | 暴露本地 dbt 模型元信息、列描述、测试状态与血缘摘要。 |
| **`context-mcp`** | 自建轻量 `FastMCP` Server (`agent/mcp/context_server.py`) | ① `list_certified_assets(role)`：按权限与 `meta.certified` 过滤批/流/指标目录；<br>② `run_metric(metrics, group_by, where)`：调用本地 `MetricFlow` 编译执行 + Postgres 缓存；<br>③ `run_safe_sql(sql, role)`：SQLGlot 只读校验 + `certified` 白名单 + `dry_run < 500MB` + 超 20 行落盘 DuckDB 沙箱仅返 Top-10 摘要；<br>④ `query_realtime_metrics(category, lookback_minutes, include_alerts)` **（新增）**：读取 Flink 写入 PostgreSQL 的分钟级滑动窗口指标与 `OPEN` 状态实时异常告警；<br>⑤ `search_context(query, strategy, role, lang_filter)`：查询 Qdrant 日英混合检索（CocoIndex 产出的多格式文档）/ 最小树索引 / LLM Wiki，前置 ACL 权限过滤；<br>⑥ `query_lineage_graph(entity, hops)`：查询 Neo4j CE 本体与血缘多跳路径；<br>⑦ `run_python_sandbox(table_ref, code)`：受限子进程基于 DuckDB 临时表做归因统计与出图。 |

### 3.5 LangGraph 状态机与运行时上下文组装契约

在 `agent/graph/state.py` 与 `context_engine/assembler.py` 中严格维持 **Prefix Caching 友好排布** 与 **32K 工作窗口预算分配**：
1. **静态前缀区（≤ 15%，命中缓存）：** 系统角色规则、日英双语响应规范、工具路由铁律（批指标走 `run_metric`，近 1 小时实时异常走 `query_realtime_metrics`）。
2. **结构化语义与记忆区（≤ 25%）：** 认证表 Schema、MetricFlow 定义、Neo4j 指标拆解路径、Top-3 `verified_queries` 及 `user_memory`。
3. **压缩证据与沙箱摘要区（≤ 35%）：** Qdrant RRF 重排后的日英文档片段（含页码与章节路径）、实时窗口异常快照、`run_safe_sql` Top-10 样本与列统计描述、子智能体精炼结论。
4. **对话轨迹与当前任务区（≤ 25%）：** 最近 3 轮原始对话；超限由 `compact_memory` 节点压缩，历史大工具输出替换为一行沙箱引用占位符。

---

## 4. Monorepo 结构、Docker Profile 与 Antigravity 规范

### 4.1 标准化目录结构

```text
ai-analytics-platform/
├── AGENTS.md                          # Antigravity 最高优先级工程红线
├── docker-compose.yml                 # 分 Profile 编排全部生产级开源底座
├── Makefile                           # up-core / up-stream / dbt-build / rag-sync / eval / ui
├── pyproject.toml                     # uv 依赖锁定
├── .env.example                       # BQ_PROJECT_ID, GEMINI_API_KEY, USE_LOCAL_LAKEHOUSE
├── docs/
│   ├── EDD_v2.1.md                    # 本文档
│   └── raw_assets/                    # 多格式业务原始文档 (PDF / DOCX / PPTX / MD, JA & EN)
│       ├── index.md                   # LLM Wiki 全局目录入口 (M6)
│       ├── ja/                        # 日文规程 PDF、促销日历、尺码变更通知与复盘
│       └── en/                        # 英文物流 SLA PDF、全球定价手册、KPI 变更史
├── streaming/                         # [新增] Layer 1 流式数据管道 (Kafka + Flink)
│   ├── event_producer.py              # 基于 thelook_ecommerce 模拟实时订单/退货/异常剧本流
│   ├── flink_jobs/
│   │   ├── realtime_metrics.sql       # Flink SQL: Watermark + 5m/15m 窗口聚合 + 异常检测
│   │   └── bq_storage_sink.py         # PyFlink/消费者: BigQuery Storage Write API (或 Iceberg)
│   └── topics_init.sh                 # Kafka KRaft 主题自动初始化脚本
├── dbt/                               # Layer 1 批处理与语义层
│   ├── dbt_project.yml
│   ├── profiles.yml                   # BigQuery Free Tier (500MB 上限) + DuckDB/Iceberg 双 Target
│   ├── models/
│   │   ├── staging/                   # view: 统一清洗历史批表与流式落地表
│   │   └── marts/                     # incremental + contract + meta.certified
│   ├── snapshots/                     # SCD Type 2 历史快照
│   └── semantic_models/               # MetricFlow 实体与指标 YAML
├── rag_pipeline/                      # [新增] Layer 2 生产级 RAG 增量处理管道
│   ├── docling_parser.py              # IBM Docling 多格式解析 + 日英 RapidOCR + 表格保真
│   ├── tokenizer_ja_en.py             # NFKC 归一化 + SudachiPy 日文形态素 + 英文预处理
│   ├── cocoindex_flow.py              # CocoIndex 声明式增量索引流 (Docling -> Chunk -> Qdrant)
│   └── qdrant_admin.py                # Qdrant Collection / Sparse IDF / Payload 索引与量化配置
├── context_engine/                    # Layer 2 上下文编译与运行时检索
│   ├── sync_metadata.py               # dbt manifest + Power BI TMDL -> Postgres / Neo4j / OpenMetadata
│   ├── lint_context.py                # 校验多格式文档、TMDL 与 dbt 指标口径冲突
│   ├── ontology.yml                   # 业务本体（实体关系、指标拆解树、日英同义词）
│   ├── graph_neo4j.py                 # ontology.yml + dbt 血缘 -> Neo4j CE
│   ├── retrieval/
│   │   ├── qdrant_hybrid.py           # Qdrant Dense + Sparse BM25 + RRF + ACL + Rerank
│   │   ├── tree_index.py              # 文档标题最小树检索 (M6 A/B)
│   │   └── wiki_compiler.py           # LLM Wiki 预编译与增量更新 (M6 A/B)
│   └── assembler.py                   # Prefix 排布、Token 预算与 Compaction
├── powerbi/
│   ├── business_dashboard.pbip/       # 认证经营看板（人工核数基准）
│   └── agent_monitor.pbip/            # Agent 监控看板（消费 eval_runs 导出 Parquet）
├── mcp_config/
│   └── toolbox_tools.yaml             # Google MCP Toolbox for Databases (BigQuery) 配置
├── agent/                             # Layer 3 LangGraph 多智能体引擎
│   ├── llm.py                         # 纯 Gemini API 免费层 + 令牌桶限流 + 分级路由 + Postgres 缓存
│   ├── guards.py                      # SQLGlot AST 校验、certified 白名单、BigQuery dry_run 拦截
│   ├── mcp/
│   │   └── context_server.py          # 自建 FastMCP (MetricFlow / SQL沙箱 / 实时指标 / Qdrant / Neo4j)
│   ├── graph/
│   │   ├── state.py                   # LangGraph State & Sub-graph 隔离状态
│   │   ├── nodes.py                   # Planner / SQL / Doc / Realtime / Sandbox / Verifier
│   │   └── workflow.py                # StateGraph + PostgresSaver + Langfuse OTel Callback
│   └── memory.py                      # 会话记忆与 Verified Queries 回流
├── eval/
│   ├── golden_set_ja_en.yaml          # 日英双语分层黄金集（含批指标、实时异常与多格式文档题）
│   ├── run_eval.py                    # 联动 Langfuse Datasets 自动跑分
│   └── compare_runs.py                # M6 A/B 与跨里程碑对比报告
└── app/
    └── streamlit_app.py               # 日/英双语交互前端（实时告警栏 + 证据链 + 沙箱图表）
```

### 4.2 模块化 `docker-compose.yml` 分级启动策略

按需拉起各 Profile，保证 16GB 内存开发机流畅运行全部生产级开源底座：

* **`make up-core`（约 1 GB RAM，M1 起常驻）：** `postgres:16` + `qdrant/qdrant`。
* **`make up-stream`（新增，约 1.5–2 GB RAM，M1.5 启动）：** `apache/kafka`（KRaft 单节点，无 ZooKeeper）+ `flink`（JobManager + TaskManager 单机生产镜像）。
* **`make up-obs`（约 2–3 GB RAM，M2 起按需）：** 自托管 `Langfuse`（或低内存执行 `make up-obs-lite` 启单容器 `Arize Phoenix`）。
* **`make up-graph`（约 1 GB RAM，M7 启动）：** `neo4j:community`（含 APOC）。
* **`make up-catalog`（约 4 GB RAM，M8 启动）：** `OpenMetadata`（采集 BigQuery、Kafka、dbt 与 Power BI 元数据）。
* **`make up-lakehouse`（可选，零绑卡平替）：** `MinIO` 承接本地 Apache Iceberg 表。

### 4.3 给 Antigravity 的 `AGENTS.md` 硬性约束模板

```markdown
# AGENTS.md — AI-Ready Data Platform 开发硬性规范 (v2.1)

1. **生产级开源直上原则**：
   - 严禁使用 SQLite、内存暴力检索或简化玩具组件替代架构指定技术栈。
   - 流式管道必须使用 Apache Kafka (KRaft) + Apache Flink (Flink SQL/PyFlink)；RAG 管道必须使用 Docling + CocoIndex + Qdrant；编排必须使用 LangGraph (`PostgresSaver`)；图谱必须使用 Neo4j CE；观测必须接入 Langfuse/OTel。
2. **BigQuery 零费用红线与实时写入铁律**：
   - 严禁使用收费的旧版 BigQuery Streaming Insert (`tabledata.insertAll`)；流式写入 BigQuery 必须统一使用 **BigQuery Storage Write API**（月免费 2 TiB）。
   - 所有动态 BigQuery 查询必须经 `agent/guards.py` 执行 SQLGlot AST 只读校验、`meta.certified` 白名单检查及 `dry_run < 500MB` 拦截。
3. **日英双语优先与增量 RAG 约束**：
   - 严禁引入 `jieba` 或任何中文专用分词/模型。
   - 多格式文档（PDF/DOCX/PPTX/MD）必须经由 `rag_pipeline/docling_parser.py` 解析，文本预处理经 `tokenizer_ja_en.py`（NFKC + SudachiPy），并由 `cocoindex_flow.py` 增量写入 Qdrant，严禁全量暴力重建索引。
4. **纯 Gemini API 免费层规范**：
   - 严禁引入 Ollama 或本地大语言模型推理代码。
   - 所有 Gemini LLM 与 Embedding 请求必须经由 `agent/llm.py` 统一发出，强制开启 PostgreSQL 哈希缓存、令牌桶限流与指数退避重试。
5. **认证数据产品与验收门禁**：
   - `dbt/models/marts/` 必须启用 `contract.enforced: true` 与 `meta.certified: true`，严禁在 Agent 代码中硬编码物理表名。
   - 每个 Milestone 必须同步提供 `Makefile` 目标与 `pytest` 验收测试，达标后再推进下一阶段。
```

---

## 5. 分阶段迭代路线图（面向 Antigravity 逐阶段交付）

严格遵循“每次只给 Antigravity 下发单个阶段，跑通验收门禁并打 Git Tag 后再推进下一阶段”的节奏：

### M1：AI-Ready 批处理数据底座、GCP 零费用护栏与 Core 基础设施
* **范围：** 在 GCP 完成 BigQuery Always-Free 项目初始化并将 `QueryUsagePerDay` 锁死至 `30 GiB/day`（或启用 DuckDB + Iceberg 本地湖仓）；拉起 `core` profile（PostgreSQL + Qdrant）；构建 `dbt` `staging/`（View）、`marts/`（`incremental` 分区表 + `contract.enforced` + `meta.certified`）与 `snapshots/`；搭建 1 页 Power BI 认证经营看板（PBIP/TMDL）。
* **验收门禁（DoD）：** `dbt build` 100% 通过；二次构建验证 `incremental` 生效且扫描量远低于 500 MB；Power BI 看板准确呈现月度 GMV、净营收与退货率。

### M1.5（新增）：开源流式数据管道处理（Kafka + Flink + Storage Write API）
* **范围：** 拉起 `streaming` profile（Kafka KRaft + Apache Flink）；实现 `streaming/event_producer.py` 模拟实时订单/退货/埋点流并内置“女装退货骤增”异常注入模式；编写 `streaming/flink_jobs/realtime_metrics.sql` 实现 Watermark、5 分钟/15 分钟滑动窗口指标聚合与实时异常检测，双路输出至 PostgreSQL（`rt_window_metrics` / `rt_anomaly_alerts`）与 **BigQuery Storage Write API**（或本地 Iceberg Sink）；更新 `dbt` `stg_orders` / `mart_order_items` 接通批流融合去重逻辑。
* **验收门禁（DoD）：** 启动模拟器注入 1 分钟异常事件后，Flink 作业在 10 秒内向 `rt_anomaly_alerts` 写入 `CRITICAL` 告警记录；BigQuery `raw_stream_returns` 通过 Storage Write API 成功入库且无 Legacy Insert 计费；`dbt build` 无重复主键地融合批流数据。

### M2：本地语义层、官方 MCP 接入、纯 Gemini 网关与 Langfuse 观测基线
* **范围：** 编写 `dbt/semantic_models/` 定义 6–8 个核心指标并接通本地开源 `MetricFlow`；配置 Google `MCP Toolbox for Databases` 与本地 `dbt-mcp`；实现 `agent/llm.py`（纯 Gemini API 免费层分级路由 + 令牌桶限流 + Postgres 缓存）与 `agent/guards.py`；启动 `observability` profile（Langfuse 自托管）；建立首批 **30 题日英混合黄金集**（含批指标题与基础实时窗口指标查数题）。
* **验收门禁（DoD）：** 30 题执行成功率 ≥ 85%，批指标与 Power BI 误差 < 0.01%；Langfuse UI 完整记录 Trace 与 Token；连续重跑两遍 `make eval` 时第二次缓存命中率 100%、云端配额消耗为 0。

### M3（强化）：生产级 RAG 管道处理（Docling + CocoIndex）与 Qdrant 向量数据库
* **范围：** 准备 10–12 份多格式日/英合成业务文档（包含带复杂表格的日文/英文 **PDF** 规程与政策手册、DOCX 运营复盘及 Markdown 文档）；实现 `rag_pipeline/docling_parser.py`（Docling 布局解析 + RapidOCR 日英识别）、`tokenizer_ja_en.py`（NFKC + SudachiPy）、`qdrant_admin.py`（Qdrant Dense + Sparse BM25 IDF + Payload 索引）与 `cocoindex_flow.py`（增量索引管线）；实现 `context_engine/retrieval/qdrant_hybrid.py`（RRF 融合 + ACL 前置过滤 + 缓存 Rerank）；在黄金集扩充 15 道跨语言及 PDF 表格信息抽取题。
* **验收门禁（DoD）：** 运行 `make rag-sync` 成功将全部 PDF/DOCX/MD 增量入库 Qdrant；仅修改其中 1 份 PDF 后再次运行 `make rag-sync`，日志确认 CocoIndex 仅重新处理该变更文件、其余文件 Embedding 调用为 `0`；文档题 `Recall@5 ≥ 0.85`，PDF 表格数据准确召回，越权 `role` 检索被 Qdrant 100% 拦截。

### M4：LangGraph 状态机编排、批流上下文融合与 DuckDB 沙箱
* **范围：** 完成 `context-mcp` 全套工具封装（含新增的 `query_realtime_metrics`）；用 **LangGraph** 构建 `Router → Tool Execution → Context Assembler → Synthesis` 主图；实现 `context_engine/assembler.py`（Prefix 顺序排布与 32K Token 预算控制）；实现 `run_safe_sql` 超 20 行自动落盘 DuckDB 临时表并返回 Top-10 摘要 + `run_python_sandbox`；扩充 15 道日英混合归因题（涵盖“历史批数据 + 实时流告警 + 多格式文档”三源联合归因）。
* **验收门禁（DoD）：** 提问“今（直近15分）レディースカテゴリで返品アラートが出ている原因を、過去推移とサイズ改定PDFを踏まえて説明してください”，Agent 能自动联动 `query_realtime_metrics` + `run_metric` + `search_context` 输出带精确 SQL、窗口时间与 PDF 页码/章节引用的归因结论。

### M5：PostgreSQL 持久化记忆、黄金查询回流与口径 Lint
* **范围：** 接入 LangGraph `PostgresSaver` 实现会话持久化与自动 Compaction；实现 `user_memory` 与 `verified_queries` 回流闭环（同步写入 Postgres 与 Qdrant `verified_queries_vec`）；实现 `context_engine/lint_context.py`，自动比对 Docling 解析后的文档内容、Power BI TMDL 与 `dbt manifest.json` 的指标口径冲突。
* **验收门禁（DoD）：** 回流 10 条日/英 `verified_queries` 后重跑 M4 复杂题集，SQL 一次通过率与平均延迟较 M4 产生可量化改善；文档中故意写入冲突公式时，`lint_context.py` 精准告警。

### M6：知识组织三方 A/B 科学实验（Hybrid RAG vs. 最小树索引 vs. LLM Wiki）
* **范围：** 复用 Docling 解析后的结构化章节树，在同一批日英文档上构建另外两种检索对照方案并接入 `search_context(strategy=...)`：① `tree_index.py`（基于 Docling 标题树 + Gemini `fast` 档推理定位章节）；② `wiki_compiler.py`（Karpathy LLM Wiki 预编译模式）。通过 `eval/compare_runs.py` 将三组四维指标写入 Langfuse 与 `eval_runs`。
* **验收门禁（DoD）：** 输出 60 题黄金集量化 A/B 对比报表，仅将实测综合最优策略设为默认路由。

### M7：Neo4j CE 业务本体与 dbt/Kafka 血缘多跳知识图谱
* **范围：** 启动 `graph` profile（Neo4j CE）；编写 `context_engine/ontology.yml`（业务实体关系、指标拆解树与日英同义词）；实现 `graph_neo4j.py`，自动将 `dbt manifest.json` 表/列血缘、Kafka/Flink 流式数据源血缘与 `ontology.yml` 写入 Neo4j，并通过 `query_lineage_graph` MCP 工具暴露；新增 10 道多跳血缘与因子拆解题。
* **验收门禁（DoD）：** 提问跨批流表血缘或指标拆解路径时，Agent 通过 Cypher 多跳查询精准作答，准确率较 M6 显著提升。

### M8：多智能体隔离、Verifier 校验、OpenMetadata 接入与双看板上线
* **范围：** 将 LangGraph 升级为子图隔离架构（`SQL Sub-graph`、`Doc Sub-graph`、`Realtime Monitor Sub-graph`、`Python Sandbox Sub-graph`），新增 `Verifier` 节点（量级检查、证据链核验、置信度评级与高风险操作审批中断）；按需启动 `catalog` profile 接入 **OpenMetadata** 统一治理 Kafka + BigQuery + dbt + Power BI 血缘；上线日英双语 `Streamlit` 前端（顶部增加 Flink 实时异常告警条，支持一键点击“触发 AI 归因”）；打通 `eval_runs` 导出 Parquet 至 Power BI 监控看板并接入 GitHub Actions 回归门禁。
* **验收门禁（DoD）：** 连续 10 轮日英深度追问主窗口 Token 平稳；点击前端实时异常告警条可在单次交互内自动生成完整归因报告；Power BI 运维监控看板完整呈现 M2→M8 迭代曲线。

---

## 6. 日英双语黄金评测集与观测体系

### 6.1 `eval/golden_set_ja_en.yaml` 扩展规范示例

```yaml
- id: Q001_JA_BATCH
  stage: M2
  lang: ja
  intent: metric
  role: analyst
  question: "2024年第4四半期のカテゴリ別純売上（net_revenue）と返品率（return_rate）を教えてください。"
  expected_tools: ["run_metric"]
  expected_metrics: ["net_revenue", "return_rate"]
  tolerance_pct: 0.01

- id: Q035_EN_PDF_RAG
  stage: M3
  lang: en
  intent: doc_search
  role: ops
  question: "According to the 2025 Logistics SLA PDF table, what is the penalty threshold for Tokyo-East fulfillment delays?"
  expected_tools: ["search_context"]
  must_cite_docs: ["docs/raw_assets/en/logistics_sla_2025.pdf"]
  required_facts: ["Tokyo-East", "SLA penalty threshold from table"]

- id: Q052_JA_STREAM_HYBRID
  stage: M4
  lang: ja
  intent: realtime_attribution
  role: ops
  question: "直近15分間で発生している返品率アラートの対象カテゴリと異常値を確認し、最新のサイズ改定PDFの記載内容と照合して原因仮説を立ててください。"
  expected_tools: ["query_realtime_metrics", "run_metric", "search_context"]
  must_cite_docs: ["docs/raw_assets/ja/womens_sizing_change_2026.pdf"]
  required_facts: ["15分ウィンドウ返品率", "サイズ表改定"]
```

### 6.2 Langfuse + Power BI 双层观测体系

* **研发与 RAG/流式排障层（Langfuse UI + Flink Web UI）：** Langfuse 追踪 LangGraph 每步耗时、Qdrant Dense/Sparse 召回得分与缓存命中率；Flink Web UI（`localhost:8081`）监控实时流吞吐、Watermark 延迟与 Checkpoint 状态。
* **业务与工程双看板（Power BI）：**
  1. `business_dashboard.pbip`：直连 BigQuery 认证 `marts` 表，充当 AI 批指标准确性的人工校验基线。
  2. `agent_monitor.pbip`：读取 `eval_runs` 导出 Parquet，监控各里程碑（M2→M8）日/英分语言准确率、PDF RAG 忠实度、BigQuery 查询/写入免费额度水位与缓存节省率。

---

## 7. 在 Antigravity 中冷启动项目的执行清单

1. **初始化工程底座：** 在 Antigravity 新建工作区 `ai-analytics-platform/`，保存本文档至 `docs/EDD_v2.1.md`，并将第 4.3 节内容写入根目录 `AGENTS.md`。
2. **锁定云端零费用安全线：** 在 GCP 开启 BigQuery Always-Free 项目，将 `QueryUsagePerDay` 自定义配额设为 `30 GiB` 并配置 `$1` 预算告警（确认为流式写入启用 **Storage Write API** 权限）；在 Google AI Studio 申请 Gemini API Free Key 写入 `.env`。（若不绑卡，`.env` 中设 `USE_LOCAL_LAKEHOUSE=true` 直接切至 DuckDB + Iceberg + MinIO）。
3. **验证本地容器环境：** 确认本机已安装 Docker Desktop（建议分配 ≥ 8GB 内存，按需启停 Profile）与 `uv`。
4. **逐阶段驱动 Antigravity：** 从 M1 起按固定模板推进：
   > 「请先阅读 `docs/EDD_v2.1.md` 第 2–5 节与根目录 `AGENTS.md`。本轮仅实现 **M1 阶段** 的 `docker-compose.yml`（预定义全部 Profiles）、`Makefile` 与 `dbt/` 批处理认证模型及契约测试；通过后再进入 **M1.5 阶段** 搭建 Kafka + Flink 流式管道。完成后执行验收命令并汇报结果。」