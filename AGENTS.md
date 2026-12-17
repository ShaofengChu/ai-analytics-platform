# AI-Ready Data Platform 开发硬性规范

1. **生产级开源直上原则**：
   - 严禁使用 SQLite、内存暴力检索或简化玩具组件替代架构指定技术栈。
   - 流式管道必须使用 Apache Kafka (KRaft) + Apache Flink (Flink SQL/PyFlink)；RAG 管道必须使用 Docling + CocoIndex + Qdrant；编排必须使用 LangGraph (`PostgresSaver`)；图谱必须使用 Neo4j CE；观测必须接入 Langfuse/OTel。
   - 可以根据需要使用Google Cloud的产品，但必须严格遵守免费额度的限额，不要产生费用。具体限额参照[Free Tier usage limits](https://docs.cloud.google.com/free/docs/free-cloud-features#free-tier-usage-limits)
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
