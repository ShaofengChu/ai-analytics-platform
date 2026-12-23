-- AI-Ready Data Platform (EDD v2.1) - Core PostgreSQL Schema
-- Hosted in database: ai_analytics

CREATE EXTENSION IF NOT EXISTS pgcrypto;

-- 1. Deterministic Cache Table (LLM / Embedding / BigQuery SQL / MetricFlow)
CREATE TABLE IF NOT EXISTS execution_cache (
    cache_key TEXT PRIMARY KEY,
    namespace TEXT NOT NULL,
    model_or_target TEXT,
    response_json JSONB NOT NULL,
    bytes_billed BIGINT DEFAULT 0,
    tokens_saved INTEGER DEFAULT 0,
    created_at TIMESTAMPTZ DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_execution_cache_namespace
    ON execution_cache (namespace, created_at DESC);

-- 2. Verified Golden Queries (Human-confirmed few-shot assets)
CREATE TABLE IF NOT EXISTS verified_queries (
    query_id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    question TEXT NOT NULL,
    lang VARCHAR(8) NOT NULL,
    intent_type VARCHAR(32) NOT NULL,
    canonical_sql TEXT NOT NULL,
    metrics_used TEXT[],
    verified_by TEXT,
    qdrant_point_id UUID,
    tool_plan_json JSONB,
    created_at TIMESTAMPTZ DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_verified_queries_lang_intent
    ON verified_queries (lang, intent_type, created_at DESC);

-- 3. Long-term User Memory (JA/EN preference & confirmed definitions)
CREATE TABLE IF NOT EXISTS user_memory (
    memory_id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    user_id TEXT NOT NULL,
    memory_type VARCHAR(32) NOT NULL,
    content TEXT NOT NULL,
    updated_at TIMESTAMPTZ DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_user_memory_user_updated
    ON user_memory (user_id, updated_at DESC);

-- 4. Evaluation & Cost Audit Snapshots (Exported to Parquet for Power BI)
CREATE TABLE IF NOT EXISTS eval_runs (
    run_id TEXT PRIMARY KEY,
    milestone VARCHAR(16) NOT NULL,
    strategy_tag TEXT NOT NULL,
    question_id TEXT NOT NULL,
    lang VARCHAR(8),
    passed BOOLEAN,
    faithfulness_score DOUBLE PRECISION,
    bq_bytes_scanned BIGINT,
    cache_hit BOOLEAN,
    total_tokens INTEGER,
    latency_ms INTEGER,
    langfuse_trace_id TEXT,
    created_at TIMESTAMPTZ DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_eval_runs_milestone
    ON eval_runs (milestone, created_at DESC);

-- 5. Flink 5m/15m Sliding Window Real-Time Metrics (M1.5+ JDBC Sink)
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

CREATE INDEX IF NOT EXISTS idx_rt_window_metrics_cat_end
    ON rt_window_metrics (product_category, window_end DESC);

-- 6. Flink Real-Time Anomaly Alerts (M1.5+ JDBC Sink)
CREATE TABLE IF NOT EXISTS rt_anomaly_alerts (
    alert_id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    detected_at TIMESTAMPTZ NOT NULL,
    metric_name TEXT NOT NULL,
    dimension_key TEXT NOT NULL,
    current_value NUMERIC(10, 4),
    baseline_value NUMERIC(10, 4),
    severity VARCHAR(16) NOT NULL,
    status VARCHAR(16) DEFAULT 'OPEN',
    agent_trace_id TEXT
);

CREATE INDEX IF NOT EXISTS idx_rt_anomaly_alerts_status_detected
    ON rt_anomaly_alerts (status, detected_at DESC);
