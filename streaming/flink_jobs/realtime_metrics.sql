-- AI-Ready Data Platform (EDD v2.1 M1.5)
-- Apache Flink 1.20 SQL Streaming Pipeline:
--   Kafka (ecom.orders.events, ecom.returns.events)
--   -> Watermark (30s) + 5m TUMBLE & 15m HOP (1m slide) Window Aggregations
--   -> Real-time Return Rate Anomaly Detection
--   -> PostgreSQL (rt_window_metrics, rt_anomaly_alerts) + Kafka (ecom.alerts.anomalies)

SET 'execution.runtime-mode' = 'streaming';
SET 'pipeline.name' = 'ai-platform-realtime-metrics';
SET 'parallelism.default' = '1';
SET 'execution.checkpointing.interval' = '30s';
SET 'table.local-time-zone' = 'UTC';
SET 'table.exec.source.idle-timeout' = '5s';

-- 1. Kafka Sources (ISO-8601 UTC event_time + 30s bounded out-of-orderness watermark)
CREATE TABLE kafka_orders_source (
    event_id STRING,
    event_time TIMESTAMP_LTZ(3),
    order_item_id BIGINT,
    order_id BIGINT,
    user_id BIGINT,
    product_id BIGINT,
    inventory_item_id BIGINT,
    order_status STRING,
    sale_price DECIMAL(14, 2),
    product_category STRING,
    sku_id STRING,
    distribution_center STRING,
    WATERMARK FOR event_time AS event_time - INTERVAL '30' SECOND
) WITH (
    'connector' = 'kafka',
    'topic' = 'ecom.orders.events',
    'properties.bootstrap.servers' = 'kafka:29092',
    'properties.group.id' = 'flink-realtime-orders',
    'scan.startup.mode' = 'earliest-offset',
    'format' = 'json',
    'json.timestamp-format.standard' = 'ISO-8601',
    'json.ignore-parse-errors' = 'true'
);

CREATE TABLE kafka_returns_source (
    event_id STRING,
    event_time TIMESTAMP_LTZ(3),
    order_item_id BIGINT,
    order_id BIGINT,
    user_id BIGINT,
    product_id BIGINT,
    product_category STRING,
    sku_id STRING,
    distribution_center STRING,
    return_reason STRING,
    refund_amount_usd DECIMAL(14, 2),
    WATERMARK FOR event_time AS event_time - INTERVAL '30' SECOND
) WITH (
    'connector' = 'kafka',
    'topic' = 'ecom.returns.events',
    'properties.bootstrap.servers' = 'kafka:29092',
    'properties.group.id' = 'flink-realtime-returns',
    'scan.startup.mode' = 'earliest-offset',
    'format' = 'json',
    'json.timestamp-format.standard' = 'ISO-8601',
    'json.ignore-parse-errors' = 'true'
);

-- 2. Unified Order & Return Event Stream
CREATE TEMPORARY VIEW v_unified_ecom_events AS
SELECT
    event_time,
    product_category,
    CAST(1 AS INT) AS is_order,
    CAST(0 AS INT) AS is_return,
    CASE WHEN order_status <> 'Cancelled' THEN sale_price ELSE CAST(0.00 AS DECIMAL(14, 2)) END AS gmv_amount
FROM kafka_orders_source
UNION ALL
SELECT
    event_time,
    product_category,
    CAST(0 AS INT) AS is_order,
    CAST(1 AS INT) AS is_return,
    CAST(0.00 AS DECIMAL(14, 2)) AS gmv_amount
FROM kafka_returns_source;

-- 3. Multi-Granularity Windowed Aggregations (15m HOP every 1m + 5m TUMBLE)
CREATE TEMPORARY VIEW v_metrics_hop_15m AS
SELECT
    CAST(window_start AS TIMESTAMP(3)) AS window_start,
    CAST(window_end AS TIMESTAMP(3)) AS window_end,
    product_category,
    CAST(SUM(is_order) AS INT) AS order_count,
    CAST(SUM(is_return) AS INT) AS return_count,
    CAST(SUM(gmv_amount) AS DECIMAL(14, 2)) AS gmv_usd,
    CAST(
        CASE
            WHEN SUM(is_order) = 0 THEN 0.0000
            WHEN CAST(SUM(is_return) AS DOUBLE) / CAST(SUM(is_order) AS DOUBLE) > 1.0 THEN 1.0000
            ELSE CAST(SUM(is_return) AS DOUBLE) / CAST(SUM(is_order) AS DOUBLE)
        END
        AS DECIMAL(6, 4)
    ) AS return_rate
FROM TABLE(
    HOP(TABLE v_unified_ecom_events, DESCRIPTOR(event_time), INTERVAL '1' MINUTE, INTERVAL '15' MINUTE)
)
GROUP BY window_start, window_end, product_category;

CREATE TEMPORARY VIEW v_metrics_tumble_5m AS
SELECT
    CAST(window_start AS TIMESTAMP(3)) AS window_start,
    CAST(window_end AS TIMESTAMP(3)) AS window_end,
    product_category,
    CAST(SUM(is_order) AS INT) AS order_count,
    CAST(SUM(is_return) AS INT) AS return_count,
    CAST(SUM(gmv_amount) AS DECIMAL(14, 2)) AS gmv_usd,
    CAST(
        CASE
            WHEN SUM(is_order) = 0 THEN 0.0000
            WHEN CAST(SUM(is_return) AS DOUBLE) / CAST(SUM(is_order) AS DOUBLE) > 1.0 THEN 1.0000
            ELSE CAST(SUM(is_return) AS DOUBLE) / CAST(SUM(is_order) AS DOUBLE)
        END
        AS DECIMAL(6, 4)
    ) AS return_rate
FROM TABLE(
    TUMBLE(TABLE v_unified_ecom_events, DESCRIPTOR(event_time), INTERVAL '5' MINUTE)
)
GROUP BY window_start, window_end, product_category;

-- 4. Anomaly Detection View (15m sliding window: return_rate > 25% AND order_count >= 20)
CREATE TEMPORARY VIEW v_return_rate_anomalies AS
SELECT
    CONCAT(
        SUBSTR(MD5(CONCAT('return_rate_15m|product_category=', product_category, '|', CAST(window_end AS STRING))), 1, 8), '-',
        SUBSTR(MD5(CONCAT('return_rate_15m|product_category=', product_category, '|', CAST(window_end AS STRING))), 9, 4), '-',
        SUBSTR(MD5(CONCAT('return_rate_15m|product_category=', product_category, '|', CAST(window_end AS STRING))), 13, 4), '-',
        SUBSTR(MD5(CONCAT('return_rate_15m|product_category=', product_category, '|', CAST(window_end AS STRING))), 17, 4), '-',
        SUBSTR(MD5(CONCAT('return_rate_15m|product_category=', product_category, '|', CAST(window_end AS STRING))), 21, 12)
    ) AS alert_id,
    window_end AS detected_at,
    'return_rate_15m' AS metric_name,
    CONCAT('product_category=', product_category) AS dimension_key,
    CAST(return_rate AS DECIMAL(10, 4)) AS current_value,
    CAST(0.1000 AS DECIMAL(10, 4)) AS baseline_value,
    CASE
        WHEN return_rate >= 0.3500 THEN 'CRITICAL'
        ELSE 'WARNING'
    END AS severity,
    'OPEN' AS status,
    CAST(NULL AS STRING) AS agent_trace_id
FROM v_metrics_hop_15m
WHERE order_count >= 20
  AND return_rate > 0.2500;

-- 5. Sinks: PostgreSQL rt_window_metrics, PostgreSQL rt_anomaly_alerts, Kafka ecom.alerts.anomalies
CREATE TABLE pg_rt_window_metrics (
    window_start TIMESTAMP(3),
    window_end TIMESTAMP(3),
    product_category STRING,
    order_count INT,
    return_count INT,
    gmv_usd DECIMAL(14, 2),
    return_rate DECIMAL(6, 4),
    updated_at TIMESTAMP(3),
    PRIMARY KEY (window_start, window_end, product_category) NOT ENFORCED
) WITH (
    'connector' = 'jdbc',
    'url' = 'jdbc:postgresql://postgres:5432/ai_analytics?stringtype=unspecified',
    'table-name' = 'rt_window_metrics',
    'username' = 'ai_analytics',
    'password' = 'ai_analytics_dev',
    'sink.buffer-flush.max-rows' = '1',
    'sink.buffer-flush.interval' = '1s'
);

CREATE TABLE pg_rt_anomaly_alerts (
    alert_id STRING,
    detected_at TIMESTAMP(3),
    metric_name STRING,
    dimension_key STRING,
    current_value DECIMAL(10, 4),
    baseline_value DECIMAL(10, 4),
    severity STRING,
    status STRING,
    agent_trace_id STRING,
    PRIMARY KEY (alert_id) NOT ENFORCED
) WITH (
    'connector' = 'jdbc',
    'url' = 'jdbc:postgresql://postgres:5432/ai_analytics?stringtype=unspecified',
    'table-name' = 'rt_anomaly_alerts',
    'username' = 'ai_analytics',
    'password' = 'ai_analytics_dev',
    'sink.buffer-flush.max-rows' = '1',
    'sink.buffer-flush.interval' = '1s'
);

CREATE TABLE kafka_alerts_anomalies_sink (
    alert_id STRING,
    detected_at TIMESTAMP(3),
    metric_name STRING,
    dimension_key STRING,
    current_value DECIMAL(10, 4),
    baseline_value DECIMAL(10, 4),
    severity STRING,
    status STRING
) WITH (
    'connector' = 'kafka',
    'topic' = 'ecom.alerts.anomalies',
    'properties.bootstrap.servers' = 'kafka:29092',
    'format' = 'json',
    'json.timestamp-format.standard' = 'ISO-8601'
);

-- 6. Submit all 3 sinks in a single Flink streaming Statement Set
EXECUTE STATEMENT SET BEGIN
    INSERT INTO pg_rt_window_metrics
    SELECT window_start, window_end, product_category, order_count, return_count, gmv_usd, return_rate, CAST(CURRENT_TIMESTAMP AS TIMESTAMP(3)) AS updated_at
    FROM v_metrics_hop_15m
    UNION ALL
    SELECT window_start, window_end, product_category, order_count, return_count, gmv_usd, return_rate, CAST(CURRENT_TIMESTAMP AS TIMESTAMP(3)) AS updated_at
    FROM v_metrics_tumble_5m;

    INSERT INTO pg_rt_anomaly_alerts
    SELECT alert_id, detected_at, metric_name, dimension_key, current_value, baseline_value, severity, status, agent_trace_id
    FROM v_return_rate_anomalies;

    INSERT INTO kafka_alerts_anomalies_sink
    SELECT alert_id, detected_at, metric_name, dimension_key, current_value, baseline_value, severity, status
    FROM v_return_rate_anomalies;
END;
