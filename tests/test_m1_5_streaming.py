"""M1.5 Streaming Pipeline Acceptance Tests (EDD v2.1).

Verifies:
1. Kafka KRaft topics exist (`ecom.orders.events`, `ecom.returns.events`, `ecom.clickstream.events`, `ecom.alerts.anomalies`).
2. Apache Flink 1.20 cluster is healthy and `ai-platform-realtime-metrics` job is RUNNING.
3. PostgreSQL `rt_window_metrics` and `rt_anomaly_alerts` contain the Women return-rate CRITICAL alert.
4. Kafka `ecom.alerts.anomalies` topic received the CRITICAL alert event.
5. BigQuery `raw_stream_orders` and `raw_stream_returns` are populated strictly via Storage Write API (no legacy insertAll).
6. dbt `mart_order_items` unifies both `batch` and `stream` data with zero duplicate primary keys.
"""

from __future__ import annotations

import json
import os
import uuid
from pathlib import Path

import httpx
import psycopg
from confluent_kafka import Consumer, KafkaError
from confluent_kafka.admin import AdminClient
from google.cloud import bigquery

ROOT_DIR = Path(__file__).resolve().parent.parent
MAX_BYTES_BILLED_CAP = 524_288_000  # 500 MB


def test_kafka_kraft_topics_exist() -> None:
    bootstrap = os.getenv("KAFKA_BOOTSTRAP_SERVERS", "localhost:9092")
    admin = AdminClient({"bootstrap.servers": bootstrap})
    metadata = admin.list_topics(timeout=10)
    topics = set(metadata.topics.keys())
    expected = {
        "ecom.orders.events",
        "ecom.returns.events",
        "ecom.clickstream.events",
        "ecom.alerts.anomalies",
    }
    missing = expected - topics
    assert not missing, f"Missing Kafka KRaft topics: {missing}"


def test_flink_cluster_and_realtime_job_running() -> None:
    flink_url = os.getenv("FLINK_REST_URL", "http://localhost:8081").rstrip("/")
    overview = httpx.get(f"{flink_url}/overview", timeout=5.0)
    assert overview.status_code == 200
    assert overview.json().get("taskmanagers", 0) >= 1, "No Flink TaskManagers registered"

    jobs_resp = httpx.get(f"{flink_url}/jobs/overview", timeout=5.0)
    assert jobs_resp.status_code == 200
    jobs = jobs_resp.json().get("jobs", [])
    running_jobs = [j for j in jobs if j.get("name") == "ai-platform-realtime-metrics" and j.get("state") == "RUNNING"]
    assert running_jobs, f"Flink job 'ai-platform-realtime-metrics' not RUNNING. Found: {jobs}"


def test_postgres_rt_window_metrics_and_critical_alert_populated() -> None:
    host = os.getenv("POSTGRES_HOST", "localhost")
    port = int(os.getenv("POSTGRES_PORT", "5432"))
    user = os.getenv("POSTGRES_USER", "ai_analytics")
    password = os.getenv("POSTGRES_PASSWORD", "ai_analytics_dev")
    dbname = os.getenv("POSTGRES_DB", "ai_analytics")

    with psycopg.connect(
        host=host, port=port, user=user, password=password, dbname=dbname, connect_timeout=5
    ) as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT product_category, order_count, return_count, return_rate
                FROM rt_window_metrics
                WHERE product_category = 'Women' AND order_count >= 20 AND return_rate > 0.25
                ORDER BY window_end DESC
                LIMIT 1
                """
            )
            metric_row = cur.fetchone()
            assert metric_row is not None, "Expected Women anomaly window in rt_window_metrics"

            cur.execute(
                """
                SELECT alert_id, metric_name, dimension_key, current_value, severity, status
                FROM rt_anomaly_alerts
                WHERE dimension_key = 'product_category=Women'
                  AND severity = 'CRITICAL'
                  AND status = 'OPEN'
                ORDER BY detected_at DESC
                LIMIT 1
                """
            )
            alert_row = cur.fetchone()
            assert alert_row is not None, "Expected CRITICAL Women alert in rt_anomaly_alerts"


def test_kafka_alerts_anomalies_topic_has_alert() -> None:
    bootstrap = os.getenv("KAFKA_BOOTSTRAP_SERVERS", "localhost:9092")
    consumer = Consumer(
        {
            "bootstrap.servers": bootstrap,
            "group.id": f"test-m1-5-alerts-{uuid.uuid4().hex[:8]}",
            "auto.offset.reset": "earliest",
            "enable.auto.commit": False,
        }
    )
    consumer.subscribe(["ecom.alerts.anomalies"])
    found_critical = False
    try:
        for _ in range(15):
            msg = consumer.poll(timeout=1.0)
            if msg is None:
                continue
            if msg.error():
                if msg.error().code() == KafkaError._PARTITION_EOF:
                    break
                raise RuntimeError(f"Kafka alert consumer error: {msg.error()}")
            payload = json.loads(msg.value().decode("utf-8"))
            if payload.get("severity") == "CRITICAL" and payload.get("dimension_key") == "product_category=Women":
                found_critical = True
                break
    finally:
        consumer.close()

    assert found_critical, "No CRITICAL Women alert found in Kafka topic ecom.alerts.anomalies"


def test_bigquery_raw_stream_tables_populated_via_storage_write_api() -> None:
    sink_code = (ROOT_DIR / "streaming" / "flink_jobs" / "bq_storage_sink.py").read_text(encoding="utf-8")
    assert "BigQueryWriteClient" in sink_code
    assert "AppendRowsStream" in sink_code
    assert "insertAll" not in sink_code
    assert "insert_rows" not in sink_code

    project_id = os.getenv("BQ_PROJECT_ID", "valued-visitor-372103")
    stream_dataset = os.getenv("BQ_STREAM_DATASET", "ai_analytics_raw_stream")
    location = os.getenv("BQ_LOCATION", "US")

    client = bigquery.Client(project=project_id, location=location)
    job_cfg = bigquery.QueryJobConfig(maximum_bytes_billed=MAX_BYTES_BILLED_CAP)

    for tbl in ("raw_stream_orders", "raw_stream_returns"):
        sql = f"SELECT COUNT(*) AS cnt FROM `{project_id}.{stream_dataset}.{tbl}`"
        rows = list(client.query(sql, job_config=job_cfg).result())
        assert rows[0]["cnt"] > 0, f"BigQuery table {stream_dataset}.{tbl} has 0 rows"


def test_dbt_mart_order_items_unifies_batch_and_stream_without_duplicates() -> None:
    project_id = os.getenv("BQ_PROJECT_ID", "valued-visitor-372103")
    dataset_id = os.getenv("BQ_DATASET", "ai_analytics")
    location = os.getenv("BQ_LOCATION", "US")

    client = bigquery.Client(project=project_id, location=location)
    job_cfg = bigquery.QueryJobConfig(maximum_bytes_billed=MAX_BYTES_BILLED_CAP)

    sql = f"""
    SELECT
        COUNT(*) AS total_rows,
        COUNT(DISTINCT order_item_id) AS distinct_pks,
        COUNTIF(data_source = 'batch') AS batch_rows,
        COUNTIF(data_source = 'stream') AS stream_rows
    FROM `{project_id}.{dataset_id}_marts.mart_order_items`
    """
    rows = list(client.query(sql, job_config=job_cfg).result())
    row = rows[0]
    assert row["total_rows"] == row["distinct_pks"], (
        f"Duplicate order_item_id detected: total={row['total_rows']}, distinct={row['distinct_pks']}"
    )
    assert row["batch_rows"] > 0, "mart_order_items has 0 batch rows"
    assert row["stream_rows"] > 0, "mart_order_items has 0 stream rows"
