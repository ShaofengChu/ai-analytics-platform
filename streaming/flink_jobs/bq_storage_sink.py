"""Kafka -> BigQuery Storage Write API Sink (EDD v2.1 M1.5).

Consumes `ecom.orders.events` and `ecom.returns.events` from Kafka KRaft and
streams rows into day-partitioned BigQuery tables (`raw_stream_orders` and
`raw_stream_returns`) strictly via the BigQuery Storage Write API `_default`
stream (2 TiB/month free tier) without legacy streaming inserts.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from datetime import datetime, timezone
from decimal import Decimal
from typing import Any

from confluent_kafka import Consumer, KafkaError
from dotenv import load_dotenv
from google.cloud import bigquery, bigquery_storage_v1
from google.cloud.bigquery_storage_v1 import types as bq_storage_types
from google.cloud.bigquery_storage_v1 import writer as bq_storage_writer
from google.protobuf import descriptor_pb2, descriptor_pool, message_factory

PROTO_FILE_NAME = "ai_platform_raw_stream.proto"
PROTO_PACKAGE = "ai_platform.streaming"


def _iso_to_epoch_micros(ts_str: str | None) -> int:
    if not ts_str:
        return int(time.time() * 1_000_000)
    dt = datetime.fromisoformat(ts_str.replace("Z", "+00:00"))
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return int(dt.timestamp() * 1_000_000)


def _fmt_numeric(val: Any) -> str:
    return f"{Decimal(str(val if val is not None else '0')):.2f}"


def _build_proto_classes() -> tuple[Any, Any]:
    """Build Protobuf message classes dynamically without requiring external protoc."""
    pool = descriptor_pool.Default()
    try:
        order_desc = pool.FindMessageTypeByName(f"{PROTO_PACKAGE}.RawStreamOrderRow")
        return_desc = pool.FindMessageTypeByName(f"{PROTO_PACKAGE}.RawStreamReturnRow")
        return (
            message_factory.GetMessageClass(order_desc),
            message_factory.GetMessageClass(return_desc),
        )
    except KeyError:
        pass

    file_proto = descriptor_pb2.FileDescriptorProto()
    file_proto.name = PROTO_FILE_NAME
    file_proto.package = PROTO_PACKAGE
    file_proto.syntax = "proto2"

    def add_msg(name: str, fields: list[tuple[str, int, int]]) -> None:
        msg = file_proto.message_type.add()
        msg.name = name
        for idx, (fname, ftype, _) in enumerate(fields, start=1):
            fld = msg.field.add()
            fld.name = fname
            fld.number = idx
            fld.label = descriptor_pb2.FieldDescriptorProto.LABEL_OPTIONAL
            fld.type = ftype

    t_str = descriptor_pb2.FieldDescriptorProto.TYPE_STRING
    t_i64 = descriptor_pb2.FieldDescriptorProto.TYPE_INT64

    add_msg(
        "RawStreamOrderRow",
        [
            ("event_id", t_str, 1),
            ("event_time", t_i64, 2),
            ("order_item_id", t_i64, 3),
            ("order_id", t_i64, 4),
            ("user_id", t_i64, 5),
            ("product_id", t_i64, 6),
            ("inventory_item_id", t_i64, 7),
            ("order_status", t_str, 8),
            ("sale_price", t_str, 9),
            ("product_category", t_str, 10),
            ("sku_id", t_str, 11),
            ("distribution_center", t_str, 12),
            ("ingested_at", t_i64, 13),
        ],
    )
    add_msg(
        "RawStreamReturnRow",
        [
            ("event_id", t_str, 1),
            ("event_time", t_i64, 2),
            ("order_item_id", t_i64, 3),
            ("order_id", t_i64, 4),
            ("user_id", t_i64, 5),
            ("product_id", t_i64, 6),
            ("product_category", t_str, 7),
            ("sku_id", t_str, 8),
            ("distribution_center", t_str, 9),
            ("return_reason", t_str, 10),
            ("refund_amount_usd", t_str, 11),
            ("ingested_at", t_i64, 12),
        ],
    )

    pool.AddSerializedFile(file_proto.SerializeToString())
    order_desc = pool.FindMessageTypeByName(f"{PROTO_PACKAGE}.RawStreamOrderRow")
    return_desc = pool.FindMessageTypeByName(f"{PROTO_PACKAGE}.RawStreamReturnRow")
    return (
        message_factory.GetMessageClass(order_desc),
        message_factory.GetMessageClass(return_desc),
    )


def ensure_bigquery_stream_tables(project_id: str, dataset_id: str, location: str = "US") -> None:
    """Create raw stream dataset and day-partitioned BigQuery tables if missing."""
    client = bigquery.Client(project=project_id, location=location)
    dataset_ref = bigquery.Dataset(f"{project_id}.{dataset_id}")
    dataset_ref.location = location
    client.create_dataset(dataset_ref, exists_ok=True)

    orders_schema = [
        bigquery.SchemaField("event_id", "STRING", mode="REQUIRED"),
        bigquery.SchemaField("event_time", "TIMESTAMP", mode="REQUIRED"),
        bigquery.SchemaField("order_item_id", "INT64", mode="REQUIRED"),
        bigquery.SchemaField("order_id", "INT64", mode="REQUIRED"),
        bigquery.SchemaField("user_id", "INT64", mode="REQUIRED"),
        bigquery.SchemaField("product_id", "INT64", mode="REQUIRED"),
        bigquery.SchemaField("inventory_item_id", "INT64", mode="NULLABLE"),
        bigquery.SchemaField("order_status", "STRING", mode="REQUIRED"),
        bigquery.SchemaField("sale_price", "NUMERIC", mode="REQUIRED"),
        bigquery.SchemaField("product_category", "STRING", mode="REQUIRED"),
        bigquery.SchemaField("sku_id", "STRING", mode="NULLABLE"),
        bigquery.SchemaField("distribution_center", "STRING", mode="NULLABLE"),
        bigquery.SchemaField("ingested_at", "TIMESTAMP", mode="REQUIRED"),
    ]
    orders_table = bigquery.Table(f"{project_id}.{dataset_id}.raw_stream_orders", schema=orders_schema)
    orders_table.time_partitioning = bigquery.TimePartitioning(
        type_=bigquery.TimePartitioningType.DAY,
        field="event_time",
    )
    orders_table.clustering_fields = ["product_category", "order_status"]
    client.create_table(orders_table, exists_ok=True)

    returns_schema = [
        bigquery.SchemaField("event_id", "STRING", mode="REQUIRED"),
        bigquery.SchemaField("event_time", "TIMESTAMP", mode="REQUIRED"),
        bigquery.SchemaField("order_item_id", "INT64", mode="REQUIRED"),
        bigquery.SchemaField("order_id", "INT64", mode="NULLABLE"),
        bigquery.SchemaField("user_id", "INT64", mode="NULLABLE"),
        bigquery.SchemaField("product_id", "INT64", mode="NULLABLE"),
        bigquery.SchemaField("product_category", "STRING", mode="REQUIRED"),
        bigquery.SchemaField("sku_id", "STRING", mode="NULLABLE"),
        bigquery.SchemaField("distribution_center", "STRING", mode="NULLABLE"),
        bigquery.SchemaField("return_reason", "STRING", mode="NULLABLE"),
        bigquery.SchemaField("refund_amount_usd", "NUMERIC", mode="REQUIRED"),
        bigquery.SchemaField("ingested_at", "TIMESTAMP", mode="REQUIRED"),
    ]
    returns_table = bigquery.Table(f"{project_id}.{dataset_id}.raw_stream_returns", schema=returns_schema)
    returns_table.time_partitioning = bigquery.TimePartitioning(
        type_=bigquery.TimePartitioningType.DAY,
        field="event_time",
    )
    returns_table.clustering_fields = ["product_category"]
    client.create_table(returns_table, exists_ok=True)


class StorageWriteTableAppender:
    """Appends Protobuf-serialized rows to a BigQuery table's `_default` stream."""

    def __init__(
        self,
        write_client: bigquery_storage_v1.BigQueryWriteClient,
        project_id: str,
        dataset_id: str,
        table_id: str,
        msg_cls: Any,
    ) -> None:
        self._msg_cls = msg_cls
        parent = write_client.table_path(project_id, dataset_id, table_id)
        default_stream = f"{parent}/streams/_default"

        proto_descriptor = descriptor_pb2.DescriptorProto()
        msg_cls.DESCRIPTOR.CopyToProto(proto_descriptor)

        proto_schema = bq_storage_types.ProtoSchema(proto_descriptor=proto_descriptor)
        request_template = bq_storage_types.AppendRowsRequest(
            write_stream=default_stream,
            proto_rows=bq_storage_types.AppendRowsRequest.ProtoData(writer_schema=proto_schema),
        )
        self._stream = bq_storage_writer.AppendRowsStream(write_client, request_template)

    def append_batch(self, serialized_rows: list[bytes]) -> int:
        if not serialized_rows:
            return 0
        proto_rows = bq_storage_types.ProtoRows(serialized_rows=serialized_rows)
        req = bq_storage_types.AppendRowsRequest(
            proto_rows=bq_storage_types.AppendRowsRequest.ProtoData(rows=proto_rows)
        )
        future = self._stream.send(req)
        resp = future.result(timeout=30)
        if getattr(resp, "error", None) and getattr(resp.error, "code", 0) != 0:
            raise RuntimeError(f"BigQuery Storage Write API error: {resp.error.message}")
        return sum(len(r) for r in serialized_rows)

    def close(self) -> None:
        try:
            self._stream.close()
        except Exception:
            pass


def run_sink(
    project_id: str,
    dataset_id: str,
    location: str,
    bootstrap_servers: str,
    group_id: str,
    batch_size: int,
    flush_interval_sec: float,
    idle_timeout_sec: float,
    max_messages: int,
    once: bool,
) -> dict:
    ensure_bigquery_stream_tables(project_id, dataset_id, location=location)
    order_cls, return_cls = _build_proto_classes()

    write_client = bigquery_storage_v1.BigQueryWriteClient()
    orders_appender = StorageWriteTableAppender(write_client, project_id, dataset_id, "raw_stream_orders", order_cls)
    returns_appender = StorageWriteTableAppender(write_client, project_id, dataset_id, "raw_stream_returns", return_cls)

    consumer = Consumer(
        {
            "bootstrap.servers": bootstrap_servers,
            "group.id": group_id,
            "auto.offset.reset": "earliest",
            "enable.auto.commit": False,
        }
    )
    consumer.subscribe(["ecom.orders.events", "ecom.returns.events"])

    order_buf: list[bytes] = []
    return_buf: list[bytes] = []
    orders_written = 0
    returns_written = 0
    bytes_sent = 0
    total_consumed = 0
    last_flush = time.monotonic()
    last_msg_ts = time.monotonic()

    def flush_buffers() -> None:
        nonlocal orders_written, returns_written, bytes_sent, last_flush
        if order_buf:
            bytes_sent += orders_appender.append_batch(order_buf)
            orders_written += len(order_buf)
            order_buf.clear()
        if return_buf:
            bytes_sent += returns_appender.append_batch(return_buf)
            returns_written += len(return_buf)
            return_buf.clear()
        consumer.commit(asynchronous=False)
        last_flush = time.monotonic()

    try:
        while True:
            msg = consumer.poll(timeout=1.0)
            now_mono = time.monotonic()

            if msg is None:
                if (order_buf or return_buf) and (now_mono - last_flush >= flush_interval_sec):
                    flush_buffers()
                if once and (now_mono - last_msg_ts >= idle_timeout_sec):
                    break
                continue

            if msg.error():
                if msg.error().code() == KafkaError._PARTITION_EOF:
                    if once and (now_mono - last_msg_ts >= idle_timeout_sec):
                        break
                    continue
                raise RuntimeError(f"Kafka consumer error: {msg.error()}")

            last_msg_ts = now_mono
            payload = json.loads(msg.value().decode("utf-8"))
            ingested_us = int(time.time() * 1_000_000)
            topic = msg.topic()

            if topic == "ecom.orders.events":
                row = order_cls(
                    event_id=str(payload["event_id"]),
                    event_time=_iso_to_epoch_micros(payload.get("event_time")),
                    order_item_id=int(payload["order_item_id"]),
                    order_id=int(payload["order_id"]),
                    user_id=int(payload["user_id"]),
                    product_id=int(payload["product_id"]),
                    inventory_item_id=int(payload.get("inventory_item_id", payload["order_item_id"])),
                    order_status=str(payload.get("order_status", "Processing")),
                    sale_price=_fmt_numeric(payload.get("sale_price", "0.00")),
                    product_category=str(payload.get("product_category", "Unknown")),
                    sku_id=str(payload.get("sku_id", "")),
                    distribution_center=str(payload.get("distribution_center", "")),
                    ingested_at=ingested_us,
                )
                order_buf.append(row.SerializeToString())
            elif topic == "ecom.returns.events":
                row = return_cls(
                    event_id=str(payload["event_id"]),
                    event_time=_iso_to_epoch_micros(payload.get("event_time")),
                    order_item_id=int(payload["order_item_id"]),
                    order_id=int(payload.get("order_id", 0)),
                    user_id=int(payload.get("user_id", 0)),
                    product_id=int(payload.get("product_id", 0)),
                    product_category=str(payload.get("product_category", "Unknown")),
                    sku_id=str(payload.get("sku_id", "")),
                    distribution_center=str(payload.get("distribution_center", "")),
                    return_reason=str(payload.get("return_reason", "")),
                    refund_amount_usd=_fmt_numeric(payload.get("refund_amount_usd", "0.00")),
                    ingested_at=ingested_us,
                )
                return_buf.append(row.SerializeToString())

            total_consumed += 1
            if (len(order_buf) + len(return_buf)) >= batch_size or (now_mono - last_flush >= flush_interval_sec):
                flush_buffers()

            if max_messages > 0 and total_consumed >= max_messages:
                break

        if order_buf or return_buf:
            flush_buffers()
    finally:
        consumer.close()
        orders_appender.close()
        returns_appender.close()

    return {
        "project_id": project_id,
        "dataset_id": dataset_id,
        "orders_written": orders_written,
        "returns_written": returns_written,
        "bytes_sent": bytes_sent,
        "api_method": "bigquery_storage_write_api_default_stream",
    }


def main() -> None:
    load_dotenv()
    parser = argparse.ArgumentParser(description="Kafka -> BigQuery Storage Write API Sink")
    parser.add_argument("--project-id", default=os.getenv("BQ_PROJECT_ID", "valued-visitor-372103"))
    parser.add_argument("--dataset-id", default=os.getenv("BQ_STREAM_DATASET", "ai_analytics_raw_stream"))
    parser.add_argument("--location", default=os.getenv("BQ_LOCATION", "US"))
    parser.add_argument("--bootstrap-servers", default=os.getenv("KAFKA_BOOTSTRAP_SERVERS", "localhost:9092"))
    parser.add_argument("--group-id", default="bq-storage-write-sink")
    parser.add_argument("--batch-size", type=int, default=50)
    parser.add_argument("--flush-interval-sec", type=float, default=2.0)
    parser.add_argument("--idle-timeout-sec", type=float, default=6.0)
    parser.add_argument("--max-messages", type=int, default=0)
    parser.add_argument("--once", action="store_true", help="Drain available messages and exit cleanly")
    parser.add_argument("--ensure-tables-only", action="store_true", help="Create BigQuery raw stream tables and exit")
    args = parser.parse_args()

    if args.ensure_tables_only:
        ensure_bigquery_stream_tables(args.project_id, args.dataset_id, location=args.location)
        print(json.dumps({"status": "tables_ensured", "project_id": args.project_id, "dataset_id": args.dataset_id}))
        return

    summary = run_sink(
        project_id=args.project_id,
        dataset_id=args.dataset_id,
        location=args.location,
        bootstrap_servers=args.bootstrap_servers,
        group_id=args.group_id,
        batch_size=args.batch_size,
        flush_interval_sec=args.flush_interval_sec,
        idle_timeout_sec=args.idle_timeout_sec,
        max_messages=args.max_messages,
        once=args.once,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
