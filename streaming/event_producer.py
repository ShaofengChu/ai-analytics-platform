"""Kafka KRaft Event Producer for AI-Ready Data Platform (EDD v2.1 M1.5).

Simulates real-time e-commerce orders, returns, and clickstream events
aligned with bigquery-public-data.thelook_ecommerce dimensions, including
a controllable return-surge anomaly mode (default: Women category).
"""

from __future__ import annotations

import argparse
import json
import os
import random
import time
import uuid
from datetime import datetime, timedelta, timezone

from confluent_kafka import Producer
from dotenv import load_dotenv

CATEGORIES = ["Women", "Accessories", "Jeans", "Outerwear & Coats", "Tops & Tees", "Swim"]
SKUS_BY_CAT = {
    "Women": ["WM-JP-2048", "WM-JP-2051", "WM-US-1102"],
    "Accessories": ["AC-JP-3011", "AC-US-3099"],
    "Jeans": ["JN-JP-4012", "JN-US-4055"],
    "Outerwear & Coats": ["OC-JP-5010", "OC-US-5020"],
    "Tops & Tees": ["TT-JP-6015", "TT-US-6088"],
    "Swim": ["SW-JP-7001", "SW-US-7022"],
}
DISTRIBUTION_CENTERS = ["Tokyo-East", "Memphis TN", "Los Angeles CA", "Chicago IL"]
RETURN_REASONS_ANOMALY = ["size_too_small", "fit_issue_after_sizing_change"]
RETURN_REASONS_NORMAL = ["changed_mind", "damaged_in_transit", "wrong_item"]


def _fmt_iso_utc(dt: datetime) -> str:
    return dt.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.") + f"{dt.microsecond // 1000:03d}Z"


def _delivery_cb(err, _msg) -> None:
    if err is not None:
        raise RuntimeError(f"Kafka delivery failed: {err}")


def produce_events(
    bootstrap_servers: str,
    mode: str,
    rate: float,
    duration: float,
    anomaly_category: str,
    watermark_flush: bool,
    realtime: bool,
) -> dict:
    producer = Producer({"bootstrap.servers": bootstrap_servers, "linger.ms": 20})

    now_utc = datetime.now(timezone.utc).replace(microsecond=0)
    # In finite anomaly burst mode, spread events across a 50-second window ending now_utc
    # so 15m HOP & 5m TUMBLE windows receive >=30 anomaly orders and >=15 returns cleanly.
    window_start_ts = now_utc - timedelta(seconds=50) if (not realtime and duration > 0) else now_utc

    base_id = int(time.time() * 1000) % 100_000_000 + 900_000_000
    seq = 0

    orders_sent = 0
    returns_sent = 0
    clicks_sent = 0
    max_event_time = now_utc

    interval = 1.0 / max(rate, 1.0)
    start_wall = time.monotonic()
    total_target = int(rate * duration) if duration > 0 else 0

    try:
        while True:
            if duration > 0 and (time.monotonic() - start_wall >= duration and seq >= total_target):
                break

            seq += 1
            if realtime or duration <= 0:
                event_dt = datetime.now(timezone.utc)
            else:
                progress = min(seq / max(total_target, 1), 1.0)
                event_dt = window_start_ts + timedelta(seconds=progress * 50.0)

            if event_dt > max_event_time:
                max_event_time = event_dt

            if mode == "anomaly":
                category = anomaly_category if (seq % 3 != 0) else random.choice(CATEGORIES)
            else:
                category = random.choice(CATEGORIES)

            order_item_id = base_id + seq
            order_id = 500_000_000 + (seq // 2) + (base_id % 100_000)
            user_id = random.randint(1, 50000)
            product_id = random.randint(1, 20000)
            inventory_item_id = order_item_id + 1_000_000
            sale_price = round(random.uniform(28.0, 145.0), 2)
            sku_id = random.choice(SKUS_BY_CAT[category])
            dist_center = "Tokyo-East" if (mode == "anomaly" and category == anomaly_category) else random.choice(DISTRIBUTION_CENTERS)

            order_evt = {
                "event_id": f"evt_ord_{uuid.uuid4().hex[:10]}",
                "event_time": _fmt_iso_utc(event_dt),
                "order_item_id": order_item_id,
                "order_id": order_id,
                "user_id": user_id,
                "product_id": product_id,
                "inventory_item_id": inventory_item_id,
                "order_status": "Processing",
                "sale_price": sale_price,
                "product_category": category,
                "sku_id": sku_id,
                "distribution_center": dist_center,
            }
            producer.produce(
                "ecom.orders.events",
                key=str(order_item_id).encode("utf-8"),
                value=json.dumps(order_evt).encode("utf-8"),
                callback=_delivery_cb,
            )
            orders_sent += 1

            # Decide whether to emit a corresponding return event
            emit_return = False
            if mode == "anomaly" and category == anomaly_category:
                emit_return = (seq % 2 == 0)  # ~50% return rate -> triggers CRITICAL (>= 0.35)
            else:
                emit_return = (seq % 10 == 0)  # ~10% baseline return rate

            if emit_return:
                return_dt = event_dt + timedelta(seconds=2)
                if return_dt > max_event_time:
                    max_event_time = return_dt
                return_evt = {
                    "event_id": f"evt_ret_{uuid.uuid4().hex[:10]}",
                    "event_time": _fmt_iso_utc(return_dt),
                    "order_item_id": order_item_id,
                    "order_id": order_id,
                    "user_id": user_id,
                    "product_id": product_id,
                    "product_category": category,
                    "sku_id": sku_id,
                    "distribution_center": dist_center,
                    "return_reason": (
                        random.choice(RETURN_REASONS_ANOMALY)
                        if (mode == "anomaly" and category == anomaly_category)
                        else random.choice(RETURN_REASONS_NORMAL)
                    ),
                    "refund_amount_usd": sale_price,
                }
                producer.produce(
                    "ecom.returns.events",
                    key=str(order_item_id).encode("utf-8"),
                    value=json.dumps(return_evt).encode("utf-8"),
                    callback=_delivery_cb,
                )
                returns_sent += 1

            click_evt = {
                "event_id": f"evt_clk_{uuid.uuid4().hex[:10]}",
                "event_time": _fmt_iso_utc(event_dt),
                "user_id": user_id,
                "product_id": product_id,
                "product_category": category,
                "event_type": "checkout_failed" if (mode == "anomaly" and seq % 7 == 0) else random.choice(["view", "add_to_cart"]),
                "session_id": f"sess_{user_id}_{seq % 5}",
            }
            producer.produce(
                "ecom.clickstream.events",
                key=str(user_id).encode("utf-8"),
                value=json.dumps(click_evt).encode("utf-8"),
                callback=_delivery_cb,
            )
            clicks_sent += 1

            producer.poll(0)
            time.sleep(interval)

        if watermark_flush and duration > 0:
            # Advance Flink event-time watermark past the 30s out-of-orderness bound
            # so completed 1m HOP / 5m TUMBLE windows emit immediately.
            flush_dt = max_event_time + timedelta(seconds=65)
            flush_item_id = base_id + seq + 1
            flush_order_id = 500_000_000 + seq + 1
            flush_order = {
                "event_id": f"evt_ord_{uuid.uuid4().hex[:10]}",
                "event_time": _fmt_iso_utc(flush_dt),
                "order_item_id": flush_item_id,
                "order_id": flush_order_id,
                "user_id": 1001,
                "product_id": 1001,
                "inventory_item_id": flush_item_id + 1_000_000,
                "order_status": "Complete",
                "sale_price": 45.00,
                "product_category": "Accessories",
                "sku_id": "AC-JP-3011",
                "distribution_center": "Memphis TN",
            }
            flush_return = {
                "event_id": f"evt_ret_{uuid.uuid4().hex[:10]}",
                "event_time": _fmt_iso_utc(flush_dt),
                "order_item_id": flush_item_id,
                "order_id": flush_order_id,
                "user_id": 1001,
                "product_id": 1001,
                "product_category": "Accessories",
                "sku_id": "AC-JP-3011",
                "distribution_center": "Memphis TN",
                "return_reason": "changed_mind",
                "refund_amount_usd": 45.00,
            }
            producer.produce("ecom.orders.events", key=str(flush_item_id).encode("utf-8"), value=json.dumps(flush_order).encode("utf-8"))
            producer.produce("ecom.returns.events", key=str(flush_item_id).encode("utf-8"), value=json.dumps(flush_return).encode("utf-8"))
            orders_sent += 1
            returns_sent += 1
    finally:
        producer.flush(timeout=15)

    return {
        "mode": mode,
        "anomaly_category": anomaly_category,
        "orders_sent": orders_sent,
        "returns_sent": returns_sent,
        "clicks_sent": clicks_sent,
        "max_event_time": _fmt_iso_utc(max_event_time),
    }


def main() -> None:
    load_dotenv()
    parser = argparse.ArgumentParser(description="Kafka KRaft E-commerce Event Producer")
    parser.add_argument(
        "--bootstrap-servers",
        default=os.getenv("KAFKA_BOOTSTRAP_SERVERS", "localhost:9092"),
    )
    parser.add_argument("--mode", choices=["normal", "anomaly"], default="normal")
    parser.add_argument("--rate", type=float, default=10.0)
    parser.add_argument("--duration", type=float, default=15.0)
    parser.add_argument("--anomaly-category", default="Women")
    parser.add_argument("--watermark-flush", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--realtime", action="store_true", help="Emit events with live wall-clock timestamps")
    args = parser.parse_args()

    summary = produce_events(
        bootstrap_servers=args.bootstrap_servers,
        mode=args.mode,
        rate=args.rate,
        duration=args.duration,
        anomaly_category=args.anomaly_category,
        watermark_flush=args.watermark_flush,
        realtime=args.realtime,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
