#!/usr/bin/env bash
set -euo pipefail

BOOTSTRAP="${BOOTSTRAP_SERVER:-kafka:29092}"

for topic in ecom.orders.events ecom.returns.events ecom.clickstream.events ecom.alerts.anomalies; do
  /opt/kafka/bin/kafka-topics.sh \
    --bootstrap-server "$BOOTSTRAP" \
    --create \
    --if-not-exists \
    --partitions 1 \
    --replication-factor 1 \
    --topic "$topic"
done

echo "Current Kafka topics:"
/opt/kafka/bin/kafka-topics.sh --bootstrap-server "$BOOTSTRAP" --list
