# KPI Governance & Metric Revision History (EN)

## Revision Log
| Effective Date | Metric | Change Summary | Impact |
| :--- | :--- | :--- | :--- |
| 2024-07-01 | `return_rate` | Standardized denominator to `non_cancelled_item_count` (excluding cancelled items). | Comparable across all marts and Power BI. |
| 2025-01-01 | `mart_order_items` | Unified historical batch data with real-time Kafka/Flink streaming events (`data_source`). | Freshness improved from T+1 to near real-time. |
| 2025-09-01 | `average_order_value` | Promoted to core certified ratio metric (`gmv / order_count`). | Single source of truth in MetricFlow. |

## Governance Policy
All production dashboards and AI Analytics Agents must consume certified dbt marts or MetricFlow definitions only.
