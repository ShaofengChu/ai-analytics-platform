# M8 Multi-Agent Isolation, Verifier & Dual Dashboards Report (EDD v2.1)

## 1. M8 Golden Set (10 JA/EN Questions)
- **Run 2 Pass Rate**: `100.00%` (JA `100.0%` / EN `100.0%`)
- **Cache Hit %**: `96.1%` | **Gemini Calls**: `0` | **BigQuery Calls**: `0`
- **Avg Latency**: `412.8 ms` | **Total Tokens**: `95,179`

## 2. 10-Turn Continuous Bilingual Token Stability
- **Max Window Tokens**: `3,757 / 32,768`
- **Avg Tokens (Turns 1–5 vs 6–10)**: `2,778.2` → `3,324.8`
- **Final Compaction Count**: `7`
- **Stability Passed**: `True`

## 3. One-Click Real-Time Alert Attribution
- **Alert**: `product_category=Women` (`ba681ac5-4006-e74d-0336-6f43e3fbe70b`)
- **Sub-Agents**: `['realtime_subgraph', 'sql_subgraph', 'doc_subgraph']`
- **Verifier**: `HIGH` (passed=`True`)
- **Passed**: `True`

## 4. Power BI Parquet Export
- **Eval Rows Exported**: `1556`
- **Milestones Covered**: `['M2', 'M3', 'M4', 'M5', 'M6', 'M7', 'M8']`
- **BQ Free-Tier Usage**: `0.067711%` of 1 TiB/month
