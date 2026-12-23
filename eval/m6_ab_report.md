# M6 3-Way Knowledge Organization A/B Experiment Report (EDD v2.1)

- **Winning Default Strategy**: `tree_index`
- **Evaluated Question Count**: `60` (JA/EN full golden set)
- **Scoring Formula**: `0.45 × pass_rate + 0.25 × (combined_doc_recall_27 × acl_block_rate) + 0.15 × latency_eff + 0.15 × token_eff` (ACL leak = disqualified)

## 4-Dimensional Comparison (60 Questions, Apples-to-Apples Warm Cache)

| Strategy | Pass Rate | JA / EN | M3 Recall@5 | Doc Recall (27) | ACL Block | Avg / p95 Latency (ms) | Total Tokens | Retrieval Tokens | Composite Score | Cache Hit % |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`tree_index`** ★ | 100.00% | 100.0% / 100.0% | 100.00% | 100.00% | 100% | 133.8 / 504 | 232,955 | 89,515 | 0.9846 | 100.0% |
| `hybrid` | 100.00% | 100.0% / 100.0% | 100.00% | 100.00% | 100% | 189.2 / 242 | 221,279 | 78,033 | 0.9505 | 100.0% |
| `llm_wiki` | 100.00% | 100.0% / 100.0% | 100.00% | 100.00% | 100% | 126.7 / 209 | 409,978 | 103,633 | 0.9310 | 100.0% |

## Cross-Milestone Progression (`eval_runs`)

| Milestone | Eval Rows | Avg Pass Rate | Avg Latency (ms) | Avg Tokens |
| :--- | ---: | ---: | ---: | ---: |
| `M2` | 346 | 100.00% | 1595.9 | 1574.8 |
| `M3` | 135 | 100.00% | 1566.6 | 1287.2 |
| `M4` | 255 | 96.47% | 4308.6 | 5784.1 |
| `M5` | 120 | 98.33% | 2383.2 | 5114.2 |
| `M6` | 540 | 99.81% | 1089.0 | 4798.8 |
