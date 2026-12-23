# M7 Neo4j CE Multi-Hop Lineage & Ontology Benchmark Report (EDD v2.1)

- **Graph Size**: `249` nodes, `407` edges (`column_lineage=125`, `streaming=12`, `ontology=58`)

| Config | Tool+Fact Pass Rate | Answer Pass Rate | Avg Answer Fact Hit | Avg Tool Recall | Avg Latency (ms) | Total Tokens | Cache Hit % |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `M6 (no graph)` | 0.00% | 30.00% | 43.33% | 0.00% | 11676.6 | 78,253 | 0.0% |
| **`M7 (Neo4j CE)`** ★ | **100.00%** | **100.00%** | **97.50%** | **100.00%** | 67.8 | 58,759 | 100.0% |

## Deltas (M7 vs M6)
- **Pass Rate Gain**: `+100.00%`
- **Answer Pass Rate Gain**: `+70.00%`
- **Answer Fact Hit Gain**: `+54.17%`
