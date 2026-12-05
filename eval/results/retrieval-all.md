<!-- generated 2026-10-27 23:50 -->

# Retrieval evaluation (all)

103 answerable questions (all split); 20 unanswerable ones are excluded from these scores.

## Variants

| Variant | Hit@1 | Hit@3 | Hit@5 | Hit@10 | Recall@5 | MRR | nDCG@10 | p50 ms | p95 ms |
|---|---|---|---|---|---|---|---|---|---|
| bm25 | 77.7% | 90.3% | 97.1% | 100.0% | 94.2% | 0.855 | 0.862 | 0 | 1 |
| dense | 70.9% | 86.4% | 93.2% | 99.0% | 92.2% | 0.803 | 0.834 | 15 | 17 |
| hybrid (RRF) | 81.6% | 94.2% | 98.1% | 99.0% | 96.6% | 0.879 | 0.888 | 1 | 1 |
| hybrid + rerank | 87.4% | 96.1% | 96.1% | 98.1% | 94.7% | 0.917 | 0.908 | 9308 | 16621 |

## By question type (hybrid + rerank)

| Question type | n | Hit@5 | MRR |
|---|---|---|---|
| acronym | 2 | 100.0% | 0.750 |
| definition | 8 | 100.0% | 0.917 |
| factual | 37 | 97.3% | 0.946 |
| multi_hop | 12 | 83.3% | 0.774 |
| numeric | 34 | 100.0% | 0.985 |
| procedure | 5 | 100.0% | 0.867 |
| table_lookup | 5 | 80.0% | 0.700 |

## Latency by stage (hybrid + rerank)

| Stage | p50 ms | p95 ms |
|---|---|---|
| bm25 | 2 | 4 |
| dense | 0 | 1 |
| embed_query | 0 | 0 |
| fusion | 0 | 0 |
| rerank | 9306 | 16617 |
| total | 9308 | 16621 |
