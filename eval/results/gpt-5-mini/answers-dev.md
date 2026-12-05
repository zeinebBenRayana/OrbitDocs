<!-- generated 2026-10-28 09:08 -->

# Answer evaluation (dev, 63 questions)

Answer model: gpt-5-mini. Retrieval: bm25+dense+rerank25. Embeddings: BAAI/bge-small-en-v1.5. Abstention threshold: None.

## Results

| Metric | Value |
|---|---|
| Questions | 63 |
| Answer correctness (all key facts present) | 92.5% |
| Mean key-fact recall | 94.3% |
| False abstention rate (answerable but refused) | 0.0% |
| Abstention precision / recall / F1 | 100.0% / 100.0% / 100.0% |
| Citation precision (cited pages are gold pages) | 88.8% |
| Citation recall (gold pages are cited) | 93.4% |
| Answers with a clean citation check | 98.1% |
| Questions stopped by the evidence gate (no LLM call) | 0 |
| Latency p50 / p95 (ms) | 10057 / 15520 |
| Mean tokens per question (prompt / completion) | 1943 / 40 |
| Total LLM cost of this run | n/a (no price configured) |
| Judge correctness / faithfulness (sampled) | n/a / n/a |

| Question type | n | Result |
|---|---|---|
| acronym | 1 | correct 100.0%, key-fact recall 100.0% |
| definition | 2 | correct 100.0%, key-fact recall 100.0% |
| factual | 17 | correct 100.0%, key-fact recall 100.0% |
| multi_hop | 6 | correct 66.7%, key-fact recall 83.3% |
| numeric | 20 | correct 100.0%, key-fact recall 100.0% |
| procedure | 3 | correct 33.3%, key-fact recall 33.3% |
| table_lookup | 4 | correct 100.0%, key-fact recall 100.0% |
| unanswerable | 10 | abstained 100.0% |

## Failures

| Id | Type | What went wrong | Question | System answer |
|---|---|---|---|---|
| c101-13 | procedure | missing key facts (0.0% recalled) | How is a Day In The Life test started? | The DITL test must be run with the final flight software [C3]. |
| le-03 | procedure | missing key facts (0.0% recalled) | What does the CSLI lessons-learned list advise for the communications design of a CubeSat? | The CSLI lessons-learned advise to purchase multiple copies of the flight radio system, test the fundamentals of the radio system, and have… |
| x-09 | multi_hop | missing key facts (50.0% recalled) | Does the CubeSat Design Specification allow a CubeSat to carry propulsion, and what does … | The document states "CubeSats shall not contain propulsion systems." [C1]. |
| x-11 | multi_hop | missing key facts (50.0% recalled) | Which launch-service requirements document does the Mission Success Handbook name for LSP… | The Mission Success Handbook names LSP-REQ-317.01 as a launch-service requirements document for LSP-hosted CubeSats [C2][C4]. The passages … |
