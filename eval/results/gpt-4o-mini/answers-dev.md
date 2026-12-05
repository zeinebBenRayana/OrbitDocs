<!-- generated 2026-10-28 09:24 -->

# Answer evaluation (dev, 63 questions)

Answer model: gpt-4o-mini. Retrieval: bm25+dense+rerank25. Embeddings: BAAI/bge-small-en-v1.5. Abstention threshold: None.

## Results

| Metric | Value |
|---|---|
| Questions | 63 |
| Answer correctness (all key facts present) | 92.5% |
| Mean key-fact recall | 94.3% |
| False abstention rate (answerable but refused) | 0.0% |
| Abstention precision / recall / F1 | 100.0% / 100.0% / 100.0% |
| Citation precision (cited pages are gold pages) | 91.5% |
| Citation recall (gold pages are cited) | 89.6% |
| Answers with a clean citation check | 92.5% |
| Questions stopped by the evidence gate (no LLM call) | 0 |
| Latency p50 / p95 (ms) | 15056 / 20006 |
| Mean tokens per question (prompt / completion) | 1944 / 34 |
| Total LLM cost of this run | $0.0197 |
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
| c101-13 | procedure | missing key facts (0.0% recalled) | How is a Day In The Life test started? | A Day In The Life (DITL) test must be run with the final flight software, and the test procedure must be approved by the mission integrator… |
| le-03 | procedure | missing key facts (0.0% recalled) | What does the CSLI lessons-learned list advise for the communications design of a CubeSat? | 1. CubeSats with propulsion should include GPS as well as the ability to share predicted ephemeris data with the 18 SPCs and all other sate… |
| x-09 | multi_hop | missing key facts (50.0% recalled) | Does the CubeSat Design Specification allow a CubeSat to carry propulsion, and what does … | The CubeSat Design Specification does not contain information regarding propulsion systems. LSP-REQ-317.01 states that CubeSats shall not c… |
| x-11 | multi_hop | missing key facts (50.0% recalled) | Which launch-service requirements document does the Mission Success Handbook name for LSP… | The Mission Success Handbook names LSP-REQ-317.01 as the launch-service requirements document for LSP-hosted CubeSats [C2]. The passages do… |
