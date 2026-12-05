# OrbitDocs: design and decisions

This document explains what the system is, why it is built this way, how it is evaluated, and
what is still unproven. For setup and commands see the [README](../README.md).

## 1. What problem this solves

CubeSat engineers need exact answers ("what is the maximum mass of a 3U?", "how long must
deployables wait?") from long, dense NASA documents. A plain chat model gets some of these
wrong with confidence, and a PDF search box finds words but not answers. The brief for this
project (CS496, "The Librarian") asks for a system that:

1. retrieves with **hybrid** keyword + vector search and **reranking**,
2. answers **only from evidence**, with **document and page citations**,
3. **abstains** when the evidence is not there, and
4. is **measured**: retrieval quality, answer correctness, citation accuracy, latency, plus an
   optimisation step.

Every design choice below is judged against those four requirements and against the stated
constraint of spending as little OpenAI money as possible.

## 2. The corpus

| Document | Role | Passages | Notes |
|---|---|---|---|
| **CubeSat Design Specification Rev 14.1** (CDS) | The rules: exact numbers, "shall" clauses, tables | 32 | Short (34 pages), clause-numbered; the source of most precise numeric questions |
| **NASA CubeSat 101** | The process: how a mission goes from proposal to launch | 165 | Narrative, chaptered, with sidebars and checklists |
| **State-of-the-Art Small Spacecraft Technology (May 2026)** | The technology survey: subsystems, vendors, tables | 797 | Large (458 pages, about 74 % of all passages); heavy on tables |
| **LSP-REQ-317.01 Rev B** | NASA Launch Services Program requirements for CubeSats and dispensers | 18 | Numbered "shall" clauses plus environment test tables; an older revision (2014) than the CDS |
| **CSLI Proposer's Guide (Aug 2023)** | How to write a proposal; what reviewers penalise | 17 | Short narrative with bulleted advice; no heading font, so headings are found by typeface |
| **CubeSat Information and Lessons Learned (Aug 2023)** | Advice from past teams | 9 | Almost only bullet lists, no headings |
| **GSFC-HDBK-8007 Mission Success Handbook** | How much testing and assurance a CubeSat mission needs | 37 | Guidance prose, two matrix tables, a worked example and an environmental-test appendix |
| **JSpOC Recommendations for Optimal CubeSat Operations (2015)** | What the tracking centre needs from operators | 6 | Four pages of nested bullets |

Eight documents, 1,081 passages. The mix is deliberate. Clauses, narrative, survey tables,
bullet lists and matrix tables stress the parser and the retriever in different ways, and
questions that need two documents (the CDS requirement plus the CubeSat 101 test that verifies
it) exercise real multi-document retrieval.

The documents **overlap, and sometimes disagree**. LSP-REQ-317.01 Rev B allows CubeSats up to
6U and forbids propulsion; the CDS (Rev 14.1, later) covers 1U to 12U and allows propulsion
built to AFSPCMAN 91-710. Both say three independent RF inhibits. Six cross-document questions
test exactly this, and the answer prompt (rule 6) tells the model to report both views and cite
each rather than pick one silently. The system does not rank documents by date;
the reader decides which revision governs their launch.

Adding documents is configuration, not code: a table in `config/corpus.toml`. More documents
increase the chance of near-duplicate passages, so each addition needs new golden questions and
a re-run of the evaluation (see "Adding documents" in the README). Further NASA candidates, not yet
included: the CSLI Frequently Asked Questions, the ISS-specific dispenser interface documents
(Nanoracks IDD/ICD, mentioned in the lessons learned), and the NASA Systems Engineering
Handbook (very large).

## 3. Architecture

![OrbitDocs architecture: offline build once, online flow per question](images/architecture.png)

Code map (all under `src/orbitdocs/`): `corpus/` (extract, chunk), `indexing/` (tokenizer, BM25,
vectors, embedders), `retrieval/` (hybrid pipeline), `generation/` (prompt, gate, validator,
service), `llm/` (OpenAI client, budget, cache), `evaluation/`, `api/`, `cli.py`. Everything
that can vary lives in `config.py` (environment variables with an `ORBITDOCS_` prefix) so that
experiments change settings, not code. The CLI, the HTTP API and the tests all go through the
same `RAGService`.

## 4. Decisions, with reasons

### 4.1 Extraction and chunking

Retrieval can only be as good as the passages it searches, and these PDFs are hostile:
running headers, two page-number systems (the PDF page differs from the printed one by 8 in
CubeSat 101 and by about 16 to 20 in the SoA report), sidebars, drop caps, dot-leader contents
pages and tables.

* **Structure-aware chunks, not fixed windows.** Paragraphs and CDS clauses are never split
  unless one alone is too long; neighbours are packed up to 1,800 characters; a new section
  starts a new chunk once the current one holds 450 characters (shorter sections merge forward
  so no chunk is a bare heading). Long paragraphs are split at sentence boundaries with
  150 characters of overlap. A paragraph that starts in lower case continues from the previous
  page and is allowed to overshoot by 25 % rather than begin a chunk mid-sentence.
* **Tables are chunked by row groups** that repeat the caption and header row, so a row such
  as "3U | 6.00" always travels with its column names. Mostly-empty rows (merged cells) are
  compacted to their filled cells.
* **Sidebars are separate chunks** so call-out text is not glued onto the main narrative.
* **Every chunk records its heading path and both page numbers.** Citations show the PDF page
  (what you see in a viewer) and the printed folio, e.g. "p. 64 (printed 48)", so the reader
  never has to guess which one is meant.
* **The heading path is prepended to the text that is embedded**, not to the text that is
  shown: "CDS > 2.3 Electrical Specifications" helps the vector model place a clause without
  cluttering the cited passage.
* References and acknowledgements are skipped; they match many queries by name but answer none.
* Document-specific quirks (pages to skip, sidebar position, chapter header pattern) are
  manifest entries. The chunker has no `if document == "cds"` branches.

### 4.2 Retrieval

* **Own BM25 (about 125 lines, NumPy/CSR postings)** instead of a library: it is small, fast
  at this size (sub-millisecond), and lets the tokenizer be tuned. The tokenizer keeps tokens
  that matter in this domain intact (`6U`, `P-POD`, clause numbers like `2.2.5`), stems with
  Snowball, and indexes hyphenated words both split and fused so `out-gassing` finds
  `outgassing`. The tokenizer version is stored in the index metadata and checked on load, so a
  stale index is refused rather than silently misused.
* **Exact (brute-force) vector search.** About 1,000 vectors of 384 numbers: a matrix product
  takes microseconds. An approximate index (FAISS, HNSW) would add a dependency and recall loss
  to solve a problem that does not exist at this size. This is a decision to revisit at
  roughly 100,000 passages.
* **Reciprocal Rank Fusion (k = 60)** to combine the two lists. RRF uses ranks, not scores, so
  it needs no normalisation between BM25 scores and cosine similarities and has no weights to
  tune on a small dataset. Keyword search is what finds `RBF` or `2.3.7`; vectors find
  "inhibit" when the question says "safety switch". The ablation ladder (section 6) measures
  whether fusion actually earns its place on this corpus.
* **Cross-encoder reranking** (`BAAI/bge-reranker-base`) of the top 25 fused candidates. A
  cross-encoder reads question and passage together, which is much more accurate than comparing
  precomputed vectors but too slow to run over everything, hence the two-stage design. The
  depth (25) is the main latency knob and is swept in the evaluation.
* **Local models for everything except the answer.** `bge-small-en-v1.5` (embeddings) and
  `bge-reranker-base` run on a CPU for free. Hosted embeddings would cost money for no
  measurable gain at this scale, and local models keep the system usable offline for search.
* **Offline stand-ins** (`hashing-512`, `lexical`) exist so tests and CI need no downloads.
  They are bag-of-words and are explicitly not semantic; the README warns against judging
  quality with them.

### 4.3 Generation and citations

* **One cheap LLM call per question**, with only the top 5 passages (at most 9,000 characters).
  The model is told to use only the numbered passages, cite them as `[C1]`, copy numbers and
  units exactly, report disagreement instead of picking a side, and answer
  `INSUFFICIENT_EVIDENCE` if the passages do not contain the answer. The fixed instructions come
  first in the prompt so provider-side prompt caching can reuse them.
* **Citation markers refer to passages, and a local validator checks every answer** without
  another model call. It verifies that markers refer to supplied passages, that each
  substantive sentence is cited, that the sentence's words are mostly present in what it cites
  (lexical support of at least 0.5) and that every number in it appears in the cited text or in
  the document name printed above it. Statements that something is absent from the sources,
  lead-ins ending in a colon and list numbering ("1)") are not treated as claims.
  Problems never hide the answer; they are shown as "check against the sources" warnings and
  recorded in the evaluation. Validation is deliberately lexical: it catches fabricated numbers
  and mis-cited sentences cheaply, but it is not a proof of faithfulness (see section 8).
* **Page labels come from the passages, never from the model.** The model only picks which
  passage supports a sentence; the document name and page printed under the answer are looked
  up from the stored metadata, so the model cannot invent a page number.

### 4.4 Abstention: two layers

1. **Evidence gate (before the LLM).** The top reranker score is compared with a threshold
   calibrated on labelled answerable and unanswerable dev questions (`eval calibrate`; default
   target: 95 % of answerable questions must pass, and the AUC of the signal is reported). A
   question that fails never reaches the API, so out-of-scope questions cost nothing. The gate
   stores which score it was calibrated for and **fails open** if the configured reranker
   differs, because a threshold from another model is meaningless.
2. **The model's own `INSUFFICIENT_EVIDENCE` reply** catches the cases where passages look
   related but do not contain the answer (for example a question about a number the document
   never states).

Two layers because they fail differently: the gate is cheap but can only judge "is anything
relevant?", the model can judge "is this answered?" but costs money. An abstention returns the
closest passages so the user can still look.

### 4.5 Cost control

Retrieval and reranking are free and local, so the API is called once per answered question. On
top of that: answers are cached by a hash of the full request (model, prompt, parameters), so
repeating a question or re-running an evaluation costs nothing; every call passes a budget guard
that refuses, not warns, once the persisted token or dollar total would be exceeded; `eval
answers` prints the worst-case cost and asks before spending; `--limit` gives a trial
run. Prices are never hard-coded (they change); the dollar cap activates when the user supplies
prices in `config/pricing.toml`, and the token cap is always on.

### 4.6 Interfaces

A Typer CLI (`ask`, `search`, `chunks`, `eval ...`, `doctor`, `usage`), a FastAPI service and a
single-file web page. The web page and API start without an OpenAI key and then offer search
only. `search` and `chunks` exist for a reason: when an answer is wrong, the first question is
whether retrieval or generation failed, and these show the retrieval side for free.

**Highlighting in the PDF.** A citation is only as good as the reader's ability to check it, so
the web page shows the cited PDF page with the text marked. A stored passage is cleaned text
(headers removed, hyphenated breaks joined, tables flattened) and cannot be found by searching
the PDF for it. `highlight.py` instead aligns the passage's words, in order, with the words
PyMuPDF reports for the page (`difflib.SequenceMatcher`, runs shorter than two words ignored as
chance) and merges the matched words into one box per line or table cell. Boxes are fractions
of the page, so the browser draws them over the cached page image at any size, and page
rotation is applied. A second, tighter layer marks the clause an answer sentence rests on: a
window about as long as the sentence slides over the matched words and keeps the one that
covers the most sentence terms (numbers and identifiers count double, words the passage is full
of count less), with up to two windows when a sentence draws on two clauses. The sentences come
from the answer itself (`claims_by_marker`), so nothing extra is asked of the model and no API
call is made. The passage layer is reliable; the clause layer is a best guess and says nothing
when too little of the sentence is found. On the real corpus every passage is located
(coverage median 100%, five passages below 70% are flagged "approximate") in about 11 ms, and
sampled boxes always sit on printed text.

## 5. Engineering practices

* Python 3.11, typed throughout and checked with `mypy` (strict); `ruff` for lint and format.
* About 180 tests. Pure functions (tokenizer, BM25, fusion, metrics, validator, gate) are unit
  tested; the pipeline, API, CLI and evaluation run end to end on a small synthetic PDF built in
  the test suite and a fake LLM, so no test needs network access. A marked group of
  "corpus" tests checks the real NASA PDFs: table extraction, clause 2.2.5 on page 12,
  page-number repair, absence of dot leaders and control characters, and size distribution.
* Bugs found by this process and fixed (they are why the corpus tests exist): chunks that
  began mid-URL, drop caps lost ("ow do you start"), control characters in headings, a
  validator that treated a marker after the full stop as an uncited sentence, an
  nDCG that could exceed 1 when several chunks came from the same gold page.
* Found when the five later documents were added: a table of contents with `…` leaders parsed
  as a table; a guide whose headings differ from body text only by typeface (now detected by
  font name); bullet glyphs on their own line gluing a whole list into one paragraph; a sentence
  cut by a page break starting the next chunk in lower case (now kept together, and the chunk
  lists both pages); non-breaking hyphens (`multi\u2011payload`) hiding words from keyword search.

## 6. Evaluation

### 6.1 The golden set

123 questions in `eval/golden.jsonl` (generated from `scripts/build_golden.py`):

| Group | Questions | Purpose |
|---|---|---|
| CDS | 20 | exact numbers, "shall" clauses, acronyms, table lookup |
| CubeSat 101 | 17 | process, timing, testing, licensing |
| SoA 2026 | 24 | survey facts across 10 of its 13 chapters |
| LSP-REQ-317.01 | 8 | requirements and test-table values |
| Proposer's Guide | 6 | proposal rules and reviewer criteria |
| Lessons Learned | 5 | bulleted advice from past teams |
| JSpOC | 5 | tracking-centre recommendations |
| Mission Success Handbook | 6 | testing hours, vibration, risk classes |
| Cross-document | 12 | needs passages from two documents, including where they disagree |
| Unanswerable | 20 | topics that are in none of the PDFs (measures abstention) |

Types: factual 37, numeric 34, definition 8, procedure 5, table lookup 5, acronym 2,
multi-hop 12, unanswerable 20. The set is split into **dev** (63, for tuning and for calibrating
the gate) and **test** (60, reported once), alternating within each group so both are balanced.

How the labels were made trustworthy:

* **Gold is a page plus a verbatim quote**, not a chunk id. Chunking can change without
  invalidating the labels. A fact stated on several pages lists the extra pages as
  alternatives, any of which satisfies the question, so a correct citation of a second valid
  page is not scored as wrong.
* **`eval validate` checks every quote against the PDF itself** (not our chunks), and checks
  that each "unanswerable" topic really occurs nowhere in the corpus. Unanswerability is
  verified, not assumed.
* Key facts for correctness checks are matched on whole words and numbers
  (`2.3.7` does not satisfy `3`), ignoring case, spacing, thousands separators and trailing
  zeros (`6.00 kg` = `6 kg`), with `a|b` alternatives for legitimate rewordings.

A 123-question set is enough to compare configurations and to catch regressions, not enough for
tight confidence intervals. With 60 test questions, one question is 1.7 percentage points; read
small differences accordingly. When a new document repeats a fact an older question already
asks about (RF inhibits, when the AoPO is released), the older question gained an alternative
page, so citing the new document is not scored as a mistake.

### 6.2 What is measured

| Aspect | Metrics |
|---|---|
| Retrieval | Hit@1/3/5/10, Recall@k, MRR, nDCG@10, by question type, by variant |
| Ablation ladder | BM25 only, vectors only, hybrid, hybrid + rerank, so each component must justify itself |
| Answers | key-fact recall, strict correctness (answered and every fact present), false-abstention rate |
| Citations | precision (cited passages contain gold evidence), recall (gold evidence is cited), share of answers with no validator warning |
| Abstention | precision, recall, F1 on the unanswerable set; questions stopped by the gate |
| Latency | p50 and p95 per stage: BM25, vectors, fusion, rerank, generation, total |
| Cost | tokens and (given prices) dollars per question and per run |
| Optional | LLM-as-judge for correctness and faithfulness on a small sample, using a second call |

### 6.3 The optimisation study

The brief asks for an optimisation. The levers worth testing, each a configuration change:

1. **Rerank depth** (10, 20, 30, 50): `eval retrieval --sweep` reports quality against rerank
   latency; the knee of that curve is the right default.
2. **Context size** (`k_context` 3 / 5 / 8): fewer passages mean fewer tokens and lower cost,
   more passages mean higher recall; compare answer correctness and tokens per answer.
3. **Fusion** (RRF vs BM25-only): the ablation shows whether vectors add anything on this
   corpus.
4. **Gate threshold**: the operating point trades false abstentions against API spend on
   unanswerable questions.
5. **Embedding model** (small vs base) and **chunk size**: re-index, re-run the retrieval
   evaluation.

Procedure: tune on dev, freeze, report once on test. Write down the changes and the numbers
before and after in the report; a change that does not move dev should not be kept for
elegance.

### 6.4 Honest limits of the evaluation

* Lexical key-fact matching can under-score a correct answer phrased unusually, and can
  over-score an answer that contains the right number in the wrong context. The optional judge
  and reading the failures table (every run writes one) are the corrective.
* The questions were written by the same people who built the system. They are checked against
  the PDFs, but they are not an independent sample of what real users would ask. Adding a few
  questions from real users is the most valuable improvement.

## 7. Known limitations

* **Check-mark matrices lose their columns.** CDS Table 3 marks which dispenser supports which
  feature with an "X"; the text layer keeps the X's but not reliably which column each belongs
  to. The Mission Success Handbook's risk-tolerance and lifetime tables (its Tables 1 and 2) have
  the same problem to a lesser degree: the cell text is intact but some column labels are
  garbled (stray letters from a symbol font). Questions about such matrices will be answered
  poorly or the model will abstain. Parsing tables as images or with a layout model would fix
  this.
* **Revisions are not ranked.** The corpus contains documents of different dates that disagree
  (LSP-REQ-317.01 Rev B versus CDS 14.1). Answers cite both; nothing decides which governs.
* **Section labels follow the chunk start.** A chunk that spans a heading boundary is labelled
  with the section it begins in, though the later heading appears in its text. The page is
  always right; the section label can lag.
* **Text only.** Figures, charts and photographs are not searched. A question whose answer is
  only in a figure is out of reach.
* **Highlights follow the text layer.** Tables are boxed cell by cell but a cell is not tied to
  its row or column header; the clause layer is a heuristic (it lands on the gold quote in about
  three of four checks against the golden references) and scanned PDFs without a text layer
  could not be highlighted without OCR.
* **Lexical citation validation.** It catches wrong numbers and mis-cited sentences, not subtle
  distortions (negation, a swapped subject). The optional judge is the check for those.
* **Static corpus, no updates.** Re-run `orbitdocs build` after changing PDFs or the manifest.
* **One-turn Q&A.** There is no conversation memory; each question stands alone. This is
  deliberate: it keeps answers reproducible and cacheable.
* **PDF page numbers.** The CubeSat 101 and SoA PDFs have a front-matter offset; citations show
  both numbers. If a PDF is replaced by a different edition, the golden pages must be
  re-validated (`eval validate` will say which ones broke).

## 8. What has and has not been verified

Verified in the development environment (no internet access to Hugging Face or OpenAI):

* the parser and chunker on the eight real PDFs (1,081 passages: SoA 797, CubeSat 101 165,
  GSFC handbook 37, CDS 32, LSP-REQ 18, Proposer's Guide 17, Lessons Learned 9, JSpOC 6) and
  the corpus tests above. The three original documents were re-parsed after the later parser
  changes and compared with the earlier output: no text lost, only page-break sentences rejoined;
* the whole pipeline, API, CLI and evaluation harness with a synthetic PDF, a fake LLM and the
  offline stand-in models;
* all 123 golden labels against the PDFs.

**Not yet verified, because it needs your machine:** the real embedding and reranker models'
retrieval quality, the real language model's answers and citations, the gate calibration with
the real reranker, and the latency numbers. Any figure from a run with `hashing-512` and
`lexical` describes the plumbing, not the system. The first real numbers come from
`orbitdocs eval retrieval` (free) and then `orbitdocs eval answers --limit 5`.

## 9. Possible extensions

* Query rewriting for follow-up questions (needs conversation state).
* A learned or tuned weighting between BM25 and vectors if the ablation shows one side
  dominating.
* Layout-model table parsing for the matrix tables.
* A small review UI that shows retrieval and answer failures side by side to speed up
  labelling of more golden questions.
