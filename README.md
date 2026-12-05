# OrbitDocs

Ask a question about NASA CubeSat documents and get a short answer in which every claim cites a
document and page, or an honest "the documents don't say". Click a citation to see the passage
highlighted on the original PDF page.

![A citation opened on its PDF page: the retrieved passage in blue, the clause the answer relies on in yellow](docs/images/highlight-example.png)

## What it does

- Reads the eight PDFs listed in `config/corpus.toml` and cuts them into 1,081 passages that
  respect headings, clauses and tables.
- Finds passages with keyword search (BM25) and vector search together, merges the two rankings,
  then re-orders the best candidates with a cross-encoder.
- Asks one OpenAI model to answer only from the top five passages, then checks the citations
  locally.
- Abstains when the evidence is weak, before spending anything on the API.
- Measures itself on 123 hand-checked questions.

## How it works

![OrbitDocs architecture: documents are indexed once; each question passes hybrid search, rerank, an evidence gate, one model call and a citation check](docs/images/architecture.png)

The reasons behind each choice are in [`docs/DESIGN.md`](docs/DESIGN.md).

## Results

![Hit@1 and Hit@5 of four retrieval variants, and their median latency](docs/images/retrieval-results.png)

Hybrid search finds the right page in the top five for 98.1% of questions, ahead of keywords
alone (97.1%) and vectors alone (93.2%). The reranker puts the right page first more often
(87.4% against 81.6%) but adds a median 9.3 s on CPU.

![Answer correctness and citation metrics for gpt-4o-mini and gpt-5-mini](docs/images/model-comparison.png)

Both answer models are correct on 92.5% of answerable questions. gpt-5-mini cites more
completely and costs about 1.8 times as much.

Retrieval covers all 103 answerable questions. Answer results use the 63-question dev split; the
test split is kept for the final run.

## Quick start

Needs Python 3.11 or newer. The PDFs are not in the repository: download them into `data/raw/`
first (links in [`data/raw/README.md`](data/raw/README.md)).

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1        # macOS/Linux: source .venv/bin/activate
pip install -e ".[local,dev]"     # "local" adds the embedding and reranker models (PyTorch)
copy .env.example .env            # add OPENAI_API_KEY; never commit .env
orbitdocs models                  # pick a small model; put its id in ORBITDOCS_LLM_MODEL
orbitdocs build                   # parse, chunk and index: 2-3 minutes, once
orbitdocs eval calibrate          # sets the evidence gate; free
orbitdocs doctor                  # checks PDFs, indexes, models and key
orbitdocs ask "How many independent RF inhibits are required?"
orbitdocs serve                   # web page at http://127.0.0.1:8000
```

In the web page, click a citation number or **View in PDF** to open the source page. Arrows step
through the sources, which can come from different PDFs. The API documentation is at `/docs`.

`search` and `chunks` never call an API. Only `ask`, the web Ask button and `eval answers` do.

## Keeping OpenAI spend low

| Protection | Effect |
|---|---|
| Local retrieval | Search, embeddings and reranking run on your machine. The API only writes the final answer. |
| Small prompt | Only the top 5 passages (at most 9,000 characters) are sent. |
| Evidence gate | A weak best passage means no API call at all. |
| Answer cache | Repeated questions and evaluation re-runs cost nothing (`.cache/llm`). |
| Hard budget | `ORBITDOCS_BUDGET_MAX_USD` (2.00) and `ORBITDOCS_BUDGET_MAX_TOKENS` (3,000,000) are checked before every call. `orbitdocs usage` shows the totals. |

The dollar cap needs prices: copy your model's from <https://openai.com/api/pricing/> into
`config/pricing.toml`. Without them only the token cap applies.

## Measuring quality

![Evaluation map: each group of metrics isolates one stage of the pipeline](docs/images/evaluation-map.png)

```powershell
orbitdocs eval validate             # every gold quote exists on its PDF page; free
orbitdocs eval retrieval            # BM25 vs vectors vs hybrid vs hybrid + rerank; free
orbitdocs eval answers --limit 5    # cheap trial of the full pipeline
orbitdocs eval answers --split dev  # tuning run
orbitdocs eval answers --split test # the final number; run once
```

Results are written to `eval/results/` as Markdown and JSON. The dev questions are for tuning
and calibration; the test questions are for the final report only. Gold labels are PDF pages with
a verbatim quote, so they stay valid when the chunking changes.

## Settings

All settings are in `src/orbitdocs/config.py` and can be set in `.env` with the `ORBITDOCS_`
prefix.

| Setting | Default | Meaning |
|---|---|---|
| `ORBITDOCS_EMBEDDING_MODEL` | `BAAI/bge-small-en-v1.5` | Vector model. Run `orbitdocs index` after changing it. |
| `ORBITDOCS_RERANKER_MODEL` | `BAAI/bge-reranker-base` | Cross-encoder. `none` turns reranking off. |
| `ORBITDOCS_RERANK_DEPTH` | `25` | Candidates the reranker scores. Cost grows with it. |
| `ORBITDOCS_LLM_MODEL` | you choose | A small model is enough: the answer is copied from the passages. |

`hashing-512` and `lexical` are offline stand-ins for tests. They are not semantic, so never
judge quality with them.

## Adding documents

1. Download the PDF into `data/raw/`.
2. Add a `[[documents]]` block to `config/corpus.toml` (copy an existing one).
3. Run `orbitdocs ingest --only <id>`, then `orbitdocs index`.
4. Add golden questions in `scripts/build_golden.py`, run it, then `orbitdocs eval validate`.

## Tests

```powershell
pytest                       # 207 tests, all offline
ruff check src tests
ruff format --check src tests
mypy src
```

## Project layout

| Path | Contents |
|---|---|
| `config/` | Corpus manifest and token prices |
| `src/orbitdocs/corpus/` | PDF extraction, headings, tables, chunking |
| `src/orbitdocs/indexing/` | Tokenizer, BM25, vector store, embedders |
| `src/orbitdocs/retrieval/` | Hybrid search, rank fusion, reranker |
| `src/orbitdocs/generation/` | Prompt, evidence gate, citation validator, answer service |
| `src/orbitdocs/highlight.py` | Finds a passage on its PDF page and returns the boxes to draw |
| `src/orbitdocs/llm/` | OpenAI client, budget guard, answer cache |
| `src/orbitdocs/evaluation/` | Golden set, metrics, runner, reports |
| `src/orbitdocs/api/`, `cli.py` | Web app and API; the `orbitdocs` command |
| `eval/` | 123 golden questions and results |
| `tests/` | Unit and integration tests |
| `docs/` | Design notes, technical report, run book |

## More documentation

- [`docs/DESIGN.md`](docs/DESIGN.md): architecture, decisions, trade-offs and limitations.
- [`docs/OrbitDocs_Technical_Report.docx`](docs/OrbitDocs_Technical_Report.docx): the report.
- [`docs/OrbitDocs_Run_Book.docx`](docs/OrbitDocs_Run_Book.docx): step-by-step operating guide.

## Licensing notes

- PDF text is extracted with **PyMuPDF**, licensed AGPL-3.0 or commercially. That is fine for
  coursework and internal use. Before distributing or hosting this as a service, read the AGPL
  terms or swap in a permissively licensed extractor.
- The NASA documents are not redistributed here. `data/raw/README.md` lists where each one comes
  from; check each document's reuse terms before publishing them.
