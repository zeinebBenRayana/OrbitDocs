"""Command-line interface: ``orbitdocs --help``.

Typical first run::

    orbitdocs build        # parse the PDFs, chunk them, build the BM25 + vector indexes
    orbitdocs doctor       # check that everything needed is in place
    orbitdocs search "maximum mass of a 3U CubeSat"
    orbitdocs ask "What are the requirements for the RBF pin?"
    orbitdocs serve        # web page + HTTP API on http://127.0.0.1:8000
"""

from __future__ import annotations

import functools
import importlib.util
import logging
import sys
from collections import Counter
from collections.abc import Callable
from pathlib import Path
from typing import ParamSpec, TypeVar

import typer
from rich.console import Console
from rich.markup import escape
from rich.table import Table
from rich.text import Text

from orbitdocs.config import Settings
from orbitdocs.corpus.ingest import ingest_corpus, load_chunks
from orbitdocs.corpus.manifest import ManifestError, load_manifest
from orbitdocs.evaluation import report as rpt
from orbitdocs.evaluation.dataset import DatasetError, load_golden
from orbitdocs.factory import build_llm, build_retriever, build_service
from orbitdocs.generation.gate import EvidenceGate, load_gate, save_gate
from orbitdocs.indexing.embedders import create_embedder
from orbitdocs.indexing.store import IndexMismatchError, build_index, load_index
from orbitdocs.llm.base import LLMError
from orbitdocs.llm.budget import BudgetExceededError, UsageLedger
from orbitdocs.llm.pricing import ModelPrice, load_pricing
from orbitdocs.retrieval.pipeline import SEARCH_MODES, mode_config
from orbitdocs.types import Answer, AnswerStatus, Hit, TokenUsage

console = Console()
err_console = Console(stderr=True)

app = typer.Typer(
    name="orbitdocs",
    help="Ask questions about CubeSat engineering documents and get answers cited to the page.",
    no_args_is_help=True,
    add_completion=False,
    pretty_exceptions_show_locals=False,
)
eval_app = typer.Typer(
    help="Measure retrieval quality, answer quality, citation accuracy and latency.",
    no_args_is_help=True,
)
app.add_typer(eval_app, name="eval")

P = ParamSpec("P")
R = TypeVar("R")


class _State:
    verbose = False


_EXPECTED_ERRORS = (
    FileNotFoundError,
    IndexMismatchError,
    LLMError,
    BudgetExceededError,
    DatasetError,
    ManifestError,
    ValueError,  # includes invalid settings
)


def handled(fn: Callable[P, R]) -> Callable[P, R]:
    """Show expected failures as one clear line instead of a traceback (``--verbose`` re-raises)."""

    @functools.wraps(fn)
    def wrapper(*args: P.args, **kwargs: P.kwargs) -> R:
        try:
            return fn(*args, **kwargs)
        except _EXPECTED_ERRORS as exc:
            if _State.verbose:
                raise
            err_console.print(f"[bold red]Error:[/] {escape(str(exc))}")
            raise typer.Exit(1) from exc

    return wrapper


@app.callback()
def main(
    verbose: bool = typer.Option(False, "--verbose", "-v", help="Log details and show tracebacks."),
) -> None:
    _State.verbose = verbose
    logging.basicConfig(
        level=logging.INFO if verbose else logging.WARNING, format="%(levelname)s %(message)s"
    )


def _settings() -> Settings:
    return Settings()


def _money(value: float | None) -> str:
    return "unknown" if value is None else f"${value:,.4f}"


def _seconds(ms: float) -> str:
    return f"{ms / 1000:.1f} s" if ms >= 1000 else f"{ms:.0f} ms"


# =========================================================================================
# Building the corpus and indexes
# =========================================================================================


@app.command()
@handled
def ingest(
    only: list[str] = typer.Option(
        [], "--only", "-d", help="Only these document ids (repeatable)."
    ),
) -> None:
    """Parse the PDFs listed in config/corpus.toml and cut them into passages."""
    settings = _settings()
    with console.status("Reading PDFs (tables and layout take a minute)..."):
        reports = ingest_corpus(settings, only or None)
    table = Table(title="Ingested documents")
    for column in ("Document", "Pages", "Passages", "Characters", "Passage types"):
        table.add_column(
            column, justify="left" if column in ("Document", "Passage types") else "right"
        )
    for r in reports:
        kinds = ", ".join(f"{k} {v}" for k, v in sorted(r.by_kind.items()))
        table.add_row(r.doc_id, str(r.pages_parsed), str(r.chunks), f"{r.characters:,}", kinds)
    console.print(table)
    console.print(f"Wrote {escape(str(settings.chunks_path))}")


@app.command()
@handled
def index(
    dense: bool = typer.Option(
        True, "--dense/--no-dense", help="Also embed passages for vector search."
    ),
) -> None:
    """Build the keyword (BM25) and vector indexes from the ingested passages."""
    settings = _settings()
    chunks = load_chunks(settings.chunks_path)
    embedder = None
    if dense:
        with console.status(
            f"Loading embedding model {settings.embedding_model} (first run downloads it)..."
        ):
            embedder = create_embedder(settings.embedding_model, settings.embedding_batch_size)
    with console.status(f"Indexing {len(chunks)} passages..."):
        bundle = build_index(chunks, embedder, settings.index_dir)
    secs = bundle.meta["build_seconds"]
    console.print(
        f"Indexed {len(chunks)} passages: BM25 {secs['bm25']} s"
        + (
            f", vectors {secs['dense']} s with {escape(bundle.meta['embedder'])}"
            if embedder
            else ", no vectors"
        )
        + "."
    )
    if load_gate(settings.gate_path).active:
        console.print(
            "[yellow]The abstention threshold was calibrated on the old index. "
            "Run `orbitdocs eval calibrate` again.[/]"
        )


@app.command()
@handled
def build(
    dense: bool = typer.Option(True, "--dense/--no-dense"),
    only: list[str] = typer.Option([], "--only", "-d"),
) -> None:
    """Run ingest and index in one go."""
    ingest(only=only)
    index(dense=dense)


# =========================================================================================
# Searching and asking
# =========================================================================================


def _print_hits(hits: list[Hit], full: bool) -> None:
    for hit in hits:
        c = hit.chunk
        head = Text()
        head.append(f"{hit.rank}. ", style="bold")
        head.append(f"{c.doc_title}", style="bold")
        head.append(f", {c.page_label}", style="cyan")
        head.append(f"   score {hit.score:.3f}", style="dim")
        console.print(head)
        console.print(Text(c.section or "(document start)", style="italic"))
        body = c.text if full else " ".join(c.text.split())
        if not full and len(body) > 320:
            body = body[:319] + "…"
        console.print(Text(body))
        console.print()


@app.command()
@handled
def search(
    query: str = typer.Argument(..., help="What to look for."),
    k: int = typer.Option(5, "--k", "-k", min=1, max=20, help="How many passages to show."),
    mode: str = typer.Option(
        "hybrid_rerank", "--mode", "-m", help=f"One of: {', '.join(SEARCH_MODES)}."
    ),
    full: bool = typer.Option(False, "--full", help="Show whole passages."),
) -> None:
    """Find the best passages for a query. Free: uses no language model and no API."""
    if mode not in SEARCH_MODES:
        raise ValueError(f"Unknown mode {mode!r}; choose one of {', '.join(SEARCH_MODES)}.")
    settings = _settings()
    with console.status("Loading indexes and models..."):
        retriever = build_retriever(settings)
    cfg = mode_config(retriever.config, mode, k, retriever.reranker is not None)
    result = retriever.retrieve(query, cfg)
    _print_hits(result.hits, full)
    timings = ", ".join(
        f"{name} {_seconds(ms)}" for name, ms in result.timings_ms.items() if name != "total"
    )
    total = _seconds(result.timings_ms.get("total", 0.0))
    console.print(f"[dim]{cfg.label()}: {total} ({escape(timings)})[/]")


def _print_answer(answer: Answer, settings: Settings, show_context: bool) -> None:
    if answer.status is AnswerStatus.ANSWERED:
        console.print(Text(answer.text))
    else:
        console.print(Text(answer.text, style="yellow"))
    cited = {c.marker: c for c in answer.citations}
    if cited:
        console.print("\n[bold]Sources[/]")
        for marker, c in cited.items():
            where = (
                f"{c.doc_title}, {c.section}, {c.page_label}"
                if c.section
                else f"{c.doc_title}, {c.page_label}"
            )
            console.print(Text(f"  [{marker}] {where}"))
    if answer.warnings:
        console.print("\n[bold red]Check against the sources:[/]")
        for warning in answer.warnings:
            console.print(Text(f"  - {warning}"))
    if show_context or answer.status is AnswerStatus.ABSTAINED_NO_EVIDENCE:
        console.print("\n[bold]Closest passages[/]")
        _print_hits(answer.context, full=False)
    timings = ", ".join(f"{k} {_seconds(v)}" for k, v in answer.timings_ms.items() if k != "total")
    usage = answer.usage
    spent = (
        f"{usage.prompt_tokens:,} prompt + {usage.completion_tokens:,} completion tokens"
        + (" (from the local cache, no API cost)" if answer.llm_cached else "")
        if usage.total
        else "no language model call"
    )
    total = _seconds(answer.timings_ms.get("total", 0.0))
    console.print(f"\n[dim]{total} total ({escape(timings)}); {spent}[/]")
    totals = UsageLedger(settings.usage_ledger).totals()
    console.print(
        f"[dim]Budget used so far: {totals.tokens:,} of {settings.budget_max_tokens:,} tokens, "
        f"{_money(totals.usd)} of ${settings.budget_max_usd:.2f}[/]"
    )


@app.command()
@handled
def ask(
    question: str = typer.Argument(..., help="A question about the documents."),
    show_context: bool = typer.Option(
        False, "--context", help="Also list every passage sent to the model."
    ),
) -> None:
    """Answer a question from the documents, citing document and page."""
    settings = _settings()
    with console.status("Loading indexes and models..."):
        service = build_service(settings)
    with console.status("Searching and writing the answer..."):
        answer = service.ask(question)
    _print_answer(answer, settings, show_context)


@app.command()
@handled
def serve(
    host: str = typer.Option("127.0.0.1", help="Use 0.0.0.0 to reach it from other devices."),
    port: int = typer.Option(8000),
) -> None:
    """Start the web page and HTTP API (interactive API docs at /docs)."""
    import uvicorn

    from orbitdocs.api.app import create_app

    settings = _settings()
    if not (settings.index_dir / "index_meta.json").exists():
        raise FileNotFoundError("No index found. Run `orbitdocs build` first.")
    console.print(f"OrbitDocs on http://{host}:{port} (loading models takes a few seconds)")
    uvicorn.run(create_app(settings=settings), host=host, port=port, log_level="warning")


@app.command()
@handled
def chunks(
    doc: str = typer.Option(..., "--doc", "-d", help="Document id, e.g. cds."),
    page: int | None = typer.Option(None, "--page", "-p", help="PDF page number (1-based)."),
    grep: str | None = typer.Option(
        None, "--grep", "-g", help="Only passages containing this text."
    ),
) -> None:
    """Print the passages the parser produced, to check extraction quality."""
    settings = _settings()
    found = [c for c in load_chunks(settings.chunks_path) if c.doc_id == doc]
    if page is not None:
        found = [c for c in found if page in c.pdf_pages]
    if grep:
        found = [c for c in found if grep.lower() in c.text.lower()]
    for c in found:
        console.print(
            Text(
                f"{c.chunk_id}  [{c.kind}]  {c.section or '(document start)'}  {c.page_label}",
                style="bold",
            )
        )
        console.print(Text(c.text))
        console.print()
    console.print(f"[dim]{len(found)} passages[/]")


# =========================================================================================
# Models, spending and health
# =========================================================================================

_NOT_CHAT = (
    "embedding",
    "whisper",
    "tts",
    "dall-e",
    "moderation",
    "image",
    "audio",
    "realtime",
    "transcribe",
    "search",
    "computer",
    "codex",
    "davinci",
    "babbage",
    "instruct",
    "sora",
)


@app.command()
@handled
def models(all_: bool = typer.Option(False, "--all", help="Include non-chat models.")) -> None:
    """Show the configured models and which OpenAI models your key can use."""
    settings = _settings()
    local = Table(title="Local models (free, run on this computer)")
    local.add_column("Role")
    local.add_column("Setting")
    local.add_column("Value")
    local.add_row("Embeddings", "ORBITDOCS_EMBEDDING_MODEL", settings.embedding_model)
    local.add_row("Reranker", "ORBITDOCS_RERANKER_MODEL", settings.reranker_model)
    console.print(local)

    prices = load_pricing(settings.pricing_path)
    console.print(
        f"\nAnswer model (ORBITDOCS_LLM_MODEL): {escape(settings.llm_model or 'not set')}"
    )
    key = settings.openai_api_key
    if key is None:
        console.print(
            "OPENAI_API_KEY is not set, so OpenAI models can't be listed. Put it in .env."
        )
        return
    try:
        from orbitdocs.llm.openai_client import list_available_models

        ids = list_available_models(key.get_secret_value(), settings.openai_base_url)
    except Exception as exc:  # network/auth errors from the SDK; shown, not hidden
        raise LLMError(f"Could not list models: {exc}") from exc
    shown = ids if all_ else [i for i in ids if not any(bad in i for bad in _NOT_CHAT)]
    table = Table(title=f"OpenAI models your key can use ({len(shown)})")
    table.add_column("Model")
    table.add_column("Price in config/pricing.toml")
    for model in shown:
        table.add_row(model, "yes" if model in prices else "no")
    console.print(table)
    console.print(
        "Pick a small, inexpensive model for answers (the passages do the heavy lifting), set "
        "ORBITDOCS_LLM_MODEL, and copy its prices from OpenAI's pricing page into "
        "config/pricing.toml so the dollar cap works."
    )


@app.command()
@handled
def usage() -> None:
    """Show how much of the API budget has been used."""
    settings = _settings()
    totals = UsageLedger(settings.usage_ledger).totals()
    console.print(f"API calls so far: {totals.calls}")
    console.print(f"Tokens: {totals.tokens:,} of {settings.budget_max_tokens:,} allowed")
    console.print(f"Spend: {_money(totals.usd)} of ${settings.budget_max_usd:.2f} allowed")
    cache_files = (
        len(list(settings.llm_cache_dir.rglob("*.json"))) if settings.llm_cache_dir.exists() else 0
    )
    console.print(f"Cached answers (repeats are free): {cache_files}")


Check = tuple[str, str, str]  # (name, status: ok | WARN | FAIL, detail)


def _has_package(name: str) -> bool:
    return importlib.util.find_spec(name) is not None


def _check_corpus(settings: Settings) -> list[Check]:
    try:
        specs = load_manifest(settings.corpus_manifest)
    except (FileNotFoundError, ManifestError) as exc:
        return [("Corpus manifest", "FAIL", str(exc))]
    missing = [s.file for s in specs if not s.pdf_path(settings.raw_dir).exists()]
    if not missing:
        pdfs: Check = ("PDFs", "ok", f"all {len(specs)} found")
    else:
        status = "FAIL" if len(missing) == len(specs) else "WARN"
        pdfs = ("PDFs", status, f"missing from {settings.raw_dir}: {', '.join(missing)}")
    manifest: Check = (
        "Corpus manifest",
        "ok",
        f"{len(specs)} documents in {settings.corpus_manifest.name}",
    )
    return [manifest, pdfs]


def _check_index(settings: Settings) -> list[Check]:
    if not settings.chunks_path.exists():
        return [("Passages", "FAIL", "not built. Run `orbitdocs build`.")]
    chunks = load_chunks(settings.chunks_path)
    per_doc = Counter(c.doc_id for c in chunks)
    listing = ", ".join(f"{doc} {n}" for doc, n in sorted(per_doc.items()))
    rows: list[Check] = [("Passages", "ok", f"{len(chunks)} ({listing})")]
    try:
        specs = load_manifest(settings.corpus_manifest)
    except (FileNotFoundError, ManifestError):
        specs = []
    absent = sorted({s.id for s in specs} - set(per_doc))
    if absent:
        rows.append(
            (
                "Passages vs manifest",
                "WARN",
                f"none yet for {', '.join(absent)}. Run `orbitdocs build`.",
            )
        )
    try:
        dense = load_index(settings.index_dir, chunks).dense
    except FileNotFoundError:
        return [*rows, ("Index", "FAIL", "not built. Run `orbitdocs build`.")]
    except IndexMismatchError as exc:
        return [*rows, ("Index", "FAIL", str(exc))]
    kind = f"vectors from {dense.model_name}" if dense else "no vectors (keyword only)"
    rows.append(("Index", "ok", f"BM25 + {kind}"))
    if dense and dense.model_name != settings.embedding_model:
        rows.append(
            (
                "Embedding model",
                "WARN",
                f"index built with {dense.model_name} but settings say {settings.embedding_model}; "
                "queries use the index's model. Run `orbitdocs index` to switch.",
            )
        )
    return rows


def _check_local_models(settings: Settings, load: bool) -> list[Check]:
    rows: list[Check] = []
    for label, name in (
        ("Embedding model", settings.embedding_model),
        ("Reranker", settings.reranker_model),
    ):
        if name.startswith("hashing") or name in ("", "none", "lexical"):
            rows.append((label, "ok", f"{name or 'none'} (offline stand-in, nothing to download)"))
        elif _has_package("sentence_transformers"):
            rows.append((label, "ok", f"{name} (sentence-transformers installed)"))
        else:
            rows.append(
                (
                    label,
                    "FAIL",
                    'sentence-transformers is missing. Run `pip install -e ".[local]"`.',
                )
            )
    if load:
        try:
            with console.status("Loading models..."):
                build_retriever(settings)
            rows.append(("Models load", "ok", "embedder and reranker loaded"))
        except Exception as exc:  # any load failure (download, memory) is a check result
            rows.append(("Models load", "FAIL", f"{type(exc).__name__}: {exc}"))
    return rows


def _check_gate(settings: Settings) -> list[Check]:
    gate = load_gate(settings.gate_path)
    if not gate.active:
        return [
            (
                "Abstention threshold",
                "WARN",
                "not calibrated (`orbitdocs eval calibrate`); only the model decides to refuse.",
            )
        ]
    rows: list[Check] = [("Abstention threshold", "ok", f"{gate.threshold:.3f} for {gate.signal}")]
    reranker = settings.reranker_model
    if gate.signal and reranker not in ("", "none") and not gate.signal.endswith(reranker):
        rows.append(
            (
                "Threshold matches reranker",
                "WARN",
                f"calibrated for {gate.signal}, current reranker is {reranker}. Recalibrate.",
            )
        )
    return rows


def _check_llm(settings: Settings, online: bool) -> list[Check]:
    key = settings.openai_api_key
    rows: list[Check] = [
        (
            "OpenAI key",
            "ok" if key else "WARN",
            "set" if key else "not set: search works, answers need it (OPENAI_API_KEY in .env)",
        )
    ]
    model = settings.llm_model
    if not model:
        rows.append(
            ("Answer model", "WARN", "ORBITDOCS_LLM_MODEL is not set (see `orbitdocs models`).")
        )
    elif model in load_pricing(settings.pricing_path):
        rows.append(("Answer model", "ok", model))
    else:
        rows.append(
            (
                "Answer model",
                "WARN",
                f"{model}: no price in config/pricing.toml, so only the token cap applies",
            )
        )
    if online and key and model:
        try:
            from orbitdocs.llm.openai_client import list_available_models

            available = list_available_models(key.get_secret_value(), settings.openai_base_url)
            found = model in available
            detail = "yes" if found else f"{model} is not in your key's model list"
            rows.append(("Model available to your key", "ok" if found else "FAIL", detail))
        except Exception as exc:  # network and auth errors from the SDK are a check result
            rows.append(("Model available to your key", "FAIL", f"{type(exc).__name__}: {exc}"))
    totals = UsageLedger(settings.usage_ledger).totals()
    over = totals.tokens >= settings.budget_max_tokens or totals.usd >= settings.budget_max_usd
    rows.append(
        (
            "Budget",
            "FAIL" if over else "ok",
            f"{totals.tokens:,} of {settings.budget_max_tokens:,} tokens, "
            f"{_money(totals.usd)} of ${settings.budget_max_usd:.2f}",
        )
    )
    return rows


def _check_golden(settings: Settings) -> list[Check]:
    if not settings.golden_set.exists():
        return [
            ("Golden questions", "WARN", f"{settings.golden_set} not found (needed for `eval`)")
        ]
    try:
        questions = load_golden(settings.golden_set)
    except DatasetError as exc:
        return [("Golden questions", "FAIL", str(exc))]
    splits = ", ".join(f"{k} {v}" for k, v in sorted(Counter(q.split for q in questions).items()))
    unanswerable = sum(not q.answerable for q in questions)
    return [("Golden questions", "ok", f"{len(questions)} ({splits}; {unanswerable} unanswerable)")]


@app.command()
@handled
def doctor(
    load_models: bool = typer.Option(False, "--load-models", help="Actually load the models."),
    online: bool = typer.Option(
        False, "--online", help="Ask OpenAI whether your key can use the model."
    ),
) -> None:
    """Check that the PDFs, indexes, models and keys are in place."""
    settings = _settings()
    version_ok = sys.version_info >= (3, 11)
    rows: list[Check] = [
        (
            "Python",
            "ok" if version_ok else "FAIL",
            f"{sys.version.split()[0]} (3.11 or newer needed)",
        ),
        *_check_corpus(settings),
        *_check_index(settings),
        *_check_local_models(settings, load_models),
        *_check_gate(settings),
        *_check_llm(settings, online),
        *_check_golden(settings),
    ]
    styles = {"ok": "green", "WARN": "yellow", "FAIL": "bold red"}
    table = Table(title="OrbitDocs health check")
    table.add_column("Check")
    table.add_column("Status")
    table.add_column("Detail", overflow="fold")
    for name, status, detail in rows:
        table.add_row(name, Text(status, style=styles[status]), Text(detail))
    console.print(table)
    if any(status == "FAIL" for _, status, _ in rows):
        raise typer.Exit(1)


# =========================================================================================
# Evaluation
# =========================================================================================


@eval_app.command("validate")
@handled
def eval_validate() -> None:
    """Check every golden question against the PDFs (quotes exist, 'unanswerable' really is)."""
    from orbitdocs.evaluation.validate import validate_golden

    settings = _settings()
    questions = load_golden(settings.golden_set)
    issues = validate_golden(questions, load_manifest(settings.corpus_manifest), settings.raw_dir)
    kinds = Counter(q.qtype for q in questions)
    console.print(
        f"{len(questions)} questions: " + ", ".join(f"{k} {v}" for k, v in sorted(kinds.items()))
    )
    if not issues:
        console.print(
            "[green]Every gold quote is on its page; no unanswerable phrase occurs in the PDFs.[/]"
        )
        return
    for issue in issues:
        console.print(Text(f"{issue.question_id}: {issue.message}", style="red"))
    console.print(f"[red]{len(issues)} problems.[/]")
    raise typer.Exit(1)


@eval_app.command("retrieval")
@handled
def eval_retrieval(
    split: str = typer.Option(
        "all", "--split", help="dev, test or all. Tune on dev; report on test once."
    ),
    out: Path = typer.Option(
        Path("eval/results"), "--out", help="Folder for the .json and .md results."
    ),
    sweep: bool = typer.Option(
        False, "--sweep", help="Also vary how many candidates the reranker sees."
    ),
    depths: str = typer.Option("10,20,30,50", help="Depths for --sweep."),
) -> None:
    """Compare BM25, vectors, hybrid and hybrid+rerank on the golden set. Free: no API calls."""
    from orbitdocs.evaluation.runner import (
        evaluate_retrieval,
        rerank_depth_sweep,
        standard_variants,
    )

    settings = _settings()
    questions = load_golden(settings.golden_set, split)
    if not questions:
        raise DatasetError(f"No questions in split {split!r}.")
    with console.status("Loading indexes and models..."):
        retriever = build_retriever(settings)
    variants = standard_variants(
        retriever.config, retriever.bundle.dense is not None, retriever.reranker is not None
    )
    full_pipeline = len(variants) - 1  # the last ablation step is the pipeline the service runs
    if sweep and retriever.reranker is not None:
        variants += rerank_depth_sweep(retriever.config, tuple(int(d) for d in depths.split(",")))
    summaries = []
    for label, cfg in variants:
        with console.status(f"Evaluating {label} on {len(questions)} questions..."):
            summaries.append(evaluate_retrieval(retriever, questions, cfg, label=label))
    first = summaries[0]
    heading = (
        f"{first.n_answerable} answerable questions ({split} split); "
        f"{first.n_unanswerable} unanswerable ones are excluded from these scores."
    )
    final = summaries[full_pipeline]
    markdown = "\n\n".join(
        [
            f"# Retrieval evaluation ({split})",
            heading,
            "## Variants",
            rpt.retrieval_table(summaries),
            f"## By question type ({final.label})",
            rpt.by_type_table(final),
            f"## Latency by stage ({final.label})",
            rpt.stage_latency_table(final),
        ]
    )
    json_path, md_path = rpt.write_results(
        settings.root / out, f"retrieval-{split}", summaries, markdown
    )
    console.print(heading)
    console.print(Text(rpt.retrieval_table(summaries)))
    console.print(f"\nWrote {escape(str(md_path))} and {escape(json_path.name)}")


@eval_app.command("calibrate")
@handled
def eval_calibrate(
    split: str = typer.Option("dev", "--split", help="Calibrate on dev so test stays untouched."),
    min_recall: float = typer.Option(
        0.95, min=0.5, max=1.0, help="Share of answerable questions that must pass."
    ),
) -> None:
    """Set the abstention threshold from labelled answerable and unanswerable questions."""
    from orbitdocs.evaluation.runner import calibrate_gate_from_rows, evaluate_retrieval

    settings = _settings()
    questions = load_golden(settings.golden_set, split)
    with console.status("Loading indexes and models..."):
        retriever = build_retriever(settings)
    cfg = retriever.config
    with console.status(f"Scoring {len(questions)} questions..."):
        summary = evaluate_retrieval(retriever, questions, cfg, label="calibration")
    signal = retriever.retrieve(questions[0].question, cfg).signal
    cal = calibrate_gate_from_rows(summary.rows, min_recall)
    save_gate(
        settings.gate_path,
        EvidenceGate(threshold=cal.threshold, signal=signal),
        {
            "split": split,
            "min_recall": min_recall,
            "auc": cal.auc,
            "recall_answerable": cal.recall_answerable,
            "rejection_unanswerable": cal.rejection_unanswerable,
            "n_answerable": summary.n_answerable,
            "n_unanswerable": summary.n_unanswerable,
        },
    )
    console.print(f"Signal: {escape(signal)}")
    console.print(f"Threshold: {cal.threshold:.4f}")
    console.print(
        f"Answerable questions kept: {cal.recall_answerable:.1%} ({summary.n_answerable} questions)"
    )
    console.print(
        "Unanswerable questions stopped before any API call: "
        f"{cal.rejection_unanswerable:.1%} ({summary.n_unanswerable} questions)"
    )
    console.print(f"Separation (AUC, 0.5 = chance, 1.0 = perfect): {cal.auc:.3f}")
    if summary.n_unanswerable < 8:
        console.print("[yellow]Few unanswerable questions: treat this threshold as rough.[/]")
    if cal.auc < 0.8:
        console.print(
            "[yellow]The score separates the two groups weakly, so the model's own refusal "
            "will do more of the work.[/]"
        )


def _price_for(settings: Settings, model: str) -> ModelPrice | None:
    return load_pricing(settings.pricing_path).get(model)


@eval_app.command("answers")
@handled
def eval_answers(
    split: str = typer.Option(
        "dev", "--split", help="dev while tuning; test for the final report."
    ),
    limit: int | None = typer.Option(
        None, "--limit", min=1, help="Only the first N questions (cheap trial run)."
    ),
    judge: bool = typer.Option(
        False, "--judge", help="Also grade a sample with a second model call per answer."
    ),
    judge_limit: int = typer.Option(15, "--judge-limit", min=1),
    out: Path = typer.Option(Path("eval/results"), "--out"),
    yes: bool = typer.Option(False, "--yes", "-y", help="Skip the cost confirmation."),
) -> None:
    """Answer the golden questions end to end and score correctness, citations and abstention."""
    from orbitdocs.evaluation.judge import LLMJudge
    from orbitdocs.evaluation.runner import evaluate_answers

    settings = _settings()
    questions = load_golden(settings.golden_set, split)[: limit or None]
    if not questions:
        raise DatasetError(f"No questions in split {split!r}.")

    n = len(questions)
    prompt_cap = n * (
        settings.max_context_chars // 4 + 700
    )  # context + instructions, characters / 4
    completion_cap = n * settings.llm_max_output_tokens
    price = _price_for(settings, settings.llm_model)
    bound = price.cost(TokenUsage(prompt_cap, completion_cap)) if price else None
    totals = UsageLedger(settings.usage_ledger).totals()
    model = escape(settings.llm_model or "(not set)")
    console.print(f"{n} questions on the {split} split with model {model}.")
    cost_text = _money(bound) if bound is not None else "cost unknown (no price in pricing.toml)"
    console.print(
        "Worst case, if nothing is cached and the gate stops nothing: "
        f"about {prompt_cap:,} prompt and {completion_cap:,} answer tokens, {cost_text}."
    )
    console.print(
        f"Already spent: {_money(totals.usd)} of ${settings.budget_max_usd:.2f}. "
        "Repeat runs are served from the local cache for free."
    )
    if not yes and not typer.confirm("Run it?", default=False):
        raise typer.Exit(0)

    with console.status("Loading indexes and models..."):
        service = build_service(settings)
    judge_obj = LLMJudge(build_llm(settings, settings.effective_judge_model)) if judge else None
    with console.status(f"Answering {n} questions..."):
        summary = evaluate_answers(
            service, questions, price=price, judge=judge_obj, judge_limit=judge_limit
        )

    dense = service.retriever.bundle.dense
    embedding_name = dense.model_name if dense else "none"
    markdown = "\n\n".join(
        [
            f"# Answer evaluation ({split}, {n} questions)",
            f"Answer model: {settings.llm_model}. Retrieval: {service.retriever.config.label()}. "
            f"Embeddings: {embedding_name}. "
            f"Abstention threshold: {service.gate.threshold}.",
            "## Results",
            rpt.answer_report(summary),
            "## Failures",
            rpt.failures_table(summary, questions),
        ]
    )
    json_path, md_path = rpt.write_results(
        settings.root / out, f"answers-{split}", summary, markdown
    )
    console.print(Text(rpt.answer_report(summary)))
    console.print(f"\nWrote {escape(str(md_path))} and {escape(json_path.name)}.")
    console.print("The .md file lists every failure with the question and the system's answer.")


if __name__ == "__main__":  # pragma: no cover
    app()
