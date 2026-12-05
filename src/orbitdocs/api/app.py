"""The FastAPI application: ``/ask``, ``/search``, ``/health``, page previews, highlights and the
web page."""

from __future__ import annotations

import threading
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

import pymupdf
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import FileResponse, Response

from orbitdocs.api.schemas import (
    AskRequest,
    AskResponse,
    DocumentInfo,
    HealthResponse,
    HighlightResponse,
    PageHighlightOut,
    SearchRequest,
    SearchResponse,
    ask_response,
    passage_out,
)
from orbitdocs.config import Settings
from orbitdocs.corpus.manifest import DocumentSpec, load_manifest
from orbitdocs.factory import build_service
from orbitdocs.generation.service import RAGService
from orbitdocs.highlight import locate
from orbitdocs.llm.base import LLMError
from orbitdocs.llm.budget import BudgetExceededError
from orbitdocs.retrieval.pipeline import mode_config

STATIC_DIR = Path(__file__).parent / "static"
PAGE_RENDER_WIDTH = 900


def create_app(service: RAGService | None = None, settings: Settings | None = None) -> FastAPI:
    """Application factory. Pass a ready ``service`` in tests; otherwise it is built at startup."""
    settings = settings or Settings()
    lock = threading.Lock()  # models are CPU-bound and not thread-safe: serve one request at a time
    pdf_lock = threading.Lock()  # MuPDF is not thread-safe either, but pages must not wait for /ask

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        app.state.service = service or build_service(settings, require_llm=False)
        app.state.chunks = {c.chunk_id: c for c in app.state.service.retriever.bundle.chunks}
        try:
            app.state.specs = {s.id: s for s in load_manifest(settings.corpus_manifest)}
        except Exception:  # the manifest is optional for serving; page previews just turn off
            app.state.specs = {}
        yield

    app = FastAPI(
        title="OrbitDocs",
        description="Ask questions about CubeSat documents; get answers cited to the page.",
        version="0.1.0",
        lifespan=lifespan,
    )

    def svc(request: Request) -> RAGService:
        return request.app.state.service  # type: ignore[no-any-return]

    @app.get("/health", response_model=HealthResponse, tags=["meta"])
    def health(request: Request) -> HealthResponse:
        s = svc(request)
        bundle = s.retriever.bundle
        docs: dict[str, DocumentInfo] = {}
        for chunk in bundle.chunks:
            info = docs.setdefault(
                chunk.doc_id, DocumentInfo(id=chunk.doc_id, title=chunk.doc_title, passages=0)
            )
            info.passages += 1
        return HealthResponse(
            status="ok",
            chunks=len(bundle.chunks),
            documents=sorted(docs.values(), key=lambda d: d.id),
            embedding_model=bundle.dense.model_name if bundle.dense else None,
            reranker=s.retriever.reranker.name if s.retriever.reranker else None,
            generator_model=s.llm.model if s.llm else None,
            gate_threshold=s.gate.threshold,
        )

    @app.post("/search", response_model=SearchResponse, tags=["retrieval"])
    def search(body: SearchRequest, request: Request) -> SearchResponse:
        s = svc(request)
        cfg = mode_config(s.retriever.config, body.mode, body.k, s.retriever.reranker is not None)
        if (cfg.use_dense and s.retriever.bundle.dense is None) or (
            body.mode == "hybrid_rerank" and s.retriever.reranker is None
        ):
            raise HTTPException(409, f"Mode {body.mode!r} is not available in this deployment.")
        with lock:
            result = s.search(body.query, cfg)
        return SearchResponse(
            query=body.query,
            mode=body.mode,
            passages=[passage_out(h) for h in result.hits],
            relevance=result.relevance,
            timings_ms=result.timings_ms,
        )

    @app.post("/ask", response_model=AskResponse, tags=["answers"])
    def ask(body: AskRequest, request: Request) -> AskResponse:
        s = svc(request)
        if s.llm is None:
            raise HTTPException(
                503, "No language model is configured, so only passage search is available."
            )
        try:
            with lock:
                answer = s.ask(body.question)
        except BudgetExceededError as exc:
            raise HTTPException(429, str(exc)) from exc
        except LLMError as exc:
            raise HTTPException(502, str(exc)) from exc
        return ask_response(answer)

    @app.get("/pages/{doc_id}/{page}.png", tags=["sources"])
    def page_image(doc_id: str, page: int, request: Request) -> Response:
        """Render one PDF page so a citation can be checked against the original."""
        specs: dict[str, DocumentSpec] = request.app.state.specs
        spec = specs.get(doc_id)
        if spec is None:
            raise HTTPException(404, "Unknown document.")
        pdf = spec.pdf_path(settings.raw_dir)
        if not pdf.exists():
            raise HTTPException(404, "The source PDF is not available on this server.")
        cache = settings.cache_dir / "pages" / f"{doc_id}-{page}.png"
        if not cache.exists():
            with pdf_lock, pymupdf.open(pdf) as doc:
                if not 1 <= page <= len(doc):
                    raise HTTPException(404, "No such page.")
                zoom = PAGE_RENDER_WIDTH / doc[page - 1].rect.width
                pixmap = doc[page - 1].get_pixmap(matrix=pymupdf.Matrix(zoom, zoom))
                cache.parent.mkdir(parents=True, exist_ok=True)
                pixmap.save(cache)
        return FileResponse(cache, media_type="image/png")

    @app.get("/highlights/{chunk_id}", response_model=HighlightResponse, tags=["sources"])
    def highlights(
        chunk_id: str,
        request: Request,
        claim: list[str] = Query(
            default=[],
            max_length=5,
            description="A sentence of the answer that cites this passage (repeatable).",
        ),
    ) -> HighlightResponse:
        """Where a retrieved passage sits on its PDF page(s), as boxes in page fractions.

        ``passage`` boxes cover the whole passage. ``focus`` boxes cover the clause that the
        given ``claim`` sentences rest on, so a reader can check a citation at a glance.
        """
        chunk = request.app.state.chunks.get(chunk_id)
        spec: DocumentSpec | None = request.app.state.specs.get(chunk.doc_id) if chunk else None
        if chunk is None or spec is None:
            raise HTTPException(404, "Unknown passage.")
        pdf = spec.pdf_path(settings.raw_dir)
        if not pdf.exists():
            raise HTTPException(404, "The source PDF is not available on this server.")
        with pdf_lock, pymupdf.open(pdf) as doc:
            found = locate(doc, chunk.text, chunk.pdf_pages, [c[:1000] for c in claim])
        return HighlightResponse(
            chunk_id=chunk.chunk_id,
            doc_id=chunk.doc_id,
            coverage=found.coverage,
            approximate=found.approximate,
            pages=[
                PageHighlightOut(page=p.page, passage=list(p.passage), focus=list(p.focus))
                for p in found.pages
            ],
        )

    @app.get("/", include_in_schema=False)
    def index() -> FileResponse:
        return FileResponse(STATIC_DIR / "index.html")

    return app
