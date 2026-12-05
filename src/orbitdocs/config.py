"""Application settings, loaded from environment variables and an optional ``.env`` file.

Every knob that an experiment might want to vary lives here, so ablations and the optimisation
study change configuration, never code.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="ORBITDOCS_", env_file=".env", extra="ignore", frozen=False
    )

    # --- Locations (relative paths are resolved against ``root``) ---
    root: Path = Field(default_factory=Path.cwd)
    corpus_manifest: Path = Path("config/corpus.toml")
    raw_dir: Path = Path("data/raw")
    processed_dir: Path = Path("data/processed")
    index_dir: Path = Path("data/index")
    cache_dir: Path = Path(".cache")
    golden_set: Path = Path("eval/golden.jsonl")

    # --- Chunking ---
    chunk_max_chars: int = Field(default=1800, ge=200)
    chunk_min_chars: int = Field(default=450, ge=50)
    chunk_overlap_chars: int = Field(default=150, ge=0)

    # --- Local models ---
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    reranker_model: str = "BAAI/bge-reranker-base"
    embedding_batch_size: int = 32
    rerank_batch_size: int = 16
    rerank_max_length: int = Field(default=512, ge=64)  # tokens per (question, passage) pair

    # --- Retrieval ---
    k_bm25: int = Field(default=40, ge=1)
    k_dense: int = Field(default=40, ge=1)
    rrf_k: int = Field(default=60, ge=1)
    rerank_depth: int = Field(default=25, ge=1)
    k_context: int = Field(default=5, ge=1)
    max_context_chars: int = Field(default=9000, ge=1000)

    # --- LLM ---
    openai_api_key: SecretStr | None = Field(default=None, validation_alias="OPENAI_API_KEY")
    openai_base_url: str | None = Field(default=None, validation_alias="OPENAI_BASE_URL")
    llm_model: str = ""
    judge_model: str = ""
    llm_max_output_tokens: int = Field(default=600, ge=16)
    llm_temperature: float | None = None
    llm_extra_params: dict[str, Any] = Field(default_factory=dict)

    # --- Spending guard rails (cumulative, persisted in the usage ledger) ---
    budget_max_usd: float = Field(default=2.0, ge=0)
    budget_max_tokens: int = Field(default=3_000_000, ge=0)

    def model_post_init(self, __context: Any) -> None:
        self.root = self.root.resolve()
        for name in (
            "corpus_manifest",
            "raw_dir",
            "processed_dir",
            "index_dir",
            "cache_dir",
            "golden_set",
        ):
            path: Path = getattr(self, name)
            if not path.is_absolute():
                setattr(self, name, self.root / path)

    @property
    def chunks_path(self) -> Path:
        return self.processed_dir / "chunks.jsonl"

    @property
    def llm_cache_dir(self) -> Path:
        return self.cache_dir / "llm"

    @property
    def usage_ledger(self) -> Path:
        return self.cache_dir / "usage.jsonl"

    @property
    def gate_path(self) -> Path:
        return self.index_dir / "gate.json"

    @property
    def pricing_path(self) -> Path:
        return self.root / "config" / "pricing.toml"

    @property
    def effective_judge_model(self) -> str:
        return self.judge_model or self.llm_model
