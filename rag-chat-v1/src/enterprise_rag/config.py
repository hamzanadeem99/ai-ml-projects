"""Central configuration.

Every field can be set through an environment variable with the same name (case-insensitive)
or through a ``.env`` file in the working directory. Nothing else in the code base reads the
environment, which keeps behaviour reproducible and easy to audit.
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

FALLBACK_MESSAGE = (
    "I couldn't find a reliable answer to that in the knowledge base, so I'd rather not guess. "
    "Try rephrasing the question, or contact the owner of the relevant document."
)

_DEFAULT_EMBEDDING_MODELS = {
    "fastembed": "BAAI/bge-small-en-v1.5",
    "openai": "text-embedding-3-small",
    "hash": "512",  # dimensionality of the offline test embedder
}


class ConfigError(RuntimeError):
    """Raised when required configuration (for example an API key) is missing or invalid."""


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env", env_file_encoding="utf-8", extra="ignore", env_ignore_empty=True
    )  # "KEY=" in .env means "not set"

    # ---- generation LLM (answering and query rewriting) -------------------------------------
    llm_provider: Literal["anthropic", "openai"] = "anthropic"
    anthropic_api_key: SecretStr | None = None
    anthropic_model: str = "claude-sonnet-5-5"
    openai_api_key: SecretStr | None = None
    openai_model: str = ""  # required when LLM_PROVIDER=openai
    openai_base_url: str | None = None  # Azure / vLLM / Ollama / any OpenAI-compatible gateway
    # None = provider default. Recent Claude models reject sampling parameters, so it is opt-in.
    llm_temperature: float | None = None
    llm_max_tokens: int = 1024
    llm_timeout_s: float = 60.0
    llm_max_retries: int = 4

    # ---- embeddings and reranking ------------------------------------------------------------
    embedding_provider: Literal["fastembed", "openai", "hash"] = "fastembed"
    embedding_model: str | None = None
    reranker_provider: Literal["fastembed", "none"] = "fastembed"
    reranker_model: str = "Xenova/ms-marco-MiniLM-L-6-v2"

    # ---- retrieval ---------------------------------------------------------------------------
    bm25_top_k: int = 30
    dense_top_k: int = 30
    rrf_k: int = 60
    bm25_weight: float = 1.0
    dense_weight: float = 1.0
    rerank_candidates: int = 20  # fused candidates handed to the reranker
    final_top_k: int = 5  # chunks given to the LLM
    # Confidence below which the system answers "I don't know" without calling the LLM.
    # None = built-in default for the active reranker. Calibrate with `rag calibrate`.
    abstain_threshold: float | None = None

    # ---- chunking ----------------------------------------------------------------------------
    chunk_words: int = 180
    chunk_overlap_words: int = 30

    # ---- paths -------------------------------------------------------------------------------
    docs_dir: Path = Path("data/docs")
    index_dir: Path = Path(".rag_index")
    golden_path: Path = Path("data/eval/golden_set.jsonl")
    thresholds_path: Path = Path("data/eval/thresholds.json")
    reports_dir: Path = Path("eval_reports")

    # ---- evaluation judge (Ragas). Defaults to the generation provider and model ---------------
    judge_model: str | None = None

    # ---- API service -------------------------------------------------------------------------
    # JSON object mapping API key -> groups, e.g. {"k-123": ["all", "hr-admin"]}.
    # Empty = open development mode (a warning is logged at startup).
    api_keys: dict[str, list[str]] = {}
    max_history_turns: int = 6
    log_level: str = "INFO"
    log_questions: bool = False  # keep user questions out of logs unless explicitly enabled

    @model_validator(mode="after")
    def _check_ranges(self) -> Settings:
        if self.final_top_k < 1 or self.rerank_candidates < self.final_top_k:
            raise ValueError("RERANK_CANDIDATES must be >= FINAL_TOP_K, and FINAL_TOP_K >= 1")
        if self.chunk_overlap_words >= self.chunk_words:
            raise ValueError("CHUNK_OVERLAP_WORDS must be smaller than CHUNK_WORDS")
        return self

    # ---- derived values ----------------------------------------------------------------------
    @property
    def llm_model(self) -> str:
        return self.anthropic_model if self.llm_provider == "anthropic" else self.openai_model

    @property
    def resolved_embedding_model(self) -> str:
        return self.embedding_model or _DEFAULT_EMBEDDING_MODELS[self.embedding_provider]

    @property
    def resolved_judge_model(self) -> str:
        return self.judge_model or self.llm_model

    @property
    def effective_abstain_threshold(self) -> float:
        """Reranker confidence is a 0-1 relevance probability; without a reranker the gate is off."""
        if self.abstain_threshold is not None:
            return self.abstain_threshold
        return 0.05 if self.reranker_provider != "none" else 0.0
