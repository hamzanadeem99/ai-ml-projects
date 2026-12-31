"""Plain data types shared by every stage of the pipeline."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass(frozen=True)
class Chunk:
    id: str  # "<doc_id>#<n>", stable while the document is unchanged
    doc_id: str  # path of the source file relative to the docs directory
    title: str
    section: str  # heading path, e.g. "Annual leave" (empty for unstructured text)
    page: int | None
    text: str
    acl: tuple[str, ...]  # groups allowed to see this chunk; "all" = every authenticated user
    content_hash: str  # hash of what gets embedded; lets re-ingestion reuse vectors

    def index_text(self) -> str:
        """The text that is indexed and embedded: the chunk prefixed with its title and section."""
        header = " > ".join(part for part in (self.title, self.section) if part)
        return f"{header}\n{self.text}" if header else self.text

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["acl"] = list(self.acl)
        return data

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Chunk:
        return cls(**{**data, "acl": tuple(data["acl"])})


@dataclass
class Hit:
    """A candidate chunk with the evidence that put it in the result list."""

    chunk: Chunk
    rrf_score: float = 0.0
    bm25_rank: int | None = None
    dense_rank: int | None = None
    bm25_score: float | None = None
    dense_score: float | None = None
    rerank_score: float | None = None  # raw cross-encoder score
    confidence: float | None = None  # 0-1 value used by the "I don't know" gate


@dataclass
class Citation:
    id: str  # the id the model used in the answer, e.g. "S2"
    chunk_id: str
    doc_id: str
    title: str
    section: str
    page: int | None
    snippet: str
    score: float | None


@dataclass
class Turn:
    role: str  # "user" or "assistant"
    content: str


@dataclass
class Answer:
    question: str
    answer: str
    answered: bool
    abstain_reason: str | None = None
    citations: list[Citation] = field(default_factory=list)
    contexts: list[str] = field(default_factory=list)  # exact texts the LLM was shown
    candidate_doc_ids: list[str] = field(default_factory=list)  # fused candidates, best first
    context_doc_ids: list[str] = field(default_factory=list)  # after reranking, best first
    confidence: float = 0.0
    debug: dict[str, Any] = field(default_factory=dict)
