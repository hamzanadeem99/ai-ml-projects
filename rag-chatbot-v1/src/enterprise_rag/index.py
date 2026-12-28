"""Persistent hybrid index.

Stores chunk metadata (``chunks.jsonl``), dense vectors (``vectors.npy``) and a small manifest
(``meta.json``). The BM25 index is rebuilt in memory on load, which takes milliseconds for
typical corpora and avoids version-coupled on-disk formats.

Search is brute force over a NumPy matrix, which is exact and fast up to a few hundred thousand
chunks. For larger corpora, implement the same three methods (``search_bm25``, ``search_dense``
and ``allowed_mask``) on top of Qdrant, pgvector or OpenSearch and leave the rest unchanged.

Re-ingestion is incremental: vectors are reused for every chunk whose content hash is unchanged.
"""

from __future__ import annotations

import io
import json
import os
import tempfile
from collections.abc import Collection, Sequence
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path

import bm25s
import numpy as np

from .embeddings import Embedder
from .schemas import Chunk
from .text import analyze

INDEX_VERSION = 1


@dataclass(frozen=True)
class IndexMeta:
    version: int
    embedder: str
    dim: int
    n_chunks: int
    created_at: str


@dataclass(frozen=True)
class BuildStats:
    total: int
    reused: int
    embedded: int


def _top_k(scores: np.ndarray, k: int, mask: np.ndarray | None) -> list[tuple[int, float]]:
    values = np.asarray(scores, dtype=np.float64).copy()
    if mask is not None:
        values[~mask] = -np.inf
    valid = int(np.isfinite(values).sum())
    k = min(k, valid)
    if k <= 0:
        return []
    top = np.argpartition(-values, k - 1)[:k]
    top = top[np.argsort(-values[top], kind="stable")]
    return [(int(i), float(values[i])) for i in top]


def _atomic_write(path: Path, payload: bytes) -> None:
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=path.name, suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(payload)
        os.replace(tmp, path)
    except BaseException:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise


class HybridIndex:
    def __init__(self, chunks: Sequence[Chunk], vectors: np.ndarray, meta: IndexMeta):
        if len(chunks) != vectors.shape[0]:
            raise ValueError("chunk count and vector count differ; the index is corrupt")
        self.chunks = list(chunks)
        self.vectors = vectors
        self.meta = meta
        self._masks: dict[frozenset[str], np.ndarray] = {}
        self._bm25 = bm25s.BM25()
        self._bm25.index([analyze(c.index_text()) or ["_"] for c in self.chunks], show_progress=False)

    # ---- construction ------------------------------------------------------------------------
    @classmethod
    def build(
        cls,
        chunks: Sequence[Chunk],
        embedder: Embedder,
        previous: HybridIndex | None = None,
        batch_size: int = 64,
    ) -> tuple[HybridIndex, BuildStats]:
        if not chunks:
            raise ValueError("no chunks to index; check the docs directory")
        cache: dict[str, np.ndarray] = {}
        if previous is not None and previous.meta.embedder == embedder.name:
            cache = {c.content_hash: previous.vectors[i] for i, c in enumerate(previous.chunks)}

        todo = [i for i, c in enumerate(chunks) if c.content_hash not in cache]
        fresh: dict[int, np.ndarray] = {}
        for start in range(0, len(todo), batch_size):
            batch_ids = todo[start : start + batch_size]
            vectors = embedder.embed_documents([chunks[i].index_text() for i in batch_ids])
            fresh.update(zip(batch_ids, vectors, strict=True))

        dim = next(iter(fresh.values())).shape[0] if fresh else next(iter(cache.values())).shape[0]
        matrix = np.zeros((len(chunks), dim), dtype=np.float32)
        for i, chunk in enumerate(chunks):
            matrix[i] = fresh[i] if i in fresh else cache[chunk.content_hash]

        meta = IndexMeta(
            version=INDEX_VERSION,
            embedder=embedder.name,
            dim=dim,
            n_chunks=len(chunks),
            created_at=datetime.now(UTC).isoformat(timespec="seconds"),
        )
        stats = BuildStats(total=len(chunks), reused=len(chunks) - len(todo), embedded=len(todo))
        return cls(chunks, matrix, meta), stats

    # ---- persistence -------------------------------------------------------------------------
    def save(self, directory: Path) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        lines = "\n".join(json.dumps(c.to_dict(), ensure_ascii=False) for c in self.chunks) + "\n"
        _atomic_write(directory / "chunks.jsonl", lines.encode("utf-8"))
        buffer = io.BytesIO()
        np.save(buffer, self.vectors.astype(np.float32), allow_pickle=False)
        _atomic_write(directory / "vectors.npy", buffer.getvalue())
        _atomic_write(directory / "meta.json", json.dumps(asdict(self.meta), indent=2).encode("utf-8"))

    @classmethod
    def exists(cls, directory: Path) -> bool:
        return all((directory / name).exists() for name in ("chunks.jsonl", "vectors.npy", "meta.json"))

    @classmethod
    def load(cls, directory: Path) -> HybridIndex:
        if not cls.exists(directory):
            raise FileNotFoundError(f"No index in {directory}. Run `rag ingest` first.")
        meta = IndexMeta(**json.loads((directory / "meta.json").read_text(encoding="utf-8")))
        if meta.version != INDEX_VERSION:
            raise ValueError(f"Index version {meta.version} is not supported; re-run `rag ingest --full`.")
        with (directory / "chunks.jsonl").open(encoding="utf-8") as handle:
            chunks = [Chunk.from_dict(json.loads(line)) for line in handle if line.strip()]
        vectors = np.load(directory / "vectors.npy", allow_pickle=False)
        return cls(chunks, vectors, meta)

    # ---- search ------------------------------------------------------------------------------
    def allowed_mask(self, groups: Collection[str]) -> np.ndarray:
        """Boolean mask of chunks visible to a principal with the given groups."""
        key = frozenset(groups)
        if key not in self._masks:
            self._masks[key] = np.fromiter(
                (bool(key.intersection(c.acl)) for c in self.chunks), dtype=bool, count=len(self.chunks)
            )
        return self._masks[key]

    def search_bm25(self, query: str, k: int, mask: np.ndarray | None = None) -> list[tuple[int, float]]:
        tokens = analyze(query)
        if not tokens:
            return []
        scores = np.asarray(self._bm25.get_scores(tokens))
        return [(i, s) for i, s in _top_k(scores, k, mask) if s > 0]

    def search_dense(self, query_vector: np.ndarray, k: int, mask: np.ndarray | None = None) -> list[tuple[int, float]]:
        return _top_k(self.vectors @ query_vector, k, mask)
