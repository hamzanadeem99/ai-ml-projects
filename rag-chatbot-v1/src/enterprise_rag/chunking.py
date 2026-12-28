"""Heading-aware chunking.

Each document section is split on paragraph boundaries into windows of at most ``max_words``
words, with ``overlap_words`` words of trailing context carried into the next window. Chunks
never cross a section boundary, so every chunk keeps an accurate title/section label for
citations. Word counts are a deliberate stand-in for tokens (about 0.75 words per token), which
keeps the package free of tokenizer dependencies.
"""

from __future__ import annotations

import hashlib
import re

from .loaders import Document
from .schemas import Chunk
from .text import word_count

_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+|\n")
_PARAGRAPH_SPLIT = re.compile(r"\n\s*\n")


def _split_oversized(paragraph: str, max_words: int) -> list[str]:
    pieces = [p.strip() for p in _SENTENCE_SPLIT.split(paragraph) if p and p.strip()]
    out: list[str] = []
    for piece in pieces:
        words = piece.split()
        if len(words) <= max_words:
            out.append(piece)
        else:  # no sentence boundary to use: fall back to fixed word windows
            out.extend(" ".join(words[i : i + max_words]) for i in range(0, len(words), max_words))
    return out


def _units(text: str, max_words: int) -> list[str]:
    units: list[str] = []
    for paragraph in _PARAGRAPH_SPLIT.split(text.strip()):
        paragraph = paragraph.strip()
        if not paragraph:
            continue
        if word_count(paragraph) <= max_words:
            units.append(paragraph)
        else:
            units.extend(_split_oversized(paragraph, max_words))
    return units


def split_section(text: str, max_words: int, overlap_words: int) -> list[str]:
    """Pack paragraphs into overlapping windows of at most ``max_words`` words."""
    chunks: list[str] = []
    current: list[str] = []
    current_words = 0
    for unit in _units(text, max_words):
        words = word_count(unit)
        if current and current_words + words > max_words:
            chunks.append("\n\n".join(current))
            carry: list[str] = []
            carried = 0
            for previous in reversed(current):
                previous_words = word_count(previous)
                if carried + previous_words > overlap_words:
                    break
                carry.insert(0, previous)
                carried += previous_words
            if carried + words > max_words:
                carry, carried = [], 0
            current, current_words = carry, carried
        current.append(unit)
        current_words += words
    if current:
        chunks.append("\n\n".join(current))
    return chunks


def chunk_document(doc: Document, max_words: int = 180, overlap_words: int = 30) -> list[Chunk]:
    chunks: list[Chunk] = []
    for section in doc.sections:
        for piece in split_section(section.text, max_words, overlap_words):
            number = len(chunks) + 1
            fingerprint = f"{doc.title}\n{section.heading_path}\n{piece}"
            chunks.append(
                Chunk(
                    id=f"{doc.doc_id}#{number:03d}",
                    doc_id=doc.doc_id,
                    title=doc.title,
                    section=section.heading_path,
                    page=section.page,
                    text=piece,
                    acl=doc.acl,
                    content_hash=hashlib.sha256(fingerprint.encode("utf-8")).hexdigest()[:24],
                )
            )
    return chunks


def chunk_corpus(docs: list[Document], max_words: int = 180, overlap_words: int = 30) -> list[Chunk]:
    return [c for doc in docs for c in chunk_document(doc, max_words, overlap_words)]
