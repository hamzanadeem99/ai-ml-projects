"""Golden question set: one JSON object per line.

Fields: ``id``, ``question``, ``reference`` (the correct answer), ``source_docs`` (document ids
that contain the answer), ``answerable`` (false = the knowledge base must NOT answer),
``category`` and optionally ``groups`` (access groups the asker belongs to; default ``["all"]``).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class GoldenItem:
    id: str
    question: str
    reference: str
    source_docs: tuple[str, ...]
    answerable: bool
    category: str = "general"
    groups: tuple[str, ...] = ("all",)


def load_golden(path: Path) -> list[GoldenItem]:
    if not path.exists():
        raise FileNotFoundError(f"Golden set not found: {path}")
    items: list[GoldenItem] = []
    seen: set[str] = set()
    with path.open(encoding="utf-8") as handle:
        for number, line in enumerate(handle, start=1):
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            try:
                raw = json.loads(line)
                item = GoldenItem(
                    id=str(raw["id"]),
                    question=str(raw["question"]),
                    reference=str(raw["reference"]),
                    source_docs=tuple(raw.get("source_docs", [])),
                    answerable=bool(raw["answerable"]),
                    category=str(raw.get("category", "general")),
                    groups=tuple(raw.get("groups", ["all"])),
                )
            except (KeyError, json.JSONDecodeError) as exc:
                raise ValueError(f"{path}:{number}: invalid golden item ({exc!r})") from exc
            if item.id in seen:
                raise ValueError(f"{path}:{number}: duplicate id {item.id!r}")
            if item.answerable and not item.source_docs:
                raise ValueError(f"{path}:{number}: answerable item {item.id!r} needs source_docs")
            seen.add(item.id)
            items.append(item)
    return items
