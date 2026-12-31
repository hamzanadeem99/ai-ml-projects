"""Load source documents into a uniform structure.

Supported formats: Markdown, plain text, PDF (one section per page) and Word (.docx, with
headings and tables). Access control is declared per document:

* Markdown / text: YAML front matter, e.g. ``access: [all]`` or ``access: [hr-admin]``.
* Any format: an optional sidecar file ``<name>.<ext>.meta.yaml`` with ``title`` / ``access``.

A document without an ``access`` entry is visible to the ``all`` group.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

logger = logging.getLogger(__name__)

SUPPORTED_SUFFIXES = {".md", ".markdown", ".txt", ".pdf", ".docx"}
DEFAULT_ACL = ("all",)

_FRONT_MATTER = re.compile(r"\A---\s*\n(.*?)\n---\s*\n", re.DOTALL)
_HEADING = re.compile(r"^(#{1,6})\s+(.+?)\s*#*\s*$")


@dataclass
class Section:
    heading_path: str  # "Parent > Child", without the document title
    text: str
    page: int | None = None


@dataclass
class Document:
    doc_id: str
    title: str
    acl: tuple[str, ...]
    sections: list[Section]


def _front_matter(raw: str) -> tuple[dict[str, Any], str]:
    match = _FRONT_MATTER.match(raw)
    if not match:
        return {}, raw
    try:
        meta = yaml.safe_load(match.group(1)) or {}
    except yaml.YAMLError:
        meta = {}
    return (meta if isinstance(meta, dict) else {}), raw[match.end() :]


def _acl(meta: dict[str, Any]) -> tuple[str, ...]:
    access = meta.get("access", list(DEFAULT_ACL))
    if isinstance(access, str):
        access = [access]
    groups = tuple(str(g).strip() for g in access if str(g).strip())
    return groups or DEFAULT_ACL


def _sidecar(path: Path) -> dict[str, Any]:
    side = path.with_name(path.name + ".meta.yaml")
    if not side.exists():
        return {}
    data = yaml.safe_load(side.read_text(encoding="utf-8")) or {}
    return data if isinstance(data, dict) else {}


def _path(stack: list[tuple[int, str]], title: str) -> str:
    parts = [h for level, h in stack if not (level == 1 and h.strip().lower() == title.lower())]
    return " > ".join(parts)


def _load_markdown(path: Path) -> tuple[dict[str, Any], str, list[Section]]:
    meta, body = _front_matter(path.read_text(encoding="utf-8"))
    raw: list[tuple[list[tuple[int, str]], str]] = []
    stack: list[tuple[int, str]] = []
    buf: list[str] = []
    first_h1: str | None = None
    in_code = False

    def flush() -> None:
        text = "\n".join(buf).strip()
        if text:
            raw.append((list(stack), text))
        buf.clear()

    for line in body.splitlines():
        if line.lstrip().startswith("```"):
            in_code = not in_code
            buf.append(line)
            continue
        match = None if in_code else _HEADING.match(line)
        if match:
            flush()
            level, heading = len(match.group(1)), match.group(2).strip()
            while stack and stack[-1][0] >= level:
                stack.pop()
            stack.append((level, heading))
            if level == 1 and first_h1 is None:
                first_h1 = heading
        else:
            buf.append(line)
    flush()

    title = str(meta.get("title") or first_h1 or path.stem.replace("_", " ").title())
    return meta, title, [Section(_path(s, title), text) for s, text in raw]


def _load_text(path: Path) -> tuple[dict[str, Any], str, list[Section]]:
    meta, body = _front_matter(path.read_text(encoding="utf-8"))
    title = str(meta.get("title") or path.stem.replace("_", " ").title())
    return meta, title, [Section("", body.strip())] if body.strip() else []


def _load_pdf(path: Path) -> tuple[dict[str, Any], str, list[Section]]:
    from pypdf import PdfReader

    reader = PdfReader(str(path))
    sections = []
    for number, page in enumerate(reader.pages, start=1):
        text = (page.extract_text() or "").strip()
        if text:
            sections.append(Section("", text, page=number))
    info_title = reader.metadata.title if reader.metadata else None
    return {}, str(info_title or path.stem.replace("_", " ").title()), sections


def _load_docx(path: Path) -> tuple[dict[str, Any], str, list[Section]]:
    import docx
    from docx.table import Table
    from docx.text.paragraph import Paragraph

    document = docx.Document(str(path))
    raw: list[tuple[list[tuple[int, str]], str]] = []
    stack: list[tuple[int, str]] = []
    buf: list[str] = []
    doc_title: str | None = None

    def flush() -> None:
        text = "\n".join(buf).strip()
        if text:
            raw.append((list(stack), text))
        buf.clear()

    for child in document.element.body.iterchildren():
        tag = child.tag.rsplit("}", 1)[-1]
        if tag == "p":
            paragraph = Paragraph(child, document)
            text = paragraph.text.strip()
            if not text:
                continue
            style = paragraph.style.name if paragraph.style is not None else ""
            if style == "Title" and doc_title is None:
                doc_title = text
            elif style.startswith("Heading "):
                try:
                    level = int(style.split()[1])
                except (IndexError, ValueError):
                    level = 1
                flush()
                while stack and stack[-1][0] >= level:
                    stack.pop()
                stack.append((level, text))
            else:
                buf.append(text)
        elif tag == "tbl":
            table = Table(child, document)
            rows = [" | ".join(cell.text.strip() for cell in row.cells) for row in table.rows]
            buf.append("\n".join(rows))
    flush()

    title = doc_title or path.stem.replace("_", " ").title()
    return {}, title, [Section(_path(s, title), text) for s, text in raw]


_LOADERS = {
    ".md": _load_markdown,
    ".markdown": _load_markdown,
    ".txt": _load_text,
    ".pdf": _load_pdf,
    ".docx": _load_docx,
}


def load_documents(root: Path) -> list[Document]:
    """Load every supported file below ``root`` in a deterministic order."""
    if not root.exists():
        raise FileNotFoundError(f"Docs directory not found: {root}")
    documents: list[Document] = []
    for path in sorted(root.rglob("*")):
        if not path.is_file() or path.name.startswith(".") or path.name.endswith(".meta.yaml"):
            continue
        if path.suffix.lower() not in SUPPORTED_SUFFIXES:
            continue
        doc_id = path.relative_to(root).as_posix()
        try:
            meta, title, sections = _LOADERS[path.suffix.lower()](path)
            meta = {**meta, **_sidecar(path)}
        except Exception:  # one corrupt file must not block the whole ingestion run
            logger.exception("skipping unreadable document %s", doc_id)
            continue
        if not sections:
            logger.warning("no extractable text in %s; skipped", doc_id)
            continue
        documents.append(
            Document(doc_id=doc_id, title=str(meta.get("title") or title), acl=_acl(meta), sections=sections)
        )
    return documents
