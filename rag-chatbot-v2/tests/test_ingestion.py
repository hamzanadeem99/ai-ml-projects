from __future__ import annotations

import pytest

from enterprise_rag.chunking import chunk_corpus, chunk_document, split_section
from enterprise_rag.loaders import Document, Section, load_documents
from enterprise_rag.text import analyze, tokenize, word_count
from tests.conftest import DOCS_DIR

# ---- tokenisation ----------------------------------------------------------------------------


def test_tokenize_keeps_identifiers_whole_and_drops_stopwords():
    tokens = tokenize("What is Form EX-12 for the 99.95% SLA?")
    assert "ex-12" in tokens and "99.95" in tokens
    assert "what" not in tokens and "the" not in tokens


def test_stemming_matches_inflections():
    assert analyze("policies") == analyze("policy")


# ---- chunking --------------------------------------------------------------------------------


def test_split_section_respects_size_and_carries_overlap():
    paragraphs = [" ".join(f"w{p}_{i}" for i in range(30)) for p in range(10)]
    chunks = split_section("\n\n".join(paragraphs), max_words=100, overlap_words=30)
    assert len(chunks) > 1
    assert all(word_count(c) <= 100 for c in chunks)
    for earlier, later in zip(chunks, chunks[1:], strict=False):
        assert earlier.split("\n\n")[-1] == later.split("\n\n")[0]


def test_oversized_paragraph_is_split_without_losing_words():
    text = " ".join(f"word{i}" for i in range(500))
    chunks = split_section(text, max_words=100, overlap_words=10)
    assert all(word_count(c) <= 100 for c in chunks)
    assert sum(word_count(c) for c in chunks) >= 500


def test_chunks_never_cross_section_boundaries():
    doc = Document("d.md", "Title", ("all",), [Section("A", "alpha beta"), Section("B", "gamma delta")])
    chunks = chunk_document(doc)
    assert [(c.section, c.text) for c in chunks] == [("A", "alpha beta"), ("B", "gamma delta")]


def test_sample_corpus_chunks_are_stable_unique_and_bounded(settings):
    docs = load_documents(DOCS_DIR)
    first = chunk_corpus(docs, settings.chunk_words, settings.chunk_overlap_words)
    second = chunk_corpus(docs, settings.chunk_words, settings.chunk_overlap_words)
    assert [c.id for c in first] == [c.id for c in second]
    assert [c.content_hash for c in first] == [c.content_hash for c in second]
    assert len({c.id for c in first}) == len(first)
    assert all(word_count(c.text) <= settings.chunk_words for c in first)
    restricted = {c.doc_id for c in first if c.acl != ("all",)}
    assert restricted == {"compensation_bands_confidential.md"}


def test_index_text_carries_title_and_section():
    doc = Document("d.md", "Leave Policy", ("all",), [Section("Sick leave", "Ten days.")])
    [chunk] = chunk_document(doc)
    assert chunk.index_text() == "Leave Policy > Sick leave\nTen days."


# ---- loaders ---------------------------------------------------------------------------------


def test_markdown_front_matter_and_heading_paths(tmp_path):
    (tmp_path / "a.md").write_text(
        "---\ntitle: Policy\naccess: [hr, finance]\n---\n\n# Policy\n\nIntro text.\n\n## Leave\n\nText A.\n\n"
        "### Sick\n\nText B.\n\n## Pay\n\nText C.\n",
        encoding="utf-8",
    )
    [doc] = load_documents(tmp_path)
    assert doc.title == "Policy" and doc.acl == ("hr", "finance")
    assert [(s.heading_path, s.text) for s in doc.sections] == [
        ("", "Intro text."),
        ("Leave", "Text A."),
        ("Leave > Sick", "Text B."),
        ("Pay", "Text C."),
    ]


def test_headings_inside_code_fences_are_not_sections(tmp_path):
    (tmp_path / "c.md").write_text("# Doc\n\n## Real\n\n```\n# not a heading\n```\n", encoding="utf-8")
    [doc] = load_documents(tmp_path)
    assert [s.heading_path for s in doc.sections] == ["Real"]
    assert "# not a heading" in doc.sections[0].text


def test_documents_default_to_the_all_group(tmp_path):
    (tmp_path / "plain.md").write_text("# Plain\n\nbody", encoding="utf-8")
    assert load_documents(tmp_path)[0].acl == ("all",)


def test_sidecar_metadata_sets_title_and_access(tmp_path):
    (tmp_path / "n.txt").write_text("hello world", encoding="utf-8")
    (tmp_path / "n.txt.meta.yaml").write_text("title: Notes\naccess: [legal]\n", encoding="utf-8")
    [doc] = load_documents(tmp_path)
    assert (doc.title, doc.acl) == ("Notes", ("legal",))


def test_docx_headings_and_tables(tmp_path):
    import docx

    document = docx.Document()
    document.add_heading("Handbook", level=1)
    document.add_heading("Leave", level=2)
    document.add_paragraph("Twenty days.")
    table = document.add_table(rows=2, cols=2)
    for (row, col), value in {(0, 0): "Tenure", (0, 1): "Days", (1, 0): "5 years", (1, 1): "27"}.items():
        table.cell(row, col).text = value
    document.save(tmp_path / "handbook.docx")

    [doc] = load_documents(tmp_path)
    assert doc.sections[0].heading_path == "Leave"
    assert "Twenty days." in doc.sections[0].text and "5 years | 27" in doc.sections[0].text


def test_pdf_pages_become_sections_with_page_numbers(tmp_path):
    from reportlab.pdfgen import canvas

    pdf = canvas.Canvas(str(tmp_path / "manual.pdf"))
    pdf.drawString(72, 750, "First page about passwords.")
    pdf.showPage()
    pdf.drawString(72, 750, "Second page about devices.")
    pdf.save()

    [doc] = load_documents(tmp_path)
    assert [s.page for s in doc.sections] == [1, 2]
    assert "passwords" in doc.sections[0].text


def test_corrupt_files_are_skipped_not_fatal(tmp_path):
    (tmp_path / "bad.pdf").write_bytes(b"this is not a pdf")
    (tmp_path / "ok.md").write_text("# T\n\nhello", encoding="utf-8")
    assert [d.doc_id for d in load_documents(tmp_path)] == ["ok.md"]


def test_missing_directory_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_documents(tmp_path / "does-not-exist")
