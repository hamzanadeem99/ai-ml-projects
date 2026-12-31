from __future__ import annotations

import json

import pytest

from enterprise_rag.cli import main
from enterprise_rag.evaluation.calibrate import choose_threshold
from enterprise_rag.evaluation.dataset import GoldenItem, load_golden
from enterprise_rag.evaluation.metrics import (
    Outcome,
    citation_precision,
    doc_recall,
    reciprocal_rank,
    summarize,
)
from enterprise_rag.evaluation.runner import check_thresholds, format_report, run_evaluation, save_report
from enterprise_rag.retrieval import HybridRetriever
from tests.conftest import DOCS_DIR, GOLDEN_PATH, ROOT
from tests.fakes import FakeLLM, cited, make_fake_judge

# ---- metrics ---------------------------------------------------------------------------------


def test_document_metrics():
    assert doc_recall(["a", "b"], {"a", "c"}) == 0.5
    assert reciprocal_rank(["x", "x", "a"], {"a"}) == 0.5  # duplicates do not push the rank down
    assert reciprocal_rank(["x"], {"a"}) == 0.0
    assert citation_precision(["a", "b", "a"], {"a"}) == 0.5
    assert citation_precision([], {"a"}) is None
    with pytest.raises(ValueError):
        doc_recall(["a"], set())


def item(id_, answerable=True, docs=("a.md",)):
    return GoldenItem(id_, "q?", "ref", tuple(docs), answerable)


def test_summary_separates_answerable_unanswerable_and_restricted_questions():
    outcomes = [
        Outcome(item("1"), True, ["a.md", "b.md"], ["a.md"], ["a.md"]),  # perfect
        Outcome(item("2"), False, ["b.md"], ["b.md"], []),  # false refusal, wrong docs
        Outcome(item("3", False, ()), False, ["b.md"], ["b.md"], []),  # correctly refused
        Outcome(item("4", False, ()), True, ["b.md"], ["b.md"], ["b.md"]),  # should have refused
        Outcome(item("5", False, ("secret.md",)), False, ["secret.md"], [], []),  # restricted doc leaked
    ]
    m = summarize(outcomes)
    assert m["answer_rate"] == 0.5 and m["false_refusal_rate"] == 0.5
    assert m["refusal_accuracy"] == pytest.approx(2 / 3)
    assert m["context_doc_hit"] == 0.5 and m["candidate_doc_recall"] == 0.5
    assert m["citation_hit_rate"] == 1.0
    assert m["acl_leak_rate"] == 1.0


def test_thresholds_apply_in_both_directions_and_skip_unmeasured_metrics():
    limits = {"min": {"faithfulness": 0.8, "mrr": 0.5}, "max": {"false_refusal_rate": 0.1}}
    metrics = {"faithfulness": 0.7, "mrr": 0.9, "false_refusal_rate": 0.2}
    failures = check_thresholds(metrics, limits, expected=set())
    assert len(failures) == 2 and any("faithfulness" in f for f in failures)
    assert check_thresholds({"mrr": 0.9}, limits, expected=set()) == []
    assert "not measured" in check_thresholds({}, limits, expected={"faithfulness"})[0]


# ---- threshold calibration -------------------------------------------------------------------


def test_calibration_finds_a_separating_threshold():
    threshold, stats = choose_threshold([0.8, 0.9, 0.95], [0.01, 0.02, 0.05])
    assert 0.05 < threshold <= 0.8 and not stats["overlap"]
    assert stats["answerable_accepted"] == 1.0 and stats["unanswerable_rejected"] == 1.0


def test_calibration_flags_overlapping_scores():
    _, stats = choose_threshold([0.2, 0.5, 0.9], [0.3, 0.6, 0.1])
    assert stats["overlap"] is True


def test_calibration_needs_both_kinds_of_questions():
    with pytest.raises(ValueError):
        choose_threshold([0.5], [])


# ---- the shipped golden set ------------------------------------------------------------------


def test_golden_set_is_well_formed_and_matches_the_sample_corpus():
    items = load_golden(GOLDEN_PATH)
    assert len(items) == 30 and len({i.id for i in items}) == 30
    assert sum(not i.answerable for i in items) == 5
    existing = {p.name for p in DOCS_DIR.glob("*.md")}
    assert all(set(i.source_docs) <= existing for i in items)
    assert all(i.reference.strip() for i in items)


def test_every_answerable_question_can_be_retrieved(index, embedder):
    retriever = HybridRetriever(index, embedder)
    missing = [
        i.id
        for i in load_golden(GOLDEN_PATH)
        if i.answerable
        and not set(i.source_docs) <= {h.chunk.doc_id for h in retriever.retrieve(i.question, i.groups, limit=20)}
    ]
    assert missing == []


@pytest.mark.parametrize(
    "lines, message",
    [
        (['{"id": "a", "question": "q", "reference": "r", "answerable": true}'], "needs source_docs"),
        (['{"id": "a", "question": "q", "reference": "r", "answerable": false}'] * 2, "duplicate id"),
        (["{not json"], "invalid golden item"),
    ],
)
def test_golden_loader_rejects_bad_files(tmp_path, lines, message):
    path = tmp_path / "g.jsonl"
    path.write_text("\n".join(lines), encoding="utf-8")
    with pytest.raises(ValueError, match=message):
        load_golden(path)


# ---- runner ----------------------------------------------------------------------------------


def test_full_evaluation_flow_with_an_offline_judge(settings, make_pipeline, tmp_path):
    pipeline = make_pipeline(FakeLLM(cited("Answer [S1].")))
    judge = make_fake_judge()
    report = run_evaluation(settings, GOLDEN_PATH, pipeline=pipeline, judge_llm=judge)

    assert report.mode == "full" and len(report.items) == 30
    assert report.metrics["ragas_samples"] == 25  # every answerable question was answered
    for name in ("faithfulness", "answer_relevancy", "context_precision", "context_recall"):
        assert report.metrics[name] is not None
    assert any("refusal_accuracy" in f for f in report.failures)  # the fake answers everything

    text = format_report(report)
    assert "Ragas (LLM judge, 25 answered questions)" in text and "Release gate: FAIL" in text
    saved = json.loads(save_report(report, tmp_path).read_text(encoding="utf-8"))
    assert saved["mode"] == "full" and len(saved["items"]) == 30


def test_ragas_metric_failures_are_isolated(settings, make_pipeline):
    pipeline = make_pipeline(FakeLLM(cited("Answer [S1].")))
    report = run_evaluation(
        settings, GOLDEN_PATH, pipeline=pipeline, judge_llm=make_fake_judge(fail_on="ContextRecallOutput"), limit=3
    )
    assert report.metrics["context_recall"] is None
    assert report.metrics["faithfulness"] is not None
    assert any("context_recall: not measured" in f for f in report.failures)


def test_retrieval_only_evaluation_passes_on_the_sample_corpus(settings, make_pipeline):
    report = run_evaluation(settings, GOLDEN_PATH, retrieval_only=True, pipeline=make_pipeline(None))
    assert report.failures == []
    assert report.metrics["acl_leak_rate"] == 0.0 and report.metrics["citation_hit_rate"] is None


# ---- command line ----------------------------------------------------------------------------


@pytest.fixture
def offline_env(monkeypatch, tmp_path):
    """CLI tests run from an empty directory, so a developer's real .env is never read."""
    monkeypatch.chdir(tmp_path)
    for key, value in {
        "EMBEDDING_PROVIDER": "hash",
        "RERANKER_PROVIDER": "none",
        "DOCS_DIR": str(ROOT / "data" / "docs"),
        "GOLDEN_PATH": str(ROOT / "data" / "eval" / "golden_set.jsonl"),
        "THRESHOLDS_PATH": str(ROOT / "data" / "eval" / "thresholds.json"),
        "INDEX_DIR": str(tmp_path / "index"),
        "REPORTS_DIR": str(tmp_path / "reports"),
    }.items():
        monkeypatch.setenv(key, value)
    for key in ("ANTHROPIC_API_KEY", "OPENAI_API_KEY", "LLM_PROVIDER"):
        monkeypatch.delenv(key, raising=False)


def test_cli_ingest_eval_and_calibrate(offline_env, tmp_path, capsys):
    assert main(["ingest"]) == 0
    assert "7 documents (1 with restricted access)" in capsys.readouterr().out
    assert main(["ingest"]) == 0
    assert "0 embedded" in capsys.readouterr().out  # the second run reuses every vector

    assert main(["eval", "--retrieval-only", "--gate"]) == 0
    assert "Release gate: PASS" in capsys.readouterr().out
    assert list((tmp_path / "reports").glob("eval_retrieval-only_*.json"))

    assert main(["calibrate"]) == 0
    assert "Suggested ABSTAIN_THRESHOLD=" in capsys.readouterr().out


def test_cli_explains_missing_configuration_instead_of_crashing(offline_env, capsys):
    assert main(["ingest"]) == 0
    capsys.readouterr()
    assert main(["ask", "How many leave days do I get?"]) == 2
    assert "ANTHROPIC_API_KEY" in capsys.readouterr().err


def test_cli_without_an_index_points_to_ingest(offline_env, capsys):
    assert main(["ask", "anything"]) == 2
    assert "rag ingest" in capsys.readouterr().err


def test_missing_ragas_fails_before_any_questions_are_asked(settings, monkeypatch):
    from enterprise_rag.config import ConfigError
    from enterprise_rag.evaluation import runner

    monkeypatch.setattr(runner, "find_spec", lambda name: None)
    exploding_pipeline = object()  # any use of it would raise AttributeError
    with pytest.raises(ConfigError, match="Ragas is not installed"):
        run_evaluation(settings, GOLDEN_PATH, pipeline=exploding_pipeline)


def test_modes_that_skip_ragas_do_not_need_it(settings, make_pipeline, monkeypatch):
    from enterprise_rag.evaluation import runner

    monkeypatch.setattr(runner, "find_spec", lambda name: None)
    retrieval = run_evaluation(settings, GOLDEN_PATH, pipeline=make_pipeline(None), retrieval_only=True)
    assert retrieval.mode == "retrieval-only"
    no_ragas = run_evaluation(
        settings, GOLDEN_PATH, pipeline=make_pipeline(FakeLLM(cited())), with_ragas=False, limit=3
    )
    assert no_ragas.mode == "no-ragas" and no_ragas.metrics.get("faithfulness") is None
