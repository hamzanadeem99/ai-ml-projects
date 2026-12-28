from __future__ import annotations

import pytest

from enterprise_rag.config import Settings
from tests.conftest import ROOT


def test_env_example_loads_and_blank_values_mean_unset(tmp_path, monkeypatch):
    for key in ("ANTHROPIC_API_KEY", "OPENAI_API_KEY", "LLM_PROVIDER", "API_KEYS"):
        monkeypatch.delenv(key, raising=False)
    template = tmp_path / ".env"
    template.write_text(
        (ROOT / ".env.example").read_text(encoding="utf-8") + "\nABSTAIN_THRESHOLD=\n", encoding="utf-8"
    )
    settings = Settings(_env_file=template)
    assert settings.anthropic_api_key is None  # "ANTHROPIC_API_KEY=" must not become an empty key
    assert settings.abstain_threshold is None and settings.api_keys == {}
    assert settings.llm_provider == "anthropic" and settings.embedding_provider == "fastembed"


def test_api_keys_are_read_as_json(monkeypatch):
    monkeypatch.setenv("API_KEYS", '{"k-1": ["all"], "k-2": ["all", "hr-admin"]}')
    assert Settings(_env_file=None).api_keys == {"k-1": ["all"], "k-2": ["all", "hr-admin"]}


def test_threshold_defaults_depend_on_the_reranker():
    assert Settings(_env_file=None, reranker_provider="fastembed").effective_abstain_threshold == 0.05
    assert Settings(_env_file=None, reranker_provider="none").effective_abstain_threshold == 0.0
    assert Settings(_env_file=None, abstain_threshold=0.3).effective_abstain_threshold == 0.3


@pytest.mark.parametrize(
    "bad", [{"final_top_k": 0}, {"rerank_candidates": 2, "final_top_k": 5}, {"chunk_overlap_words": 500}]
)
def test_inconsistent_settings_are_rejected(bad):
    with pytest.raises(ValueError):
        Settings(_env_file=None, **bad)
