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


def test_api_keys_line_in_a_dotenv_file_is_parsed(tmp_path, monkeypatch):
    monkeypatch.delenv("API_KEYS", raising=False)
    env = tmp_path / ".env"
    env.write_text('API_KEYS={"change-me-1": ["all"], "change-me-2": ["all", "hr-admin"]}\n', encoding="utf-8")
    assert Settings(_env_file=env).api_keys == {"change-me-1": ["all"], "change-me-2": ["all", "hr-admin"]}


def test_brand_colour_must_be_a_hex_triplet():
    assert Settings(_env_file=None, brand_color="#1E3A8A").brand_color == "#1E3A8A"
    for bad in ("red", "#fff", "#12345g", "0f766e", "#0f766e;color:red"):
        with pytest.raises(ValueError):
            Settings(_env_file=None, brand_color=bad)


def test_cors_origins_are_split_and_trimmed():
    settings = Settings(_env_file=None, cors_origins=" https://a.example , ,https://b.example ")
    assert settings.cors_origin_list == ["https://a.example", "https://b.example"]
    assert Settings(_env_file=None).cors_origin_list == []


def test_frame_ancestors_are_quoted_for_the_policy_header_and_cannot_inject_directives():
    assert Settings(_env_file=None).csp_frame_ancestors == "'none'"
    assert Settings(_env_file=None, frame_ancestors="self").csp_frame_ancestors == "'self'"
    assert Settings(_env_file=None, frame_ancestors="https://a.example, https://b.example").csp_frame_ancestors == (
        "https://a.example https://b.example"
    )
    for bad in ("none; script-src *", "self\r\nSet-Cookie: x=1"):
        with pytest.raises(ValueError):
            Settings(_env_file=None, frame_ancestors=bad)
