"""Static checks for the deployment files. Docker itself is not available in every environment (including
CI sandboxes), so these catch the mistakes that would only show up at build or start time."""

from __future__ import annotations

import importlib.resources
import re

import yaml

from enterprise_rag.config import Settings
from tests.conftest import ROOT

SETTING_NAMES = {name.upper() for name in Settings.model_fields}
DEPLOYMENT_ONLY = {
    "DOMAIN",
    "TAG",
    "RAG_AUTO_INGEST",
    "WEB_BACKEND_API_KEY",
    "JAEGER_VERSION",
}  # read by compose and the entrypoint, not by the app


def test_env_example_mentions_only_real_settings():
    text = (ROOT / ".env.example").read_text(encoding="utf-8")
    names = set(re.findall(r"^#?\s*([A-Z][A-Z0-9_]+)=", text, flags=re.MULTILINE))
    assert names, "no variables found"
    assert not (names - SETTING_NAMES - DEPLOYMENT_ONLY), names - SETTING_NAMES - DEPLOYMENT_ONLY


def test_every_documented_setting_has_a_home_in_the_env_example():
    text = (ROOT / ".env.example").read_text(encoding="utf-8")
    for name in (
        "APP_NAME",
        "BRAND_COLOR",
        "API_KEYS",
        "RATE_LIMIT_PER_MINUTE",
        "CORS_ORIGINS",
        "ENABLE_DOCS",
        "ENABLE_METRICS",
        "TRUST_PROXY_HEADERS",
        "FEEDBACK_FILE",
        "DOMAIN",
        "AGENT_ENABLED",
        "APPROVER_GROUPS",
        "FORBID_SELF_APPROVAL",
        "SUPPORT_API_URL",
        "TEAM_EMAILS",
        "TRACING_EXPORTER",
        "TRACE_INCLUDE_CONTENT",
        "LANGSMITH_TRACING",
        "LANGSMITH_ENDPOINT",
    ):
        assert name in text, name


def test_compose_file_is_consistent():
    compose = yaml.safe_load((ROOT / "compose.yaml").read_text(encoding="utf-8"))
    services = compose["services"]
    rag, web, caddy = services["rag"], services["web"], services["caddy"]
    assert rag["ports"] == ["127.0.0.1:8000:8000"] and web["ports"] == ["127.0.0.1:3000:3000"]  # never public
    assert caddy["profiles"] == ["https"] and caddy["depends_on"]["web"]["condition"] == "service_healthy"
    assert (
        web["depends_on"]["rag"]["condition"] == "service_healthy"
        and web["environment"]["BACKEND_URL"] == "http://rag:8000"
    )
    assert {name.upper() for name in rag["environment"]} <= SETTING_NAMES
    named = {v.split(":")[0] for s in services.values() for v in s.get("volumes", []) if not v.startswith(("./", "/"))}
    assert named <= set(compose["volumes"]) and "rag-agent" in named  # memory and audit trail are persisted
    assert all(service["restart"] == "unless-stopped" for service in services.values())


def test_optional_services_sit_behind_profiles_and_use_the_documented_ports():
    services = yaml.safe_load((ROOT / "compose.yaml").read_text(encoding="utf-8"))["services"]
    assert services["support-api"]["profiles"] == ["demo"] and services["jaeger"]["profiles"] == ["tracing"]
    assert (
        services["support-api"]["command"][:2] == ["rag", "mock-support"]
        and services["support-api"]["entrypoint"] == []
    )
    assert services["jaeger"]["ports"] == ["127.0.0.1:16686:16686"]
    assert services["jaeger"]["image"].startswith("jaegertracing/jaeger:")
    assert "SUPPORT_API_URL" in services["rag"]["environment"]  # defaults to the demo service


def test_the_frontend_image_is_non_root_and_serves_the_standalone_build():
    text = (ROOT / "frontend" / "Dockerfile").read_text(encoding="utf-8")
    assert (
        re.search(r"^USER web$", text, re.MULTILINE) and "HEALTHCHECK" in text and 'CMD ["node", "server.js"]' in text
    )
    assert ".next/standalone" in text and "npm ci" in text
    for line in text.splitlines():
        if line.startswith("COPY ") and "--from=" not in line:
            sources = [part for part in line.split() if not part.startswith("--")][1:-1]
            assert sources and all((ROOT / "frontend" / source).exists() for source in sources if source != ".")
    assert (ROOT / "frontend" / "public").is_dir() and (ROOT / "frontend" / "package-lock.json").is_file()


def test_dockerfile_is_hardened_and_every_copy_source_exists():
    text = (ROOT / "Dockerfile").read_text(encoding="utf-8")
    assert re.search(r"^USER app$", text, re.MULTILINE) and "HEALTHCHECK" in text
    assert "--frozen" in text and "--no-default-groups" in text and "--no-dev" not in text
    assert 'ENTRYPOINT ["/entrypoint.sh"]' in text and "rag" in text.split("CMD", 1)[1]
    for line in text.splitlines():
        if line.startswith("COPY ") and "--from=" not in line:
            sources = [part for part in line.split() if not part.startswith("--")][1:-1]
            assert sources and all((ROOT / source).exists() for source in sources), line


def test_entrypoint_is_portable_shell_with_unix_line_endings():
    data = (ROOT / "docker" / "entrypoint.sh").read_bytes()
    assert data.startswith(b"#!/bin/sh") and b"\r" not in data
    assert b"set -eu" in data and b'exec "$@"' in data and b"rag ingest" in data


def test_caddyfile_exposes_only_the_web_tier_and_never_compresses_the_event_stream():
    text = (ROOT / "deploy" / "Caddyfile").read_text(encoding="utf-8")
    assert "{$DOMAIN" in text and "reverse_proxy web:3000" in text
    assert "rag:8000" not in text  # the backend (metrics, docs) is not reachable from outside
    stream_block = text.split("handle @stream", 1)[1].split("handle {", 1)[0]
    assert "/api/chat/stream" in text and "flush_interval -1" in stream_block and "encode" not in stream_block


def test_web_assets_are_part_of_the_installed_package():
    web = importlib.resources.files("enterprise_rag") / "web"
    for relative in ("index.html", "static/chat.js", "static/chat.css"):
        assert (web / relative).is_file(), relative
