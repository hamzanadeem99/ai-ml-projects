"""The committed OpenAPI schema is the contract the TypeScript client is generated from. If a Pydantic model
or a route changes, this test fails until `rag export-openapi` and `npm run gen:api` have been run, so the
frontend and the backend can never silently disagree."""

from __future__ import annotations

import json

from enterprise_rag.api import create_app
from enterprise_rag.config import Settings
from tests.conftest import ROOT

SCHEMA = ROOT / "frontend" / "openapi" / "openapi.json"


def test_committed_openapi_schema_matches_the_code():
    current = create_app(settings=Settings.model_construct()).openapi()
    committed = json.loads(SCHEMA.read_text(encoding="utf-8"))
    assert committed == json.loads(json.dumps(current)), (
        "frontend/openapi/openapi.json is out of date. Run: uv run rag export-openapi && cd frontend && npm run gen:api"
    )


def test_response_fields_that_are_always_sent_are_required():
    schemas = json.loads(SCHEMA.read_text(encoding="utf-8"))["components"]["schemas"]
    for name in ("MessageOut", "TicketOut", "ApprovalEvent", "AnswerEvent", "DoneEvent", "TicketDraft"):
        properties, required = set(schemas[name]["properties"]), set(schemas[name]["required"])
        assert properties == required, (name, properties - required)  # no field is "maybe missing" for the UI


def test_every_stream_event_has_a_literal_type_the_client_can_switch_on():
    schemas = json.loads(SCHEMA.read_text(encoding="utf-8"))["components"]["schemas"]
    members = schemas["StreamEvent"]["oneOf"]
    types = {schemas[ref["$ref"].rsplit("/", 1)[1]]["properties"]["type"]["const"] for ref in members}
    assert types == {"status", "answer", "refusal", "tool_result", "need_info", "approval_required", "done", "error"}
