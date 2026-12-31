# Enterprise RAG

> Version 0.3.0 adds a LangGraph support agent, a Next.js interface and tracing. The original RAG service is unchanged underneath.

A retrieval-augmented chatbot built the way production knowledge assistants are built: **hybrid search**,
**cross-encoder reranking**, **verified citations**, a layered **"I don't know"** policy, **document-level
access control**, and an **evaluation harness** (Ragas plus deterministic metrics) with release thresholds.

It ships with a small *fictional* company knowledge base (Kestrel Analytics: leave, expenses, IT security,
remote work, onboarding, a product FAQ, and one confidential document) and a 30-question golden set, so every
behaviour described here can be reproduced in minutes. Replace both with your own content for real use.

Since v0.2 it is also a deployable product: a built-in white-label chat page, rate limiting, CORS, feedback, Prometheus
metrics, a hardened Docker image with one-command HTTPS, and a deployment guide (`DEPLOYMENT.md`).

## v0.3.0: Customer Support Triage & Action Agent

One LangGraph workflow on top of the RAG pipeline. Every message is triaged, and anything that would change a business system waits for a human.

```mermaid
flowchart TD
    U([User message]) --> R{Router}
    R -->|policy_question| RAG[RAG node: hybrid search, reranker, abstention gate, S1 citations]
    R -->|needs_ticket_escalation| C[Collect details]
    R -->|out_of_scope| F[Fallback: fixed refusal, no generation]
    RAG -->|answered| E1([Answer with sources])
    RAG -->|abstained| D
    C -->|missing| A[/Ask the user - interrupt/] --> C
    C -->|read-only| L[Look up order or ticket] --> E2([Result])
    C -->|writes| D[Draft ticket / email as validated JSON]
    D --> H[/Human approves or rejects - interrupt/]
    H -->|approve| X[Execute with idempotency keys] --> E3([Result])
    H -->|reject| K[Cancel] --> E4([Nothing sent])
```

**Why it is built this way**

- The model proposes, code validates, a human approves, and only then a write tool runs. The model never calls a write tool itself.
- Every value passes a Pydantic model (`agent/models.py`) before it can reach a business system. A refund above what was paid, an unknown order, or a leave date in the past is stopped before anyone is asked to approve.
- A pending approval is saved in SQLite (the LangGraph checkpointer). It survives a restart, and a request can be decided once: the first decision wins, so two people cannot both approve.
- Refusals, results and approval summaries are templates and API data, not generated text, so they cannot hallucinate.
- Document permissions still apply: the RAG node reads only the groups of the signed-in user.
- Every draft, decision and execution is in an append-only audit trail (`GET /tickets/{id}`).

**Run it locally (three terminals, PowerShell)**

```powershell
uv sync
uv run rag ingest
uv run rag mock-support          # terminal 1: stand-in order / ticket / HR system on :9000
uv run rag serve                 # terminal 2: API on :8000
cd frontend; npm install; npm run dev    # terminal 3: UI on http://localhost:3000
```

With no `API_KEYS` the API is open and everyone may approve (development only). For a realistic demo set, in `.env`:
`API_KEYS={"alice": ["all"], "boss": ["all", "approver"]}`, `APPROVER_GROUPS=approver`, `FORBID_SELF_APPROVAL=true`; the page asks for the key.

Messages to try: `How many days of annual leave do I get?` (answer with sources), `Request leave for 4 days` (asks for the date, then drafts), `Please refund $100.00 for ORD-1042 because the invoice was wrong` (draft with the order and the refund policy), `Escalate ATL-4031 to IT`, `What is the status of order ORD-1042?`, `Write me a poem` (refused), `What is the policy on stock options?` (no answer, offers an escalation).

**API (typed; the TypeScript client is generated from it)**

| Endpoint | Purpose |
|---|---|
| `POST /chat/stream` | One turn as Server-Sent Events: `status`, `answer`, `refusal`, `tool_result`, `need_info`, `approval_required`, `done`, `error` |
| `POST /actions/approve` | Approve or reject a drafted action; resumes the paused workflow |
| `GET /threads/{id}` | Restore a conversation (the agent's memory) |
| `GET /tickets?scope=mine\|pending`, `GET /tickets/{id}` | Requests and their audit trail |
| `GET /me` | Who you are and whether you can approve |

`uv run rag export-openapi` writes `frontend/openapi/openapi.json`; `npm run gen:api` turns it into `src/lib/api-types.ts`. Two checks keep them honest: `pytest` fails if the committed schema is stale, and `npm run check:api` fails if the types are.

**Tracing**: OpenTelemetry spans for the request, every graph node, retrieval, each model call (token usage, no prompt text) and each support-API call, in one trace. `TRACING_EXPORTER=otlp` with `docker compose --profile tracing up` and open http://127.0.0.1:16686. LangSmith is optional: set `LANGSMITH_TRACING=true`, `LANGSMITH_API_KEY`, and `LANGSMITH_ENDPOINT=https://eu.api.smith.langchain.com` for an EU workspace. Prompts and answers stay out of traces unless `TRACE_INCLUDE_CONTENT=true`.

**Measure before you promise**: `uv run rag eval-router` runs the triage step on `data/eval/router_set.jsonl` (34 labelled messages, including prompt-injection attempts) with your real model and prints accuracy per route. Add the client's own phrasing to that file.

**Add an action for a client**: a `*Fields` model in `agent/models.py`, an `ActionSpec` in `agent/actions.py` (questions, risk, whether it writes), and a tool in `agent/tools.py`. The graph does not change.

**Tests**: `uv run pytest -q` (Python) and `cd frontend; npm run typecheck; npm test` (46 UI tests). What they cannot show: a live model call, a real browser, Docker, Caddy HTTPS and the GitHub workflow were not run in the build environment. Read `DEPLOYMENT.md` section 7 before a client demo.

## How a question is answered

```
question ─▶ rewrite with chat history (follow-ups only)
         ─▶ hybrid retrieval: BM25 keyword search + dense vector search, fused with RRF, ACL-filtered
         ─▶ cross-encoder rerank ─▶ confidence gate ──(too low)──────────────▶ "I don't know"  (no LLM call)
         ─▶ grounded generation, JSON-schema output ─(model says insufficient)▶ "I don't know"
         ─▶ citation verification ───────────(no valid citation)─────────────▶ "I don't know"
         ─▶ answer with verified [S#] citations
```

A wrong answer has to get past three independent checks. Provider outages and bad credentials are *not*
reported as "I don't know": the API returns 503 and the CLI prints what to fix.

## Quickstart

Requires Python 3.11+ and [uv](https://docs.astral.sh/uv/).

```bash
git init && git switch -c feat/rag-core      # keep your default branch for the README if you prefer
uv sync                                      # creates .venv from uv.lock
cp .env.example .env                         # then set ANTHROPIC_API_KEY (or switch to OpenAI, see below)
uv run rag ingest                            # first run downloads two small local models (about 150 MB)
uv run rag chat
```

Things to try:

```bash
uv run rag ask "How many days of annual leave does a full-time employee get?"
uv run rag ask "What does error ATL-4031 mean?"                        # exact identifiers: keyword search at work
uv run rag ask "Do I need a doctor's note after four days off sick?"   # wording differs from the policy: dense search
uv run rag ask "What is the base salary band for an L4 engineer?"      # restricted document: "I don't know"
uv run rag ask "What is the base salary band for an L4 engineer?" --group all --group hr-admin   # allowed
uv run rag ask "How many paid days off do I get when I move house?" --debug   # see why it declined
uv run rag serve                                                       # API + Swagger UI at http://127.0.0.1:8000/docs
```

**OpenAI instead of Claude:** set `LLM_PROVIDER=openai`, `OPENAI_API_KEY` and `OPENAI_MODEL` (required; use a chat
model you have access to). `OPENAI_BASE_URL` points at Azure, vLLM, Ollama or any OpenAI-compatible gateway.
Embeddings and reranking run locally by default, so Claude-only setups need no extra key.

## Run it in VS Code

The repo includes a `.vscode/` folder; open the project folder and accept the recommended extensions.

1. Install Python 3.11+, [uv](https://docs.astral.sh/uv/) and VS Code with the Python extension.
2. In the integrated terminal (Ctrl+`): `uv sync`, copy `.env.example` to `.env` and add your API key, then `uv run rag ingest`.
3. Select the interpreter: Ctrl+Shift+P, "Python: Select Interpreter", choose `.venv`.
4. **Run and debug (F5):** chat, ask one question, API server, evaluation (retrieval only or full) and "Pytest: current
   file". Put breakpoints in `pipeline.py` to step through retrieve, rerank, gate, generate and verify.
5. **Tasks** (Ctrl+Shift+P, "Tasks: Run Task"): install, ingest, calibrate, evaluate, run server, tests, lint.
6. **Tests:** the Testing panel discovers everything under `tests/`.
7. **API use cases:** install the REST Client extension, add `API_KEYS={...}` to `.env` (see the top of
   `requests.http`), start the server and click *Send Request* on each block. Ten checks cover keyword search,
   paraphrase, multi-document answers, follow-ups, out-of-scope questions, access control, prompt injection and auth.

Full Visual Studio (the Windows IDE) can open the same folder and run the same `uv` commands in its terminal; the
debug, task and test setup above is for VS Code.

## Use your own documents

1. Put files in `data/docs/` (Markdown, text, PDF, Word). Headings become citation labels; PDFs are split per page.
2. Restrict a document with front matter (`access: [hr-admin]`) or a sidecar file `report.pdf.meta.yaml`.
   No `access` entry means visible to the `all` group.
3. `uv run rag ingest`. It is incremental: unchanged chunks reuse their stored vectors.
4. Replace `data/eval/golden_set.jsonl` with 30+ questions about *your* documents (format below), then run the
   evaluation steps. The sample questions only make sense for the sample corpus.

## What each stage does, and why

**Hybrid retrieval.** BM25 catches exact terms (error codes, form numbers, names); dense vectors catch paraphrases
("doctor's note" vs "medical certificate"). Reciprocal Rank Fusion combines the two rankings
(`score = Σ weight / (60 + rank)`), which needs no score normalisation. Chunks keep their title and section as a
prefix, so "Carry-over" is indexed as *Leave Policy > Carry-over*.

**Reranking.** Retrieval is tuned for recall (top 20 candidates); a cross-encoder reads query and chunk together
and keeps the best 5. Its raw score becomes a 0-1 confidence used by the gate.

**Citations.** Sources are numbered `S1..S5` in the prompt; the model must cite them inline. Every citation is
checked against what was actually retrieved, invalid ids are stripped, and an answer with no valid citation is
rejected. The API returns document, section, page and a snippet for each citation.

**"I don't know".** Three layers: (1) the confidence gate refuses before any LLM call when the best chunk is
below `ABSTAIN_THRESHOLD`; (2) the model reports `answerable: false` when the sources are insufficient;
(3) an answer without a valid citation is discarded. **Calibrate layer 1 on your corpus** with `uv run rag calibrate`
before trusting it; the built-in default of 0.05 is only a starting point.

**Access control.** Each chunk carries the groups allowed to read it. Restricted chunks are filtered *before*
ranking, so they can never reach the prompt, a citation or a log line. In the API, groups come from the server-side
`API_KEYS` table, never from the request body.

**Conversation.** Follow-up questions ("and for contractors?") are rewritten into standalone search queries using the
last few turns.

## Evaluation

```bash
uv run rag eval --retrieval-only    # no LLM calls: retrieval, confidence gate, access control
uv run rag calibrate                # suggests ABSTAIN_THRESHOLD from the golden set
uv run rag eval                     # full run: generation + Ragas
uv run rag eval --gate              # exit status 1 if a threshold in data/eval/thresholds.json fails (CI)
```

Golden set format (one JSON object per line): `id`, `question`, `reference`, `source_docs`, `answerable`,
`category`, and optionally `groups`. Include questions the knowledge base **cannot** answer (`answerable: false`)
and questions a given user **must not** be able to answer (restricted documents).

| Metric | What it tells you | Source |
|---|---|---|
| `candidate_doc_recall` | expected documents are among the fused top candidates (retrieval recall) | deterministic |
| `context_doc_hit` / `context_doc_recall` / `mrr` | the right documents survive reranking and rank first | deterministic |
| `answer_rate` / `false_refusal_rate` | answerable questions actually get answered | deterministic |
| `refusal_accuracy` | unanswerable and restricted questions get "I don't know" | deterministic |
| `citation_hit_rate` / `citation_precision` | answers cite the expected documents | deterministic |
| `acl_leak_rate` | restricted documents surfaced to someone without access (must be 0) | deterministic |
| `faithfulness` | every claim is supported by the retrieved context (hallucination check) | Ragas, LLM judge |
| `answer_relevancy` | the answer addresses the question | Ragas, LLM judge |
| `context_precision` | relevant chunks are ranked above irrelevant ones | Ragas, LLM judge |
| `context_recall` | the retrieved context contains what the reference answer needs | Ragas, LLM judge |

Ragas scores cover answerable questions that were answered; refusals are measured by the deterministic metrics.
The judge defaults to your generation model (`JUDGE_MODEL` overrides it). Keep the judge fixed between runs and
expect a few hundredths of run-to-run noise. The thresholds in `data/eval/thresholds.json` are starting values.

**Show the improvement, not just the final number.** Run the same golden set while adding one capability at a time:

```bash
RERANKER_PROVIDER=none uv run rag eval --no-ragas     # hybrid retrieval, no reranking
DENSE_WEIGHT=0 uv run rag eval --retrieval-only       # approximately keyword-only
BM25_WEIGHT=0  uv run rag eval --retrieval-only       # approximately dense-only
uv run rag eval                                       # everything on
```

On Windows PowerShell, set a variable with `$env:RERANKER_PROVIDER = "none"` before the command (and clear it with
`Remove-Item Env:RERANKER_PROVIDER`).

Each run is saved as JSON in `eval_reports/` with the configuration that produced it. A table of
before/after `faithfulness`, `context_recall` and `refusal_accuracy` is what makes a RAG demo credible.

## Chat page and Docker

`uv run rag serve` serves a ready-made chat page at http://127.0.0.1:8000/. It shows answers with numbered footnotes
that open the exact source passage, a calm "not found in the documents" notice instead of an error when the bot
declines, thumbs-up/down feedback, and an access-key prompt when `API_KEYS` is set. Make it the client's own with
`APP_NAME`, `WELCOME_MESSAGE` and `BRAND_COLOR`. The page loads no external fonts or scripts, so a strict
Content-Security-Policy applies; set `FRAME_ANCESTORS` to let the client embed it in an iframe.

```bash
cp .env.example .env            # Windows PowerShell: copy .env.example .env
docker compose up --build       # http://127.0.0.1:8000
docker compose --profile https up -d --build    # on a server: HTTPS with automatic certificates (set DOMAIN)
```

`DEPLOYMENT.md` covers the server setup, operations, backups, rollback and a go-live checklist.

## HTTP API

```bash
API_KEYS='{"change-me-1": ["all"], "change-me-2": ["all", "hr-admin"]}' uv run rag serve

curl -s localhost:8000/v1/chat -H 'X-API-Key: change-me-1' -H 'content-type: application/json' \
  -d '{"question": "Who must approve a $1,800 expense?", "history": []}'
```

The response has `answer`, `answered`, `abstain_reason`, `citations[]` (`id`, `doc_id`, `title`, `section`, `page`,
`snippet`, `score`), `request_id` and `latency_ms`. Send `X-Request-ID` to correlate logs. Logs are JSON lines;
question text is excluded unless `LOG_QUESTIONS=true`. With `API_KEYS` empty the API runs unauthenticated and logs a
warning (development only).

| Endpoint | Purpose |
|---|---|
| `GET /` | the chat page |
| `POST /v1/chat` | ask a question; 401 without a valid key, 429 with `Retry-After` when the rate limit is hit, 503 when the model provider is down |
| `POST /v1/feedback` | `{request_id, rating: up or down, comment?}`; appended to `feedback/feedback.jsonl`; question and answer text are stored only if `LOG_QUESTIONS=true` |
| `GET /healthz` | version, chunk count, when the index was built |
| `GET /metrics` | Prometheus metrics, only when `ENABLE_METRICS=true` (Caddy hides it from the internet) |
| `GET /docs` | interactive API docs; switch off with `ENABLE_DOCS=false` in production |

## Monitoring checklist

Every request logs one JSON line (`rag.request`) with `answered`, `abstain_reason`, `confidence`, `docs`,
`latency_ms`, `timings` (rewrite, retrieve, generate), `prompt_version` and, in the API, `request_id`.
With `ENABLE_METRICS=true` the same signals are available at `/metrics` for Prometheus.

| Signal | Where to read it | What to watch for |
|---|---|---|
| Answered vs refused, and the mix of `abstain_reason` | request logs | a rising `low_confidence` share means missing documents or a mis-set threshold; `no_valid_citation` or `invalid_llm_output` points at the prompt or model |
| Retrieval confidence | request logs (`confidence`) | the median sliding down after a document, model or prompt change |
| Latency p50 / p95, retrieve vs generate | request logs (`latency_ms`, `timings`) | generation dominates normally; slow retrieval means index size |
| 503 and 401 rates | API responses | 503 = provider outage or bad key; 401 spikes = misconfigured clients or probing |
| Answer quality on the golden set | `rag eval --gate`, `eval_reports/` | faithfulness, context recall, `false_refusal_rate` trends |
| Access control | `acl_leak_rate` in every eval | must stay 0 after any document or permission change |
| Index freshness | `created_at` in `.rag_index/meta.json` | documents edited but not re-ingested |
| Content gaps | refused questions (needs `LOG_QUESTIONS=true`) or user feedback | recurring refusals are documents nobody has written |
| LLM spend | your provider's usage dashboard | not tracked in this code |
| User feedback | `feedback/feedback.jsonl`, `rag_feedback_total` | the share of thumbs-down, and the comments behind them: the best real-world quality signal |

Rhythm: run `rag eval --gate` on every release and after document batches; review refusal reasons and top
refused questions weekly; after any permission change, run the eval and check `acl_leak_rate`.

## Configuration

Every setting is an environment variable or a line in `.env` (see `.env.example`).

| Variable | Default | Purpose |
|---|---|---|
| `LLM_PROVIDER` | `anthropic` | `anthropic` or `openai` |
| `ANTHROPIC_MODEL` | `claude-sonnet-5-5` | generation model; a smaller model is cheaper |
| `EMBEDDING_PROVIDER` / `EMBEDDING_MODEL` | `fastembed` / `BAAI/bge-small-en-v1.5` | local embeddings; `openai` also supported |
| `RERANKER_PROVIDER` / `RERANKER_MODEL` | `fastembed` / `Xenova/ms-marco-MiniLM-L-6-v2` | `none` disables reranking |
| `RERANK_CANDIDATES` / `FINAL_TOP_K` | `20` / `5` | candidates reranked / chunks shown to the LLM |
| `ABSTAIN_THRESHOLD` | `0.05` with a reranker | confidence below this is refused; calibrate it |
| `BM25_WEIGHT` / `DENSE_WEIGHT` / `RRF_K` | `1.0` / `1.0` / `60` | fusion tuning |
| `CHUNK_WORDS` / `CHUNK_OVERLAP_WORDS` | `180` / `30` | chunk size and overlap |
| `API_KEYS` | empty | JSON map of API key to access groups |
| `APP_NAME`, `WELCOME_MESSAGE`, `BRAND_COLOR` | generic | chat-page branding (`BRAND_COLOR` is `#rrggbb`) |
| `RATE_LIMIT_PER_MINUTE` | `30` | per API key (per IP when auth is off); `0` disables |
| `CORS_ORIGINS` | empty | comma-separated origins allowed to call the API from a browser |
| `FRAME_ANCESTORS` | `none` | who may embed the chat page: `none`, `self` or origins |
| `ENABLE_DOCS`, `ENABLE_METRICS` | `true`, `false` | `/docs` and `/metrics` |
| `TRUST_PROXY_HEADERS` | `false` | honour `X-Forwarded-For`; set by compose, only behind your own proxy |
| `FEEDBACK_ENABLED`, `FEEDBACK_FILE` | `true`, `feedback/feedback.jsonl` | where ratings are stored |
| `JUDGE_MODEL` | generation model | Ragas judge |

Changing `EMBEDDING_PROVIDER` or `EMBEDDING_MODEL` requires `uv run rag ingest --full`; the app refuses to start
against an index built with a different embedder instead of returning wrong results.

## Production notes

- **Scale.** The index is exact brute-force search in memory: fine up to a few hundred thousand chunks. Beyond that,
  implement `search_bm25`, `search_dense` and `allowed_mask` on Qdrant, pgvector or OpenSearch (`index.py`); the rest
  of the pipeline does not change.
- **Identity.** API keys are a deliberate simplification. In production derive groups from your identity provider
  (OIDC/JWT claims) and put the service behind a gateway that adds rate limiting.
- **Not included:** streaming responses, response caching, PII redaction, single sign-on, server-side chat sessions.
  Add them at the edges; `DEPLOYMENT.md` lists the known limits.
- **Ragas and OpenAI judges:** Ragas sends sampling parameters to OpenAI models. If a reasoning model rejects them,
  point `JUDGE_MODEL` at a standard chat model.
- **Docker:** a two-stage image that runs as a non-root user with a health check; the entrypoint refreshes the index at
  start. The compose file publishes the app on the loopback interface only and puts Caddy in front for HTTPS. Build and
  test it on your own machine before the first client deployment.
- **Golden set size.** Thirty questions catch regressions; they do not prove quality. Grow the set from real user
  questions over time.

## Layout

```
src/enterprise_rag/
  config.py        settings          loaders.py   md / txt / pdf / docx          chunking.py   heading-aware chunks
  embeddings.py    local / OpenAI    index.py     persistent hybrid index        retrieval.py  BM25 + dense + RRF
  rerank.py        cross-encoder     prompts.py   prompts, schema, citations     llm.py        Claude / OpenAI adapters
  pipeline.py      the flow above    api.py       FastAPI service + chat page    cli.py        `rag` command
  ratelimit.py     token bucket      metrics.py   Prometheus metrics             feedback.py   thumbs up/down store
  web/             chat page: index.html, static/chat.js, static/chat.css
  evaluation/      golden set, metrics, Ragas, threshold calibration, reports
data/docs/         sample knowledge base          data/eval/   golden set + release thresholds
.vscode/           run, debug, tasks, tests       requests.http   API use-case checks (REST Client)
Dockerfile, compose.yaml, docker/, deploy/        container, HTTPS proxy, entrypoint      .github/   CI workflow
DEPLOYMENT.md      server setup, operations, go-live checklist
tests/             161 offline Python tests (uv run pytest): fakes for the LLM, mocked HTTP for the SDKs and Ragas judge
tests/ui/          12 chat-page tests in a simulated browser DOM (cd tests/ui && npm install && npm test)
```
