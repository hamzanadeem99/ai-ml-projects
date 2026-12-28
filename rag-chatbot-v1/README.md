# Enterprise RAG

A retrieval-augmented chatbot built the way production knowledge assistants are built: **hybrid search**,
**cross-encoder reranking**, **verified citations**, a layered **"I don't know"** policy, **document-level
access control**, and an **evaluation harness** (Ragas plus deterministic metrics) with release thresholds.

It ships with a small *fictional* company knowledge base (Kestrel Analytics: leave, expenses, IT security,
remote work, onboarding, a product FAQ, and one confidential document) and a 30-question golden set, so every
behaviour described here can be reproduced in minutes. Replace both with your own content for real use.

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

## HTTP API

```bash
API_KEYS='{"change-me-1": ["all"], "change-me-2": ["all", "hr-admin"]}' uv run rag serve

curl -s localhost:8000/v1/chat -H 'X-API-Key: change-me-1' -H 'content-type: application/json' \
  -d '{"question": "Who must approve a $1,800 expense?", "history": []}'
```

The response has `answer`, `answered`, `abstain_reason`, `citations[]` (`id`, `doc_id`, `title`, `section`, `page`,
`snippet`, `score`), `request_id` and `latency_ms`. `GET /healthz` reports the index. Send `X-Request-ID` to
correlate logs. Logs are JSON lines; question text is excluded unless `LOG_QUESTIONS=true`. With `API_KEYS` empty
the API runs unauthenticated and logs a warning (development only).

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
| `JUDGE_MODEL` | generation model | Ragas judge |

Changing `EMBEDDING_PROVIDER` or `EMBEDDING_MODEL` requires `uv run rag ingest --full`; the app refuses to start
against an index built with a different embedder instead of returning wrong results.

## Production notes

- **Scale.** The index is exact brute-force search in memory: fine up to a few hundred thousand chunks. Beyond that,
  implement `search_bm25`, `search_dense` and `allowed_mask` on Qdrant, pgvector or OpenSearch (`index.py`); the rest
  of the pipeline does not change.
- **Identity.** API keys are a deliberate simplification. In production derive groups from your identity provider
  (OIDC/JWT claims) and put the service behind a gateway that adds rate limiting.
- **Not included:** streaming responses, response caching, PII redaction, per-user rate limits, a UI. Add them at
  the edges.
- **Ragas and OpenAI judges:** Ragas sends sampling parameters to OpenAI models. If a reasoning model rejects them,
  point `JUDGE_MODEL` at a standard chat model.
- **Docker:** `docker build -t enterprise-rag . && docker run -p 8000:8000 --env-file .env enterprise-rag` bakes in the
  sample documents, the index and the local models. Review it before relying on it.
- **Golden set size.** Thirty questions catch regressions; they do not prove quality. Grow the set from real user
  questions over time.

## Layout

```
src/enterprise_rag/
  config.py        settings          loaders.py   md / txt / pdf / docx          chunking.py   heading-aware chunks
  embeddings.py    local / OpenAI    index.py     persistent hybrid index        retrieval.py  BM25 + dense + RRF
  rerank.py        cross-encoder     prompts.py   prompts, schema, citations     llm.py        Claude / OpenAI adapters
  pipeline.py      the flow above    api.py       FastAPI service                cli.py        `rag` command
  evaluation/      golden set, metrics, Ragas, threshold calibration, reports
data/docs/         sample knowledge base          data/eval/   golden set + release thresholds
tests/             116 offline tests (uv run pytest): fakes for the LLM, mocked HTTP for the SDKs and Ragas judge
```
