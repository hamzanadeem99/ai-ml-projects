# Deployment guide

How to run enterprise-rag for a client: first on your own machine with Docker, then on a server with HTTPS.

## What you are deploying

```
Browser ──HTTPS──▶ Caddy (certificates, compression) ──▶ rag container (FastAPI + chat page)
                                                           ├─ /data/docs      client documents (mounted from ./data/docs, read-only)
                                                           ├─ /data/index     search index (volume; rebuilt automatically at start)
                                                           ├─ /data/feedback  thumbs up/down log (volume)
                                                           └─ /models         local embedding and reranker models (volume)
                       rag ──HTTPS──▶ the model provider you configured (Claude, OpenAI, Gemini, ...)
```

One container runs the app as a non-root user. At start-up the entrypoint runs `rag ingest` (incremental, so a restart
after editing documents is all it takes to publish them) and then starts the server.

## 1. Try it locally with Docker (Windows PowerShell)

Install Docker Desktop and start it (WSL 2 backend). Then, in the project folder:

```powershell
copy .env.example .env     # set your model key and model name (see the .env.example comments)
docker compose up --build
```

The first start downloads about 150 MB of local models and builds the index, which can take a few minutes. Later starts
take seconds. Open http://127.0.0.1:8000 for the chat page.

```powershell
docker compose ps              # the rag service should become "healthy"
docker compose logs -f rag     # JSON log lines, one per request
docker compose down            # stop (volumes are kept)
```

## 2. Deploy to a server with HTTPS

1. **Server.** Any Linux VPS (Ubuntu LTS). The embedding and reranking models run on the CPU, so start with about
   2 vCPU and 4 GB of RAM and watch memory use.
2. **Install Docker Engine and the Compose plugin** from Docker's official instructions for your distribution.
3. **DNS.** Create an A record, for example `assistant.client.com`, pointing to the server's IP address.
4. **Firewall.** Allow only ports 22 (SSH), 80 and 443.
5. **Copy the project** to the server (a private Git repository is best) and create `.env` from `.env.example`.
6. **Set the production values in `.env`:**

   | Setting | Value |
   |---|---|
   | `DOMAIN` | `assistant.client.com` |
   | `API_KEYS` | strong random keys, or leave empty only if the client puts its own login in front |
   | `ENABLE_DOCS` | `false` |
   | `RATE_LIMIT_PER_MINUTE` | a limit that fits the client's usage |
   | `LLM_TIMEOUT_S`, `LLM_MAX_RETRIES` | `30`, `2` |
   | `APP_NAME`, `WELCOME_MESSAGE`, `BRAND_COLOR` | the client's branding |
   | `CORS_ORIGINS` / `FRAME_ANCESTORS` | only if the chat is embedded on the client's own website |

7. **Start it:**

   ```bash
   docker compose --profile https up -d --build
   ```

   Caddy obtains the certificate on first start. Check `https://assistant.client.com/healthz`.

The application port is published on the server's loopback interface only, so the public internet reaches the service
only through Caddy. Caddy also hides `/metrics`.

## 3. Day-to-day operations

| Task | Command |
|---|---|
| Publish new or changed documents | replace files in `data/docs/`, then `docker compose restart rag` |
| Update the application | `git pull` then `docker compose up -d --build` |
| Roll back | before upgrading run `docker tag enterprise-rag:local enterprise-rag:previous`; to roll back run `TAG=previous docker compose up -d --no-build` |
| Read the logs | `docker compose logs -f rag` |
| Review feedback | `docker compose exec rag tail -n 20 /data/feedback/feedback.jsonl` |
| Check health | `curl https://assistant.client.com/healthz` (shows version, chunk count and when the index was built) |

**Backups.** Back up `.env`, `data/docs/` and the feedback volume. The index and the models can always be rebuilt.
Example for the feedback volume on the server:

```bash
docker run --rm -v enterprise-rag_rag-feedback:/data -v "$PWD":/backup alpine tar czf /backup/feedback.tgz -C /data .
```

**Evaluation.** The image holds only what the service needs, so run `uv run rag eval --gate` from your development
machine or CI against the same documents, before every release and after every document batch.

**Metrics.** Set `ENABLE_METRICS=true` and have a Prometheus server scrape `rag:8000/metrics` inside the Docker network.
It exposes answered and refused counts by reason, retrieval confidence, stage latency, rate-limited requests, provider
outages, feedback, and index age. The README's monitoring checklist explains how to read them.

## 4. Go-live checklist

**Quality**
- [ ] A golden set built from the client's real questions (30 to start, more over time), including refused and restricted cases.
- [ ] `uv run rag eval --gate` passes the thresholds you agreed in writing; `acl_leak_rate` is 0.
- [ ] `uv run rag calibrate` has been run on their documents and `ABSTAIN_THRESHOLD` is set.

**Security**
- [ ] `.env` is not in Git; API keys are long and random; the model-provider key has a spending cap.
- [ ] HTTPS only; `ENABLE_DOCS=false`; the firewall allows only 22, 80 and 443.
- [ ] Rate limit set; if the page is public, put a login or a gateway in front.
- [ ] Server operating-system updates are enabled.

**Privacy**
- [ ] The client approved in writing that questions and document excerpts go to the chosen model provider; the provider's retention terms were read.
- [ ] `LOG_QUESTIONS=false` unless the client agrees to store questions; the feedback file's retention is agreed.

**Cost**
- [ ] Estimated cost per question and expected volume are agreed, and who pays the provider bill is written down.

**Operations**
- [ ] Documents have a named owner and an update procedure.
- [ ] Backups, monitoring and the support contact are in place.

**Handover**
- [ ] README, this guide, the final evaluation report and the credentials (in a password manager) are delivered.
- [ ] Ownership of code, configuration and data is written in the agreement.

## 5. Other places to run it

Any platform that runs a Dockerfile (Render, Railway, Fly.io, Azure Container Apps, AWS App Runner, Google Cloud Run)
can host it. Set the same environment variables, and give the service persistent storage for `/data/index`,
`/data/feedback` and `/models`. Without persistent storage everything still works, but each deploy re-downloads the
models and rebuilds the index, and feedback is lost. These platforms have not been tested with this repository.

## 6. Known limits

- One container with an in-process index: suited to thousands up to a few hundred thousand chunks and light traffic.
- The rate limiter is per process; use a gateway for a strict global limit or several replicas.
- Authentication is a server-side key table. For a client's staff, put their single sign-on in front.
- No streaming responses and no server-side chat sessions; the browser keeps the conversation.


## 7. Version 0.3.0: web tier, agent state, approvals, tracing

**What runs.** `web` (Next.js, port 3000) is what users open. It forwards only an allow-list of paths (`/api/chat/stream`, `/api/actions/approve`, tickets, threads, `/api/me`, UI config) to `rag`, so `/metrics`, `/docs` and the raw `/v1/chat` are not reachable through it. With `--profile https`, Caddy fronts only `web`, and the event stream is excluded from compression so answers arrive as they are produced.

**Back up the `rag-agent` volume.** It holds the conversations (`checkpoints.sqlite`) and the approval audit trail (`audit.sqlite`). Stop the service or use `sqlite3 .backup` for a consistent copy. Pending approvals survive restarts and upgrades; a client may ask how long you keep them, so decide a retention period and say it in the contract.

**Who can approve.** Approvers are the members of `APPROVER_GROUPS` (groups come from `API_KEYS`). Set `FORBID_SELF_APPROVAL=true` so nobody approves their own request. `WEB_BACKEND_API_KEY` makes every visitor share one identity, which defeats both rules: use it only for a single-user demo. A real client needs per-user sign-in (SSO / OIDC in front of the web tier), which is not included yet and is the first thing to quote as extra work.

**Connect the client's systems.** Set `SUPPORT_API_URL` and `SUPPORT_API_KEY` to the client's REST API. The agent expects the endpoints of `agent/demo_backend.py` (orders, tickets, refunds, leave requests, email) and sends an `Idempotency-Key` with every write, which the client's system must honour; if it cannot, a retry could act twice. Adapt `agent/support_client.py` to the client's real API. Set `TEAM_EMAILS`.

**Tracing.** `TRACING_EXPORTER=otlp` and `docker compose --profile tracing up`; Jaeger v2 UI at http://127.0.0.1:16686 (in-memory storage, traces are lost on restart; pin `JAEGER_VERSION` and configure storage for anything longer-lived). For LangSmith set `LANGSMITH_TRACING=true`, `LANGSMITH_API_KEY`, `LANGSMITH_PROJECT` and, for an EU workspace, `LANGSMITH_ENDPOINT=https://eu.api.smith.langchain.com`. Traces contain no prompt or answer text by default (`TRACE_INCLUDE_CONTENT=false`); turning it on sends personal data to the trace backend, so agree that with the client first.

**Before you show a client** (none of this could be run in the build environment): `docker compose --profile demo up --build` and read the output; open the page in a real browser on desktop and phone; send a real question to your model provider; run `uv run rag eval-router` and `uv run rag eval --no-ragas` with the real model and look at the misses.

**Known limits.** One backend process (the index, rate limiter and SQLite files are per process); API-key authentication only; the demo support backend keeps its data in memory; Jaeger is in-memory; the agent supports five actions and English messages.
