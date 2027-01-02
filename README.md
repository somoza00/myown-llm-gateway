# LLM Gateway

An API gateway between client applications and LLM providers (OpenAI, Anthropic,
Mistral, Groq, Gemini, DeepSeek, and local/self-hosted Ollama). Clients
authenticate with **virtual API keys**; the gateway handles routing by
priority, fallback across providers, Redis response caching, rate limiting,
usage accounting, and SSE streaming — behind one OpenAI-compatible endpoint.

## Prerequisites

- [Docker](https://docs.docker.com/engine/install/) and
  [Docker Compose](https://docs.docker.com/compose/install/) (the whole stack
  runs in containers)
- [Git](https://git-scm.com/)
- At least one provider API key (OpenAI, Anthropic, Mistral, Groq, Gemini, or
  DeepSeek) — or a locally running [Ollama](https://ollama.com) instance,
  which needs no key at all

## 1. Clone and configure

```bash
git clone <repository-url> myown-llm-gateway
cd myown-llm-gateway
cp .env.example .env
```

Edit `.env` and fill in at least one provider key:

| Variable | Purpose |
| --- | --- |
| `OPENAI_API_KEY` / `ANTHROPIC_API_KEY` / `MISTRAL_API_KEY` / `GROQ_API_KEY` / `GEMINI_API_KEY` / `DEEPSEEK_API_KEY` | Provider credentials; a provider is enabled only if its key is set |
| `DEEPSEEK_BASE_URL` | DeepSeek endpoint (default: `https://api.deepseek.com/v1`) — override to route through any OpenAI-compatible host using a DeepSeek-shaped key, e.g. OpenCode Go |
| `OLLAMA_ENABLED` / `OLLAMA_BASE_URL` / `OLLAMA_API_KEY` | Local/self-hosted Ollama: disabled by default (no key implies "configured" the way it does for the others, so it needs an explicit opt-in); `OLLAMA_API_KEY` is optional, for secured deployments only |
| `DATABASE_URL` | Postgres DSN — the default (`postgresql+asyncpg://gateway:gateway@postgres:5432/llm_gateway`) matches the bundled compose stack |
| `REDIS_URL` | Redis DSN — default matches the bundled `redis` service |
| `REDIS_SOCKET_TIMEOUT_SECONDS` / `REDIS_SOCKET_CONNECT_TIMEOUT_SECONDS` | Deadlines for every Redis command and TCP handshake (default: 5 s / 2 s); without them a half-open connection hangs cache, rate limit and spend-cap checks — and the client request — forever |
| `POSTGRES_USER` / `POSTGRES_PASSWORD` / `POSTGRES_DB` | Credentials for the bundled `postgres` container (default: `gateway` / `gateway` / `llm_gateway`, matching the `DATABASE_URL` default above); not read by the gateway itself — set them only if you change `DATABASE_URL` to match |
| `RATE_LIMIT_REQUESTS` / `RATE_LIMIT_WINDOW_SECONDS` | Per-key rate limit (default: 60 requests / 60 s) |
| `RATE_LIMIT_FAIL_OPEN` | If Redis is unreachable, allow requests through unmetered (`true`) or reject them (`false`, the default) — see [Cost protection](#cost-protection) |
| `MAX_TOKENS_PER_REQUEST` | Hard ceiling on `max_tokens` per request; also the value used when a request omits `max_tokens` (default: 4096) |
| `MAX_REQUEST_BODY_BYTES` | Hard ceiling on the HTTP request body size (default: 5000000 bytes); larger bodies are rejected with `413` before being parsed into memory |
| `CACHE_TTL_SECONDS` | Response cache TTL (default: 300 s) |
| `ENVIRONMENT` | `development` (default) or `production`: in `production` the interactive docs (`/docs`, `/redoc`) and `/openapi.json` are **not** served, so the full API contract is not published to whoever can reach the port |
| `GATEWAY_PORT` | Host port for the API (default: 8000) |

## 2. Start the stack

```bash
docker compose up --build
```

This starts three containers: `gateway` (the API), `redis`, and `postgres`.
On every start the gateway container runs `alembic upgrade head` before serving
(see `docker-entrypoint.sh`), so the schema is always up to date — no manual
migration step.

PostgreSQL is exposed on the **host** at port `5433` (mapped to `5432` inside the
network) to avoid conflicts with a local Postgres; the gateway itself talks to
`postgres:5432` over the compose network. Postgres and Redis are published on
**`127.0.0.1` only** — neither has a password, so they must not be reachable
from other machines on the LAN. Local tools keep working: `psql` on
`localhost:5433`, `redis-cli -p 6379`.

Wait until the health check passes, then verify:

```bash
curl http://localhost:8000/health          # {"status":"ok"}
curl http://localhost:8000/health/ready    # Redis + database checks
```

## Cost protection

This gateway proxies to paid provider APIs — the guardrails below exist so that
running it (especially the default config, out of the box) doesn't produce a
surprise bill. None of this is a substitute for provider-side spend alerts;
treat it as defense in depth.

- **Real per-model pricing.** `usage_logs.estimated_cost` used to always be
  `$0.00` for every provider (cost was never configured). It's now computed
  per model, with separate input/output rates, from `providers/factory.py`'s
  pricing tables — verified against each provider's public pricing page on
  2026-08-13. Prices change; re-verify periodically, since a stale (too-low)
  number defeats the point of tracking cost. Four of the twelve configured
  models (`claude-3-5-sonnet-latest`, `llama-3.1-70b-versatile`,
  `deepseek-chat`, `deepseek-reasoner`) are no longer listed on their
  provider's current pricing page — their rates use the closest available
  same-tier figure or well-documented historical launch pricing, noted in a
  comment at the pricing table. **Ollama is the one deliberate exception**:
  local inference has no per-token billing, so it's priced at `$0.00` by
  design, not by omission.
- **`MAX_TOKENS_PER_REQUEST`** (default 4096) caps `max_tokens` on every
  request: values above it are rejected with `400`, and requests that omit
  `max_tokens` get this value instead of an unbounded provider default. The same
  cap applies to `max_completion_tokens`, which is normalized into `max_tokens`
  on the way in (so the provider body carries a single name).
  `messages` is also capped at 100 entries and each message at 50,000
  characters — coarse guards against a single oversized request.
- **`RATE_LIMIT_FAIL_OPEN`** (default `false`) controls what happens if Redis
  is unreachable: by default the rate limiter fails *closed* (rejects
  requests) rather than letting an outage turn into unmetered volume. Set it
  to `true` if you'd rather trade cost protection for availability during a
  Redis blip.
- **Virtual keys expire by default.** `create-key` without `--expires-in-days`
  now expires the key after 90 days (`llm-gateway create-key --no-expiry` for
  a permanent key) — a leaked key with no expiry can otherwise be used
  indefinitely against your real provider accounts.
- **Ollama is opt-in** (`OLLAMA_ENABLED=true`), unlike the credential-gated
  providers — otherwise every deployment would silently register a provider
  pointed at `localhost:11434` whether or not Ollama is actually running. If
  it's enabled but unreachable at startup, the gateway logs a warning and
  starts normally anyway; it never crashes on Ollama being down.
- **Streaming responses are cached too**, not just non-streaming ones: an
  identical `stream: true` request replays the cached response as a synthetic
  SSE stream instead of calling the provider again. Concurrent identical
  *non-streaming* cache misses are also coalesced (single-flight — only the
  first triggers a provider call, the rest await its result); this does not
  extend to concurrent streaming misses, which each still call the provider
  until one completes and populates the cache for the next request.

## Using the published image instead of building locally

Every push of a `v*` tag (e.g. `v0.1.0`) publishes a Docker image to the GitHub
Container Registry via `.github/workflows/ci.yml`'s `publish` job, tagged with
both the exact version and `latest`:

```bash
docker pull ghcr.io/somoza00/myown-llm-gateway:latest
# or a pinned version:
docker pull ghcr.io/somoza00/myown-llm-gateway:v0.1.0
```

To run the compose stack against the published image instead of building
locally, replace the `gateway` service's `build: .` with `image:` in
`docker-compose.yml` (or in a `docker-compose.override.yml` so the change
doesn't touch the tracked file):

```yaml
services:
  gateway:
    image: ghcr.io/somoza00/myown-llm-gateway:latest
    # remove or comment out the "build: ." line
```

Then `cp .env.example .env` (see step 1) and run:

```bash
docker compose up
```

Everything else — migrations on start, health checks, virtual-key creation —
works identically to the locally-built image.

## 3. Create a virtual key

```bash
docker compose exec gateway llm-gateway create-key --client-name "my-app"
```

This prints the raw key once, e.g. `sk-...` — only its SHA-256 hash is stored,
so it cannot be recovered later. Save it. Use it as the `Authorization` header
on every request.

Keys expire after **90 days by default** (see [Cost protection](#cost-protection)).
Use `--expires-in-days N` for a different lifetime, or `--no-expiry` for a
permanent key:

```bash
docker compose exec gateway llm-gateway create-key --client-name "temp-integration" --expires-in-days 30
docker compose exec gateway llm-gateway create-key --client-name "long-lived-service" --no-expiry
```

List keys (metadata only — id, client name, active state, expiry; raw keys are
never recoverable) and revoke one by id:

```bash
docker compose exec gateway llm-gateway list-keys
docker compose exec gateway llm-gateway revoke-key --key-id 3
```

A revoked or expired key returns `401 Invalid API key` on every subsequent
request. Key creation and revocation are recorded in the `audit_logs` table
(action, key id, client name, timestamp) — an append-only trail, never updated
by application code.

The same operations are exposed over HTTP (`POST /api/keys`,
`PATCH /api/keys/{id}`, `DELETE /api/keys/{id}`, plus `GET /api/keys` for
metadata), but the mutating
ones require a **separate admin credential**: set `ADMIN_API_KEY` in `.env` and
send it as `Authorization: Bearer <ADMIN_API_KEY>`. A virtual key is not
accepted there — otherwise any client key (with its own spend cap and expiry)
could mint an uncapped key for itself or revoke another tenant's key. With
`ADMIN_API_KEY` unset, those routes answer `403` and key management stays
CLI-only, which is the default and the way a deploy bootstraps its first key.

`GET /api/keys` follows the same visibility rule as `/api/logs`: a virtual key
sees only its own row (`scope: "own"`), while the whole tenant list — client
names, spend caps, expiry dates — requires `ADMIN_API_KEY` (`scope: "all"`).

`PATCH /api/keys/{id}` edits a key in place instead of revoking and reissuing
it: `spend_limit_usd` (new cap, `null` removes it), `expires_in_days` (renew
from now, `null` removes the expiry) and `is_active` (`false` suspends without
deleting, `true` reactivates). An omitted field is left untouched; each edit is
recorded as `key_updated` in `audit_logs`. Reactivating does not extend the
expiry, so an already-expired key needs a new `expires_in_days`.

## 4. First call

Non-streaming:

```bash
curl -X POST http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -H "Authorization: Bearer sk-YOUR_VIRTUAL_KEY" \
  -d '{"model": "gpt-4o", "messages": [{"role": "user", "content": "Say hello in one word"}]}'
```

Streaming (SSE — chunks arrive as `data:` events, terminated by `data: [DONE]`):

```bash
curl -N -X POST http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -H "Authorization: Bearer sk-YOUR_VIRTUAL_KEY" \
  -d '{"model": "gpt-4o", "messages": [{"role": "user", "content": "Count to five"}], "stream": true}'
```

Available models (from enabled providers):

```bash
curl -H "Authorization: Bearer sk-YOUR_VIRTUAL_KEY" http://localhost:8000/v1/models
```

Model names depend on which providers you configured: `gpt-4o` / `gpt-4o-mini`
(OpenAI), `claude-3-5-sonnet-latest` / `claude-3-5-haiku-latest` (Anthropic),
`llama-3.1-70b-versatile` / `llama-3.1-8b-instant` (Groq),
`mistral-large-latest` / `mistral-small-latest` (Mistral),
`gemini-2.0-flash` / `gemini-2.5-pro` (Gemini),
`deepseek-chat` / `deepseek-reasoner` (DeepSeek), `llama3.2` (Ollama, or
whatever you've pulled locally — only `llama3.2` is pre-registered).

**Supported request fields:** `model`, `messages`, `temperature`, `top_p`,
`frequency_penalty`, `presence_penalty`, `max_tokens` (ou o nome atual da
OpenAI, `max_completion_tokens` — os dois são o mesmo limite, e mandar ambos é
`400`), `stop`, `seed`, `user`, `response_format` (JSON mode:
`{"type": "json_object"}` or `{"type": "json_schema", "json_schema": {...}}`) and
`stream`. This is a subset
of the OpenAI Chat Completions API — there is no support (yet) for tool/function
calling, `n` (multiple choices), or multimodal content. A client built against
the full OpenAI API may need to drop unsupported fields before calling this
gateway.

`response_format` is forwarded as-is by the OpenAI-compatible adapters (OpenAI,
Groq, Gemini, DeepSeek, Mistral, Ollama) and enters the cache key, so a prompt
asked in JSON mode never gets served from a cached plain-text answer. The
Anthropic adapter has no equivalent field and omits it (like `seed`).

## Dashboard da UI (`/ui`)

A imagem construída por `docker compose up --build` (`make up`) já embute o build
do `frontend/` (stage `ui-builder` do `Dockerfile`), e o gateway serve esse
build como estático em **http://localhost:8000/ui** — não há porta extra nem
serviço à parte. A tela pede uma **chave virtual** (campo `chave virtual
(Bearer)`, guardada só no `localStorage` do navegador) e mostra a tabela das
requisições de `GET /api/logs?limit=200` (timestamp, modelo/provedor, total de
tokens, latência e status), atualizada a cada 10 s.

- Com uma **chave virtual** o painel mostra só as requisições daquela chave
  (`scope: "own"`) — é a mesma regra que `/api/logs` já aplica na API.
- Com **`ADMIN_API_KEY`** no mesmo campo (o segredo do gerenciamento de chaves,
  `Authorization: Bearer`) o painel mostra as requisições de todas as chaves
  (`scope: "all"`).

O mount só é feito quando o diretório de assets existe (`UI_ASSETS_DIR`, default
`/app/ui`): rodando fora da imagem (dev local, `pytest`) o `/ui` simplesmente
não é servido e nada mais muda.

## 5. Run the tests

The test suite needs no external services (Redis is stubbed, storage runs on a
temporary SQLite file):

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
pytest tests/ -v
```

> **Atalhos (Makefile):** o repo tem um `Makefile` que espelha o CI — `make install` (cria o `.venv` e instala as dev deps), `make config` (valida o compose), `make lint` (ruff), `make typecheck` (mypy), `make test` (ruff + mypy + pytest), `make migrate-smoke` (aplica e desfaz as migrations Alembic num SQLite descartável, como o CI) e `make audit` (varredura de CVE com pip-audit), `make migrate-smoke-pg` (as mesmas migrations upgrade/downgrade num Postgres descartável, como o job `migrations` do CI — o `migrate-smoke` usa SQLite), além de `make up`/`make down`.
>
> Para rodar o CI inteiro na máquina antes do push: `make ci` encadeia `config` + `lint` + `typecheck` + `audit` + `pytest` + `migrate-smoke` + `docker-build`, na ordem do workflow. `make docker-build` constrói a imagem com a tag do CI (inclui o stage da UI) e `make scan` passa essa imagem pelo Trivy (CRITICAL/HIGH, informativo — exige o binário `trivy`). Os dois últimos são justamente os jobs que só apareciam depois do push: um Dockerfile quebrado ou uma CVE na base paravam no CI com o PR já aberto.

## 6. Project layout

```
src/llm_gateway/
├── core/        # settings, exceptions, logging, key hashing, rate limiter
├── storage/     # SQLAlchemy engine/ORM (api_keys, usage_logs), Redis client, repositories
├── models/      # Pydantic v2 schemas (API, provider config, usage)
├── providers/   # adapters: OpenAI-compatible (OpenAI, Groq, Gemini, DeepSeek, Ollama),
│                #   Anthropic, Mistral (chat + SSE streaming)
├── services/    # gateway orchestrator, cache, router, fallback, metrics, usage, streaming
├── routers/     # FastAPI endpoints: /v1/chat/completions, /v1/models, /health(/ready),
│                #   /metrics, /api/logs, /api/usage/spend, /api/keys
├── main.py      # app factory, lifespan, middlewares (request-id, body limit), /ui mount
└── cli.py       # llm-gateway CLI: serve (default), create-key, revoke-key, list-keys
alembic/         # database migrations (run automatically on container start)
tests/           # unit + integration tests
frontend/        # UI React/Vite; o build entra na imagem (stage ui-builder) e é servido em /ui
```

## Running without Docker (local development)

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
export DATABASE_URL="sqlite+aiosqlite:///./llm_gateway.db"   # or point at a local Postgres
export REDIS_URL="redis://localhost:6379/0"
alembic upgrade head
llm-gateway serve        # equivalent to: uvicorn llm_gateway.main:app --host 0.0.0.0 --port 8000
```
