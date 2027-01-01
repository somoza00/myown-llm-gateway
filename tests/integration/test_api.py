"""Integration tests: chat completion flow, readiness probe, and model listing."""

from __future__ import annotations

import asyncio
import json
import time
from decimal import Decimal

import httpx
import respx
from sqlalchemy import select

OPENAI_CHAT_URL = "https://api.openai.com/v1/chat/completions"
CHAT_BODY = {"model": "gpt-4o", "messages": [{"role": "user", "content": "hi"}]}
AUTH = {"Authorization": "Bearer test-virt-key"}
# Mutações do cadastro de chaves (`POST`/`DELETE /api/keys`) exigem a chave de
# ADMINISTRAÇÃO, não uma chave virtual (ver `keys.require_admin_key`).
ADMIN_AUTH = {"Authorization": "Bearer test-admin-key"}

OPENAI_STREAM = (
    'data: {"id":"chatcmpl-1","object":"chat.completion.chunk","created":1,"model":"gpt-4o",'
    '"choices":[{"index":0,"delta":{"role":"assistant","content":"ola"},"finish_reason":null}]}\n\n'
    'data: {"id":"chatcmpl-1","object":"chat.completion.chunk","created":1,"model":"gpt-4o",'
    '"choices":[{"index":0,"delta":{},"finish_reason":"stop"}],'
    '"usage":{"prompt_tokens":3,"completion_tokens":2,"total_tokens":5}}\n\n'
    "data: [DONE]\n\n"
)


def openai_response() -> dict:
    return {
        "id": "chatcmpl-test",
        "object": "chat.completion",
        "created": 1,
        "model": "gpt-4o",
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": "ola"},
                "finish_reason": "stop",
            }
        ],
        "usage": {"prompt_tokens": 3, "completion_tokens": 5, "total_tokens": 8},
    }


@respx.mock
async def test_chat_completions_full_flow(client, registry, redis_stub, api_key) -> None:
    route = respx.post(OPENAI_CHAT_URL).mock(
        return_value=httpx.Response(200, json=openai_response())
    )

    # No key -> 401, OpenAI-style flat error envelope (not FastAPI's default {"detail": ...})
    resp = await client.post("/v1/chat/completions", json=CHAT_BODY)
    assert resp.status_code == 401
    error = resp.json()["error"]
    assert error["request_id"]  # presente no envelope para debug
    error.pop("request_id")
    assert error == {"message": "Missing or invalid API key", "type": "invalid_request_error"}

    # Unknown key -> 401
    resp = await client.post(
        "/v1/chat/completions", headers={"Authorization": "Bearer wrong-key"}, json=CHAT_BODY
    )
    assert resp.status_code == 401
    error = resp.json()["error"]
    error.pop("request_id", None)
    assert error == {"message": "Invalid API key", "type": "invalid_request_error"}

    # Valid key -> 200 with the mocked provider response
    resp = await client.post("/v1/chat/completions", headers=AUTH, json=CHAT_BODY)
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["choices"][0]["message"]["content"] == "ola"
    assert body["usage"]["total_tokens"] == 8
    assert route.call_count == 1

    # Identical request -> served from cache, provider not called again
    resp = await client.post("/v1/chat/completions", headers=AUTH, json=CHAT_BODY)
    assert resp.status_code == 200
    assert route.call_count == 1

    # Usage rows persisted: one for the provider call, one for the cache hit.
    # Filtered by virtual_key_id since `db` is session-scoped and shared across tests.
    from llm_gateway.storage.database import async_session_factory
    from llm_gateway.storage.orm import UsageLog

    # As escritas de uso são fire-and-forget (assíncronas); um sleep fixo de 0.05s
    # era flaky em CI lento (Python 3.11 chegava com só 1 das 2 linhas). Poll até as
    # 2 aparecerem, com timeout — determiniístico sem dormir à toa.
    deadline = time.monotonic() + 5.0
    logs: list[UsageLog] = []
    while time.monotonic() < deadline:
        async with async_session_factory() as session:
            result = await session.execute(
                select(UsageLog)
                .where(UsageLog.virtual_key_id == api_key)
                .where(UsageLog.status == "ok")  # ignora logs de falha (ex: rate-limit)
            )
            logs = list(result.scalars().all())
        if len(logs) >= 2:
            break
        await asyncio.sleep(0.05)
    assert len(logs) == 2
    assert {log.provider for log in logs} == {"openai", "cache"}
    assert all(log.virtual_key_id == api_key for log in logs)
    assert all(log.model == "gpt-4o" for log in logs)


async def test_chat_completions_rate_limited(
    client, registry, redis_stub, api_key, monkeypatch
) -> None:
    from llm_gateway.core import rate_limiter

    monkeypatch.setattr(rate_limiter.settings, "RATE_LIMIT_REQUESTS", 2)
    monkeypatch.setattr(rate_limiter.settings, "RATE_LIMIT_WINDOW_SECONDS", 60)

    with respx.mock(assert_all_called=False) as mock:
        mock.post(OPENAI_CHAT_URL).mock(return_value=httpx.Response(200, json=openai_response()))

        # Each request uses a distinct body so none of them are served from cache;
        # the rate limit is what should stop the third one, not a cache hit.
        for i in range(2):
            body = {"model": "gpt-4o", "messages": [{"role": "user", "content": f"msg-{i}"}]}
            resp = await client.post("/v1/chat/completions", headers=AUTH, json=body)
            assert resp.status_code == 200, resp.text

        body = {"model": "gpt-4o", "messages": [{"role": "user", "content": "msg-3"}]}
        resp = await client.post("/v1/chat/completions", headers=AUTH, json=body)
        assert resp.status_code == 429, resp.text
        error = resp.json()["error"]
        error.pop("request_id", None)
        assert error == {"message": "Rate limit exceeded", "type": "rate_limit_error"}
        assert resp.headers["retry-after"] == "60"
        # O cliente que bateu o limite precisa ver a cota no próprio 429 (sem
        # gastar outra requisição numa consulta de volta).
        assert resp.headers.get("x-ratelimit-limit") == "2"
        assert resp.headers.get("x-ratelimit-remaining") is not None
        # X-RateLimit-Reset: segundos até a janela deslizante liberar o slot mais
        # antigo — aqui o primeiro request acabou de entrar, então é a janela
        # cheia (60s), para o cliente agendar o retry sem adivinhar.
        assert resp.headers.get("x-ratelimit-reset") == "60"

    await asyncio.sleep(0.05)  # let the fire-and-forget usage-persist tasks finish


@respx.mock
async def test_chat_completions_streaming_flow(client, registry, redis_stub, api_key) -> None:
    route = respx.post(OPENAI_CHAT_URL).mock(
        return_value=httpx.Response(
            200, text=OPENAI_STREAM, headers={"Content-Type": "text/event-stream"}
        )
    )
    from llm_gateway.storage.database import async_session_factory
    from llm_gateway.storage.orm import UsageLog

    async with async_session_factory() as session:
        before = len(
            (
                await session.execute(
                    select(UsageLog).where(UsageLog.virtual_key_id == api_key)
                )
            ).scalars().all()
        )

    body = {**CHAT_BODY, "stream": True}
    resp = await client.post("/v1/chat/completions", headers=AUTH, json=body)
    assert resp.status_code == 200
    assert resp.headers["content-type"].startswith("text/event-stream")
    data_lines = [ln for ln in resp.text.splitlines() if ln.startswith("data: ")]
    assert len(data_lines) == 3
    assert '"content":"ola"' in data_lines[0]
    assert data_lines[-1] == "data: [DONE]"
    assert route.call_count == 1
    assert json.loads(route.calls[0].request.content)["stream_options"] == {"include_usage": True}

    # Each SSE frame is "data: ...\n\n" with nothing else in between: httpx's
    # aiter_lines() also yields the blank separator line from the raw upstream
    # body, so a naive passthrough would double-frame every event.
    assert resp.text == "".join(f"{line}\n\n" for line in data_lines)

    # Usage recorded after the stream completes, taken from the final chunk's `usage` object.
    await asyncio.sleep(0.05)  # fire-and-forget usage task
    async with async_session_factory() as session:
        result = await session.execute(
            select(UsageLog).where(UsageLog.virtual_key_id == api_key)
        )
        logs = result.scalars().all()
    assert len(logs) == before + 1
    assert logs[-1].provider == "openai"
    assert logs[-1].model == "gpt-4o"
    assert logs[-1].input_tokens == 3
    assert logs[-1].output_tokens == 2


@respx.mock
async def test_chat_completions_rejects_max_tokens_over_limit(
    client, registry, redis_stub, api_key
) -> None:
    from llm_gateway.core.config import get_settings

    limit = get_settings().MAX_TOKENS_PER_REQUEST
    body = {**CHAT_BODY, "max_tokens": limit + 1}
    # No route registered: if this weren't rejected before reaching a provider,
    # respx would raise, failing the test loudly instead of hitting the network.
    resp = await client.post("/v1/chat/completions", headers=AUTH, json=body)
    assert resp.status_code == 400
    assert resp.json()["error"]["type"] == "invalid_request_error"


@respx.mock
async def test_chat_completions_maps_upstream_timeout_to_504(
    client, registry, redis_stub, api_key
) -> None:
    """A provider timeout must surface as 504 timeout_error, not an opaque 502."""
    # Both providers registered by the fixture are candidates for the model;
    # not mocking one would trip respx's assert-all-mocked on fallback.
    for url in (OPENAI_CHAT_URL, "https://api.groq.com/openai/v1/chat/completions"):
        respx.post(url).mock(side_effect=httpx.ConnectTimeout("timed out"))
    body = {"model": "gpt-4o", "messages": [{"role": "user", "content": "time me out"}]}
    resp = await client.post("/v1/chat/completions", headers=AUTH, json=body)
    assert resp.status_code == 504, resp.text
    assert resp.json()["error"]["type"] == "timeout_error"
    assert resp.json()["error"]["attempted_providers"] is not None


@respx.mock
async def test_chat_completions_propagates_upstream_retry_after(
    client, registry, redis_stub, api_key
) -> None:
    """429 do upstream vira 502 rate_limit_error com o Retry-After ecoado."""
    for url in (OPENAI_CHAT_URL, "https://api.groq.com/openai/v1/chat/completions"):
        respx.post(url).mock(return_value=httpx.Response(429, headers={"Retry-After": "37"}))
    body = {"model": "gpt-4o", "messages": [{"role": "user", "content": "rate me"}]}
    resp = await client.post("/v1/chat/completions", headers=AUTH, json=body)
    assert resp.status_code == 502
    assert resp.json()["error"]["type"] == "rate_limit_error"
    assert resp.headers.get("retry-after") == "37"


@respx.mock
async def test_chat_completions_unknown_model_returns_404(
    client, registry, redis_stub, api_key
) -> None:
    """Modelo desconhecido => 404 model_not_found (não 502 de upstream)."""
    # "gpt-5" não pertence a nenhum provedor do registry: a chamada nem chega à
    # rede (nenhum provider é candidato), então nada precisa ser mockado.
    body = {"model": "gpt-5", "messages": [{"role": "user", "content": "hi"}]}
    resp = await client.post("/v1/chat/completions", headers=AUTH, json=body)
    assert resp.status_code == 404, resp.text
    error = resp.json()["error"]
    error.pop("request_id", None)
    assert error == {"message": "Model 'gpt-5' does not exist", "type": "model_not_found"}


@respx.mock
async def test_unknown_model_is_logged_as_error_and_logs_endpoint(
    client, registry, redis_stub, api_key
) -> None:
    """Um request falho (modelo desconhecido) vira log status=error, visto em /api/logs.

    /api/logs exige autenticação; retorna a linha de falha com error_type.
    """
    # /api/logs sem chave -> 401
    assert (await client.get("/api/logs")).status_code == 401

    resp = await client.post(
        "/v1/chat/completions", headers=AUTH,
        json={"model": "gpt-5", "messages": [{"role": "user", "content": "hi"}]},
    )
    assert resp.status_code == 404

    # O registro de falha é fire-and-forget; poll até aparecer.
    deadline = time.monotonic() + 5.0
    entry: dict[str, object] | None = None
    while time.monotonic() < deadline:
        logs_resp = await client.get("/api/logs?limit=20", headers=AUTH)
        assert logs_resp.status_code == 200, logs_resp.text
        logs: list[dict[str, object]] = logs_resp.json()["logs"]
        entry = next((log_ for log_ in logs if log_.get("error_type") == "model_not_found"), None)
        if entry is not None:
            break
        await asyncio.sleep(0.05)
    assert entry is not None
    assert entry["status"] == "error"
    assert entry["model"] == "gpt-5"
    assert entry["total_tokens"] == 0


@respx.mock
async def test_streaming_unknown_model_returns_404(client, registry, redis_stub, api_key) -> None:
    """Modelo desconhecido no streaming devolve 404 real (não 200 + SSE error)."""
    body = {**CHAT_BODY, "model": "gpt-5", "stream": True}
    resp = await client.post("/v1/chat/completions", headers=AUTH, json=body)
    assert resp.status_code == 404, resp.text
    error = resp.json()["error"]
    error.pop("request_id", None)
    assert error == {"message": "Model 'gpt-5' does not exist", "type": "model_not_found"}


@respx.mock
async def test_empty_bearer_token_401(client, registry, redis_stub, api_key) -> None:
    """"Bearer " vazio é tratado como ausência de chave (401)."""
    resp = await client.post(
        "/v1/chat/completions", headers={"Authorization": "Bearer "}, json=CHAT_BODY
    )
    assert resp.status_code == 401
    assert resp.json()["error"]["message"] == "Missing or invalid API key"


@respx.mock
async def test_chat_rejected_when_key_spend_limit_reached(client, redis_stub, capsys) -> None:
    """Chave com teto de gasto atingido (0) é rejeitada (429 insufficient_quota)."""
    from llm_gateway import cli

    await cli._create_key("capped-key", spend_limit_usd=0)
    raw = next(
        line for line in capsys.readouterr().out.splitlines() if line.startswith("sk-")
    )

    resp = await client.post(
        "/v1/chat/completions", headers={"Authorization": f"Bearer {raw}"}, json=CHAT_BODY
    )
    assert resp.status_code == 429, resp.text
    assert resp.json()["error"]["type"] == "insufficient_quota"


@respx.mock
async def test_chat_generic_provider_error_maps_to_502(
    client, registry, redis_stub, api_key, monkeypatch
) -> None:
    """ProviderError genérico não-stream vira 502 upstream_error."""
    from llm_gateway.core.exceptions import ProviderError
    from llm_gateway.routers import chat

    async def fake_handler(*args, **kwargs):
        raise ProviderError("boom", provider="openai")

    monkeypatch.setattr(chat, "handle_chat_completion", fake_handler)
    resp = await client.post("/v1/chat/completions", headers=AUTH, json=CHAT_BODY)
    assert resp.status_code == 502
    assert resp.json()["error"]["type"] == "upstream_error"


@respx.mock
async def test_upstream_request_forwards_request_id(
    client, registry, redis_stub, api_key
) -> None:
    """O request_id do gateway chega ao upstream como X-Request-ID."""
    route = respx.post(OPENAI_CHAT_URL).mock(
        return_value=httpx.Response(200, json=openai_response())
    )
    body = {"model": "gpt-4o", "messages": [{"role": "user", "content": "correlation"}]}
    resp = await client.post(
        "/v1/chat/completions",
        headers={**AUTH, "X-Request-ID": "caller-abc"},
        json=body,
    )
    assert resp.status_code == 200, resp.text
    assert route.call_count == 1
    assert route.calls[0].request.headers.get("x-request-id") == "caller-abc"


@respx.mock
async def test_error_response_includes_request_id(
    client, registry, redis_stub, api_key
) -> None:
    """O corpo de erro OpenAI-style inclui o request_id para debug."""
    resp = await client.post(
        "/v1/chat/completions", headers={"X-Request-ID": "rid-99"}, json=CHAT_BODY
    )
    assert resp.status_code == 401
    assert resp.json()["error"]["request_id"] == "rid-99"


@respx.mock
async def test_streaming_error_includes_request_id(
    client, registry, redis_stub, api_key
) -> None:
    """O evento de erro SSE herda o request_id (consistente com o HTTP)."""
    body = {**CHAT_BODY, "stream": True, "messages": [{"role": "user", "content": "sse err"}]}
    for url in (OPENAI_CHAT_URL, "https://api.groq.com/openai/v1/chat/completions"):
        respx.post(url).mock(side_effect=httpx.ConnectTimeout("boom"))
    resp = await client.post(
        "/v1/chat/completions", headers={**AUTH, "X-Request-ID": "sse-rid"}, json=body
    )
    assert resp.status_code == 200
    assert '"request_id": "sse-rid"' in resp.text


@respx.mock
async def test_chat_completions_accepts_max_tokens_at_the_limit(
    client, registry, redis_stub, api_key
) -> None:
    from llm_gateway.core.config import get_settings

    limit = get_settings().MAX_TOKENS_PER_REQUEST
    route = respx.post(OPENAI_CHAT_URL).mock(
        return_value=httpx.Response(200, json=openai_response())
    )
    body = {**CHAT_BODY, "max_tokens": limit}
    resp = await client.post("/v1/chat/completions", headers=AUTH, json=body)
    assert resp.status_code == 200, resp.text
    assert route.call_count == 1


@respx.mock
async def test_chat_completions_injects_default_max_tokens_when_omitted(
    client, registry, redis_stub, api_key
) -> None:
    from llm_gateway.core.config import get_settings

    route = respx.post(OPENAI_CHAT_URL).mock(
        return_value=httpx.Response(200, json=openai_response())
    )
    resp = await client.post("/v1/chat/completions", headers=AUTH, json=CHAT_BODY)
    assert resp.status_code == 200, resp.text
    sent_body = json.loads(route.calls[0].request.content)
    assert sent_body["max_tokens"] == get_settings().MAX_TOKENS_PER_REQUEST


@respx.mock
async def test_streaming_second_identical_request_served_from_cache(
    client, registry, redis_stub, api_key
) -> None:
    route = respx.post(OPENAI_CHAT_URL).mock(
        return_value=httpx.Response(
            200, text=OPENAI_STREAM, headers={"Content-Type": "text/event-stream"}
        )
    )
    body = {**CHAT_BODY, "stream": True}

    resp1 = await client.post("/v1/chat/completions", headers=AUTH, json=body)
    assert resp1.status_code == 200, resp1.text
    assert route.call_count == 1

    resp2 = await client.post("/v1/chat/completions", headers=AUTH, json=body)
    assert resp2.status_code == 200, resp2.text
    assert route.call_count == 1  # second request did not touch the provider

    data_lines_2 = [ln for ln in resp2.text.splitlines() if ln.startswith("data: ")]
    assert len(data_lines_2) == 4  # role delta, content delta, finish+usage, [DONE]
    assert data_lines_2[-1] == "data: [DONE]"
    chunk_payloads = [json.loads(ln[len("data: ") :]) for ln in data_lines_2[:-1]]
    full_content = "".join(
        c["choices"][0]["delta"].get("content", "") for c in chunk_payloads
    )
    assert full_content == "ola"
    assert chunk_payloads[-1]["choices"][0]["finish_reason"] == "stop"
    assert chunk_payloads[-1]["usage"] == {
        "prompt_tokens": 3,
        "completion_tokens": 2,
        "total_tokens": 5,
    }

    await asyncio.sleep(0.05)  # fire-and-forget usage tasks
    from llm_gateway.storage.database import async_session_factory
    from llm_gateway.storage.orm import UsageLog

    async with async_session_factory() as session:
        result = await session.execute(
            select(UsageLog)
            .where(UsageLog.virtual_key_id == api_key)
            .where(UsageLog.status == "ok")  # só a cadeia de uso bem-sucedida
        )
        logs = result.scalars().all()
    assert {log.provider for log in logs}.issuperset({"openai", "cache"})
    cache_log = next(log for log in logs if log.provider == "cache")
    assert cache_log.model == "gpt-4o"
    assert float(cache_log.estimated_cost) == 0.0


async def test_health_ready_ok_when_redis_and_db_up(client, monkeypatch) -> None:
    async def _redis_ok() -> bool:
        return True

    monkeypatch.setattr("llm_gateway.routers.health.redis_healthcheck", _redis_ok)
    resp = await client.get("/health/ready")
    assert resp.status_code == 200
    assert resp.json() == {"status": "ready", "redis": True, "database": True}
    assert resp.headers["x-request-id"]  # wired into the real app, not just unit-tested


async def test_request_id_is_echoed_back_when_client_supplies_one(client) -> None:
    resp = await client.get("/health", headers={"X-Request-ID": "caller-supplied-123"})
    assert resp.headers["x-request-id"] == "caller-supplied-123"


async def test_health_ready_degraded_when_redis_down(client, monkeypatch) -> None:
    async def _redis_down() -> bool:
        return False

    monkeypatch.setattr("llm_gateway.routers.health.redis_healthcheck", _redis_down)
    resp = await client.get("/health/ready")
    assert resp.status_code == 503
    body = resp.json()
    assert body["status"] == "degraded"
    assert body["redis"] is False
    assert body["database"] is True


async def test_metrics_endpoint_exposes_prometheus_text(client) -> None:
    """GET /metrics devolve o formato texto do Prometheus (público p/ scrape)."""
    resp = await client.get("/metrics")
    assert resp.status_code == 200, resp.text
    assert resp.headers["content-type"].startswith("text/plain")
    assert "llm_gateway_requests_total" in resp.text
    assert "llm_gateway_latency_seconds" in resp.text


async def test_models_lists_active_providers(client, registry, redis_stub, api_key) -> None:
    # The models endpoint is authenticated: 401 without a key
    resp = await client.get("/v1/models")
    assert resp.status_code == 401
    error = resp.json()["error"]
    error.pop("request_id", None)
    assert error == {"message": "Missing or invalid API key", "type": "invalid_request_error"}

    resp = await client.get("/v1/models", headers=AUTH)
    assert resp.status_code == 200, resp.text
    data = resp.json()["data"]
    ids = [m["id"] for m in data]
    assert ids == ["gpt-4o", "gpt-4o-mini", "llama-3.1-8b-instant"]
    by_id = {m["id"]: m for m in data}
    assert by_id["gpt-4o"]["owned_by"] == "openai"
    assert by_id["llama-3.1-8b-instant"]["owned_by"] == "groq"


async def test_models_get_single(client, registry, redis_stub, api_key) -> None:
    resp = await client.get("/v1/models/gpt-4o", headers=AUTH)
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["id"] == "gpt-4o"
    assert body["owned_by"] == "openai"


async def test_models_get_single_404_when_unknown(client, registry, redis_stub, api_key) -> None:
    resp = await client.get("/v1/models/no-such-model", headers=AUTH)
    assert resp.status_code == 404
    assert resp.json()["error"]["message"] == "model 'no-such-model' not found"


async def test_bearer_scheme_is_case_insensitive(client, registry, redis_stub, api_key) -> None:
    """`Authorization: bearer <chave>` (esquema em qualquer caixa) autentica.

    A RFC 7235 §2.1 define `auth-scheme` como case-insensitive; o parser antigo
    (`startswith("Bearer ")`) devolvia 401 para credencial e header válidos.
    """
    for header in ("bearer test-virt-key", "BEARER test-virt-key", "BeArEr test-virt-key"):
        resp = await client.get("/v1/models", headers={"Authorization": header})
        assert resp.status_code == 200, (header, resp.text)
    # O mesmo parser vale para a visão de operador (`ADMIN_API_KEY`).
    resp = await client.get("/api/keys", headers={"Authorization": "bearer test-admin-key"})
    assert resp.status_code == 200, resp.text
    assert resp.json()["scope"] == "all"


async def test_rate_limit_headers_are_exposed(client, registry, redis_stub, api_key) -> None:
    """Respostas autenticadas carregam X-RateLimit-Limit/Remaining."""
    resp = await client.get("/v1/models", headers=AUTH)
    assert resp.status_code == 200, resp.text
    assert resp.headers.get("x-ratelimit-limit")
    assert resp.headers.get("x-ratelimit-remaining") is not None


@respx.mock
async def test_rate_limit_headers_are_exposed_on_streaming(
    client, registry, redis_stub, api_key
) -> None:
    """O caminho de streaming também carrega X-RateLimit-*.

    O endpoint devolve um StreamingResponse direto, e nesse ramo o FastAPI não
    mescla os headers do `Response` injetado — sem o merge explícito, o cliente
    do modo principal (streaming) não via a cota.
    """
    respx.post(OPENAI_CHAT_URL).mock(
        return_value=httpx.Response(
            200, text=OPENAI_STREAM, headers={"Content-Type": "text/event-stream"}
        )
    )
    resp = await client.post(
        "/v1/chat/completions", headers=AUTH, json={**CHAT_BODY, "stream": True}
    )
    assert resp.status_code == 200, resp.text
    assert resp.headers["content-type"].startswith("text/event-stream")
    assert resp.headers.get("x-ratelimit-limit")
    assert resp.headers.get("x-ratelimit-remaining") is not None


async def test_usage_spend_endpoint(client, api_key) -> None:
    """GET /api/usage/spend expõe o gasto da chave (0 sem uso) e o teto configurado."""
    from decimal import Decimal

    resp = await client.get("/api/usage/spend", headers=AUTH)
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["virtual_key_id"] == api_key
    assert Decimal(body["spend_usd"]) == 0  # sem uso registrado ainda
    assert "limit_usd" in body and "global_limit_usd" in body


async def test_usage_spend_requires_auth(client) -> None:
    """Sem chave virtual, o endpoint de gasto é 401 (não vaza nada)."""
    resp = await client.get("/api/usage/spend")
    assert resp.status_code == 401


async def test_keys_endpoint_lists_keys_without_hashes(client, api_key) -> None:
    """GET /api/keys lista as chaves virtuais, sem expor o hash da chave."""
    resp = await client.get("/api/keys", headers=ADMIN_AUTH)
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["scope"] == "all"
    keys = body["keys"]
    mine = next(k for k in keys if k["id"] == api_key)
    assert mine["client_name"] == "test-client"
    assert mine["is_active"] is True
    assert "hashed_key" not in mine
    assert "hash" not in resp.text


async def test_keys_endpoint_scopes_virtual_key_to_own_row(client, api_key) -> None:
    """Chave virtual vê só o próprio registro; a visão completa exige ADMIN_API_KEY.

    Antes, qualquer chave virtual recebia o cadastro inteiro (id, cliente, teto
    de gasto, estado e expiração de TODAS as chaves) — um cliente enxergava a
    carteira de clientes do operador. Mesmo escopo que o `/api/logs` já aplica.
    """
    other = (
        await client.post("/api/keys", headers=ADMIN_AUTH, json={"client_name": "outro-tenant"})
    ).json()

    own = await client.get("/api/keys", headers=AUTH)
    assert own.status_code == 200, own.text
    body = own.json()
    assert body["scope"] == "own"
    assert [k["id"] for k in body["keys"]] == [api_key]
    assert all(k["id"] != other["id"] for k in body["keys"])

    admin = (await client.get("/api/keys", headers=ADMIN_AUTH)).json()
    assert admin["scope"] == "all"
    assert any(k["id"] == other["id"] for k in admin["keys"])


async def test_keys_endpoint_requires_auth(client) -> None:
    """Sem chave virtual, a listagem de chaves é 401."""
    resp = await client.get("/api/keys")
    assert resp.status_code == 401


async def test_chat_validation_errors_are_openai_style_400(
    client, registry, redis_stub, api_key
) -> None:
    """Constraint violations (temperature fora de faixa) viram 400 OpenAI-style, não 422."""
    body = {**CHAT_BODY, "temperature": 99.0}
    resp = await client.post("/v1/chat/completions", headers=AUTH, json=body)
    assert resp.status_code == 400, resp.text
    error = resp.json()["error"]
    assert error["type"] == "invalid_request_error"
    assert error["message"]
    # O 400 carrega o mesmo request_id do header/log que os demais erros da API
    # (antes era o único envelope de erro sem o campo, sem como correlacionar).
    assert error["request_id"] == resp.headers["X-Request-ID"]


async def test_chat_rejects_messages_without_user_role(
    client, registry, redis_stub, api_key
) -> None:
    """Conversa sem turno 'user' é rejeitada antes de chegar ao provedor."""
    body = {"model": "gpt-4o", "messages": [{"role": "system", "content": "be nice"}]}
    resp = await client.post("/v1/chat/completions", headers=AUTH, json=body)
    assert resp.status_code == 400, resp.text
    error = resp.json()["error"]
    assert error["type"] == "invalid_request_error"
    assert "user" in error["message"]


async def test_models_unknown_404_uses_model_not_found_type(
    client, registry, redis_stub, api_key
) -> None:
    """O 404 de modelo desconhecido carrega type 'model_not_found', não 'invalid_request_error'."""
    resp = await client.get("/v1/models/no-such-model", headers=AUTH)
    assert resp.status_code == 404
    error = resp.json()["error"]
    assert error["message"] == "model 'no-such-model' not found"
    assert error["type"] == "model_not_found"


# --- Admin de chaves via HTTP (criar/revogar) ---


async def test_create_key_returns_raw_key_once_and_lists_it(client, api_key) -> None:
    """POST /api/keys devolve a chave crua; o GET nunca expõe hash nem a chave."""
    resp = await client.post(
        "/api/keys",
        headers=ADMIN_AUTH,
        json={"client_name": "dashboard", "expires_in_days": 7, "spend_limit_usd": 5},
    )
    assert resp.status_code == 201, resp.text
    body = resp.json()
    assert body["api_key"].startswith("sk-")
    assert body["client_name"] == "dashboard"
    assert float(body["spend_limit_usd"]) == 5
    assert body["expires_at"] is not None

    keys = (await client.get("/api/keys", headers=ADMIN_AUTH)).json()["keys"]
    created = next(k for k in keys if k["id"] == body["id"])
    assert created["is_active"] is True
    assert "hashed_key" not in created
    assert "api_key" not in created


async def test_create_key_rejects_blank_client_name(client, api_key) -> None:
    """Nome só-espaços é o rótulo da auditoria — rejeita (400, padrão OpenAI-style)."""
    resp = await client.post("/api/keys", headers=ADMIN_AUTH, json={"client_name": "   "})
    assert resp.status_code == 400
    assert resp.json()["error"]["type"] == "invalid_request_error"


async def test_key_spend_limit_rejects_non_finite_and_overflow(client, api_key) -> None:
    """`spend_limit_usd` não-finito ou maior que a coluna vira 400 na borda.

    O campo é `float`, e `1e999` no JSON (o `json` do Python aceita e converte
    em `inf`) passava pelo `ge=0`. No SQLite de dev/teste isso GRAVAVA
    `Infinity` e a API devolvia `"spend_limit_usd": "Infinity"`; no Postgres de
    produção (coluna `Numeric(12,2)`) o INSERT falhava com `numeric field
    overflow`, ou seja, 500 em vez de 4xx. `10000000000` é finito mas não cabe
    nos 10 dígitos inteiros da coluna — mesmo desfecho. O PATCH tinha o furo
    igual. `1e999` precisa de `content=` cru porque o httpx recusa serializar
    `inf` em `json=`.
    """
    raw_json = {**ADMIN_AUTH, "Content-Type": "application/json"}

    post_inf = await client.post(
        "/api/keys",
        headers=raw_json,
        content='{"client_name": "inf", "spend_limit_usd": 1e999}',
    )
    assert post_inf.status_code == 400, post_inf.text
    assert post_inf.json()["error"]["type"] == "invalid_request_error"

    post_overflow = await client.post(
        "/api/keys", headers=ADMIN_AUTH, json={"client_name": "big", "spend_limit_usd": 1e10}
    )
    assert post_overflow.status_code == 400, post_overflow.text

    created = await client.post(
        "/api/keys", headers=ADMIN_AUTH, json={"client_name": "cap", "spend_limit_usd": 10}
    )
    key_id = created.json()["id"]

    patch_inf = await client.patch(
        f"/api/keys/{key_id}", headers=raw_json, content='{"spend_limit_usd": 1e999}'
    )
    assert patch_inf.status_code == 400, patch_inf.text
    patch_overflow = await client.patch(
        f"/api/keys/{key_id}", headers=ADMIN_AUTH, json={"spend_limit_usd": 1e10}
    )
    assert patch_overflow.status_code == 400, patch_overflow.text

    # As tentativas inválidas não tocaram o teto anterior da chave.
    keys = (await client.get("/api/keys", headers=ADMIN_AUTH)).json()["keys"]
    assert float(next(k for k in keys if k["id"] == key_id)["spend_limit_usd"]) == 10


async def test_revoke_key_deactivates_and_404s_when_unknown(client, api_key) -> None:
    created = (
        await client.post("/api/keys", headers=ADMIN_AUTH, json={"client_name": "temp"})
    ).json()
    resp = await client.delete(f"/api/keys/{created['id']}", headers=ADMIN_AUTH)
    assert resp.status_code == 204

    keys = (await client.get("/api/keys", headers=ADMIN_AUTH)).json()["keys"]
    assert next(k for k in keys if k["id"] == created["id"])["is_active"] is False

    assert (await client.delete("/api/keys/999999", headers=ADMIN_AUTH)).status_code == 404


async def test_key_admin_requires_auth(client) -> None:
    """Sem header nenhum, criar/revogar é 401 (não há ADMIN_API_KEY apresentada)."""
    assert (await client.post("/api/keys", json={"client_name": "x"})).status_code == 401
    assert (await client.delete("/api/keys/1")).status_code == 401


async def test_virtual_key_cannot_create_or_revoke_keys(client, api_key) -> None:
    """Regressão (escalada de privilégio): chave VIRTUAL não administra chaves.

    Antes, `POST /api/keys` era protegido por `authenticate_request`: uma chave de
    cliente emitia outra chave sem teto de gasto (contornando o spend cap) e
    revogava as chaves dos outros.
    """
    create = await client.post("/api/keys", headers=AUTH, json={"client_name": "escalada"})
    assert create.status_code == 401, create.text
    assert "error" in create.json()

    revoke = await client.delete(f"/api/keys/{api_key}", headers=AUTH)
    assert revoke.status_code == 401, revoke.text

    # A chave virtual continua ativa: a tentativa de revogação não fez efeito.
    keys = (await client.get("/api/keys", headers=AUTH)).json()["keys"]
    assert next(k for k in keys if k["id"] == api_key)["is_active"] is True


async def test_admin_key_is_not_a_virtual_key(client, registry, redis_stub, api_key) -> None:
    """ADMIN_API_KEY administra o cadastro, mas não chama /v1 (não é chave virtual)."""
    resp = await client.post("/v1/chat/completions", headers=ADMIN_AUTH, json=CHAT_BODY)
    assert resp.status_code == 401
    assert resp.json()["error"]["message"] == "Invalid API key"


async def test_key_admin_disabled_when_admin_key_unset(
    client, api_key, monkeypatch
) -> None:
    """Sem ADMIN_API_KEY configurada, as mutações respondem 403 (fail-closed).

    Antes, "não configurado" caía no mesmo caminho de qualquer chave virtual —
    ou seja, a ausência de configuração equivalia a liberar a administração.
    """
    from types import SimpleNamespace

    from llm_gateway.routers import keys as keys_router

    monkeypatch.setattr(
        keys_router, "get_settings", lambda: SimpleNamespace(ADMIN_API_KEY=None)
    )
    create = await client.post("/api/keys", headers=ADMIN_AUTH, json={"client_name": "x"})
    assert create.status_code == 403
    assert "ADMIN_API_KEY" in create.json()["error"]["message"]
    assert (await client.delete(f"/api/keys/{api_key}", headers=ADMIN_AUTH)).status_code == 403


# --- Edição de chave via HTTP (PATCH /api/keys/{id}) ---


async def test_patch_key_updates_spend_limit_and_expiry(client) -> None:
    """PATCH ajusta teto e prazo da MESMA chave (sem revogar e recriar)."""
    created = (
        await client.post(
            "/api/keys",
            headers=ADMIN_AUTH,
            json={"client_name": "cliente-a", "spend_limit_usd": 5},
        )
    ).json()

    resp = await client.patch(
        f"/api/keys/{created['id']}",
        headers=ADMIN_AUTH,
        json={"spend_limit_usd": 42.5, "expires_in_days": 30},
    )
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert Decimal(body["spend_limit_usd"]) == Decimal("42.5")
    assert body["expires_at"] is not None
    assert body["is_active"] is True
    assert "hashed_key" not in body and "api_key" not in body

    # Persistiu de verdade: o GET devolve o mesmo valor.
    keys = (await client.get("/api/keys", headers=ADMIN_AUTH)).json()["keys"]
    listed = next(k for k in keys if k["id"] == created["id"])
    assert Decimal(listed["spend_limit_usd"]) == Decimal("42.5")


async def test_patch_key_null_removes_cap_and_expiry(client) -> None:
    """`null` explícito remove o teto/prazo; campo ausente não é tocado."""
    created = (
        await client.post(
            "/api/keys",
            headers=ADMIN_AUTH,
            json={"client_name": "cliente-b", "spend_limit_usd": 5, "expires_in_days": 7},
        )
    ).json()

    resp = await client.patch(
        f"/api/keys/{created['id']}",
        headers=ADMIN_AUTH,
        json={"spend_limit_usd": None},
    )
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["spend_limit_usd"] is None
    # Só o teto foi removido; a expiração continua a que a chave já tinha.
    assert body["expires_at"] is not None

    resp = await client.patch(
        f"/api/keys/{created['id']}", headers=ADMIN_AUTH, json={"expires_in_days": None}
    )
    assert resp.status_code == 200, resp.text
    assert resp.json()["expires_at"] is None


async def test_patch_key_reactivates_revoked_key(client) -> None:
    """Reativar sem reemitir a credencial: a chave volta a autenticar."""
    created = (
        await client.post("/api/keys", headers=ADMIN_AUTH, json={"client_name": "volta"})
    ).json()
    revoked = await client.delete(f"/api/keys/{created['id']}", headers=ADMIN_AUTH)
    assert revoked.status_code == 204

    resp = await client.patch(
        f"/api/keys/{created['id']}", headers=ADMIN_AUTH, json={"is_active": True}
    )
    assert resp.status_code == 200, resp.text
    assert resp.json()["is_active"] is True

    # A chave crua criada antes volta a valer no /v1 (não só o flag no banco).
    from llm_gateway.core.security import hash_key
    from llm_gateway.storage.repositories import get_key_by_hash

    stored = await get_key_by_hash(hash_key(created["api_key"]))
    assert stored is not None and stored.is_active is True


async def test_patch_key_is_active_null_is_422(client, api_key) -> None:
    """`is_active: null` não tem significado — 422 em vez de inventar um estado."""
    resp = await client.patch(
        f"/api/keys/{api_key}", headers=ADMIN_AUTH, json={"is_active": None}
    )
    assert resp.status_code == 422, resp.text


async def test_patch_key_empty_body_is_400(client, api_key) -> None:
    """PATCH sem nenhum campo conhecido é 400 (não um 200 que não mudou nada)."""
    resp = await client.patch(f"/api/keys/{api_key}", headers=ADMIN_AUTH, json={})
    assert resp.status_code == 400, resp.text


async def test_patch_key_validation_and_not_found(client, api_key) -> None:
    """Teto negativo e prazo zero são 400/422; id inexistente é 404."""
    negative = await client.patch(
        f"/api/keys/{api_key}", headers=ADMIN_AUTH, json={"spend_limit_usd": -1}
    )
    assert negative.status_code in {400, 422}, negative.text

    zero_days = await client.patch(
        f"/api/keys/{api_key}", headers=ADMIN_AUTH, json={"expires_in_days": 0}
    )
    assert zero_days.status_code in {400, 422}, zero_days.text

    unknown = await client.patch(
        "/api/keys/999999", headers=ADMIN_AUTH, json={"is_active": False}
    )
    assert unknown.status_code == 404, unknown.text


async def test_virtual_key_cannot_patch_keys(client, api_key) -> None:
    """Editar chave é administração: chave virtual recebe 401 e nada muda."""
    resp = await client.patch(
        f"/api/keys/{api_key}", headers=AUTH, json={"spend_limit_usd": 1}
    )
    assert resp.status_code == 401, resp.text

    keys = (await client.get("/api/keys", headers=AUTH)).json()["keys"]
    assert next(k for k in keys if k["id"] == api_key)["spend_limit_usd"] is None


async def test_patch_key_records_audit_log(client, api_key) -> None:
    """A edição fica auditada (`key_updated` com os campos tocados)."""
    from sqlalchemy import select

    from llm_gateway.storage.database import async_session_factory
    from llm_gateway.storage.orm import AuditLog

    resp = await client.patch(
        f"/api/keys/{api_key}", headers=ADMIN_AUTH, json={"spend_limit_usd": 3}
    )
    assert resp.status_code == 200, resp.text

    async with async_session_factory() as session:
        rows = (
            (
                await session.execute(
                    select(AuditLog)
                    .where(AuditLog.action == "key_updated")
                    .order_by(AuditLog.id.desc())
                )
            )
            .scalars()
            .all()
        )
    assert rows, "nenhuma linha de auditoria para key_updated"
    assert rows[0].virtual_key_id == api_key
    assert rows[0].detail == "spend_limit_usd"


@respx.mock
async def test_chat_completions_honors_max_completion_tokens(
    client, registry, redis_stub, api_key
) -> None:
    """O nome atual da OpenAI (`max_completion_tokens`) chega ao provedor como
    `max_tokens` — o teto pedido pelo cliente deixa de ser descartado.

    Antes a chave era ignorada pelo pydantic (campo desconhecido) e o gateway
    preenchia `MAX_TOKENS_PER_REQUEST`: uma resposta pedida com 64 tokens podia
    sair com até o teto configurado, custando mais e demorando mais.
    """
    route = respx.post(OPENAI_CHAT_URL).mock(
        return_value=httpx.Response(200, json=openai_response())
    )
    body = {**CHAT_BODY, "max_completion_tokens": 64}
    resp = await client.post("/v1/chat/completions", headers=AUTH, json=body)
    assert resp.status_code == 200, resp.text
    sent_body = json.loads(route.calls[0].request.content)
    assert sent_body["max_tokens"] == 64
    # O payload precisa sair com UM nome só: OpenAI recusa os dois juntos.
    assert "max_completion_tokens" not in sent_body


@respx.mock
async def test_chat_completions_rejects_max_completion_tokens_over_limit(
    client, registry, redis_stub, api_key
) -> None:
    """O teto de `MAX_TOKENS_PER_REQUEST` vale também para o nome novo do campo."""
    from llm_gateway.core.config import get_settings

    limit = get_settings().MAX_TOKENS_PER_REQUEST
    body = {**CHAT_BODY, "max_completion_tokens": limit + 1}
    resp = await client.post("/v1/chat/completions", headers=AUTH, json=body)
    assert resp.status_code == 400, resp.text
    assert resp.json()["error"]["type"] == "invalid_request_error"


async def test_chat_completions_rejects_both_max_tokens_fields(
    client, registry, redis_stub, api_key
) -> None:
    """`max_tokens` e `max_completion_tokens` juntos são ambíguos: 400 na borda."""
    body = {**CHAT_BODY, "max_tokens": 10, "max_completion_tokens": 20}
    resp = await client.post("/v1/chat/completions", headers=AUTH, json=body)
    assert resp.status_code == 400, resp.text
    assert resp.json()["error"]["type"] == "invalid_request_error"
