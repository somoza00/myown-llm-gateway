"""Unit tests for the gateway orchestrator, focused on in-flight request coalescing
("single-flight"): concurrent cache-miss requests for the same body must not each
trigger their own provider call.
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from decimal import Decimal

import httpx
import pytest

from llm_gateway.core.exceptions import NoProviderAvailableError, ProviderError
from llm_gateway.models.api import ChatMessage, ChatRequest, ChatResponse, ChatResponseChoice, Usage
from llm_gateway.models.provider import ModelPricing, ProviderConfig
from llm_gateway.providers.base import BaseProvider
from llm_gateway.providers.factory import ProviderRegistry
from llm_gateway.services import gateway

REQUEST = ChatRequest(model="m", messages=[{"role": "user", "content": "hi"}])


def make_response() -> ChatResponse:
    return ChatResponse(
        id="msg-1",
        created=1,
        model="m",
        choices=[ChatResponseChoice(message=ChatMessage(role="assistant", content="ok"))],
        usage=Usage(prompt_tokens=1, completion_tokens=1, total_tokens=2),
    )


class SlowStubProvider(BaseProvider):
    """Provider whose chat_completion blocks on an Event until released, or raises."""

    def __init__(self, outcome: ChatResponse | Exception, *, release: asyncio.Event) -> None:
        config = ProviderConfig(name="openai", base_url="https://fake/v1", supported_models=["m"])
        super().__init__(config, httpx.AsyncClient())
        self.outcome = outcome
        self.release = release
        self.calls = 0

    async def chat_completion(self, request: ChatRequest) -> ChatResponse:
        self.calls += 1
        await self.release.wait()
        if isinstance(self.outcome, Exception):
            raise self.outcome
        return self.outcome

    async def stream_chat_completion(self, request: ChatRequest) -> AsyncIterator[str]:
        raise AssertionError("streaming is not used in gateway tests")
        yield ""  # pragma: no cover - unreachable, satisfies the generator signature


async def test_single_request_calls_provider_once_and_caches(redis_stub) -> None:
    provider = SlowStubProvider(make_response(), release=asyncio.Event())
    provider.release.set()
    registry = ProviderRegistry([provider], httpx.AsyncClient())

    response = await gateway.handle_chat_completion(REQUEST, registry, virtual_key_id=1)

    assert response.choices[0].message.content == "ok"
    assert provider.calls == 1
    assert gateway._inflight == {}


async def test_concurrent_identical_misses_coalesce_into_one_provider_call(redis_stub) -> None:
    release = asyncio.Event()
    provider = SlowStubProvider(make_response(), release=release)
    registry = ProviderRegistry([provider], httpx.AsyncClient())

    leader = asyncio.create_task(
        gateway.handle_chat_completion(REQUEST, registry, virtual_key_id=1)
    )
    await asyncio.sleep(0)  # let the leader run up to the blocked provider call
    assert provider.calls == 1

    follower = asyncio.create_task(
        gateway.handle_chat_completion(REQUEST, registry, virtual_key_id=1)
    )
    await asyncio.sleep(0)  # let the follower find the in-flight future and start waiting

    release.set()
    leader_response, follower_response = await asyncio.gather(leader, follower)

    assert provider.calls == 1  # the follower never called the provider itself
    assert leader_response == follower_response
    assert gateway._inflight == {}  # cleaned up after completion


async def test_different_namespaces_do_not_coalesce(redis_stub) -> None:
    """Single-flight is scoped per virtual key: different keys must not share
    an in-flight provider call (they're separate cache namespaces)."""
    release = asyncio.Event()
    provider = SlowStubProvider(make_response(), release=release)
    registry = ProviderRegistry([provider], httpx.AsyncClient())

    leader = asyncio.create_task(
        gateway.handle_chat_completion(REQUEST, registry, virtual_key_id=1)
    )
    await asyncio.sleep(0)
    follower = asyncio.create_task(
        gateway.handle_chat_completion(REQUEST, registry, virtual_key_id=2)
    )
    await asyncio.sleep(0)

    release.set()
    await asyncio.gather(leader, follower)

    assert provider.calls == 2  # distinct namespaces each triggered their own call
    assert gateway._inflight == {}


async def test_concurrent_misses_both_see_the_same_failure(redis_stub) -> None:
    release = asyncio.Event()
    provider = SlowStubProvider(ProviderError("boom", provider="openai"), release=release)
    registry = ProviderRegistry([provider], httpx.AsyncClient())

    leader = asyncio.create_task(
        gateway.handle_chat_completion(REQUEST, registry, virtual_key_id=1)
    )
    await asyncio.sleep(0)
    follower = asyncio.create_task(
        gateway.handle_chat_completion(REQUEST, registry, virtual_key_id=1)
    )
    await asyncio.sleep(0)

    release.set()
    results = await asyncio.gather(leader, follower, return_exceptions=True)

    assert provider.calls == 1
    assert all(isinstance(r, NoProviderAvailableError) for r in results)
    # A failed leader must not leave a permanently-stuck entry behind.
    assert gateway._inflight == {}


async def test_inflight_entry_is_cleared_after_failure_so_retries_reach_the_provider(
    redis_stub,
) -> None:
    release = asyncio.Event()
    release.set()
    failing_provider = SlowStubProvider(ProviderError("boom", provider="openai"), release=release)
    registry = ProviderRegistry([failing_provider], httpx.AsyncClient())

    with pytest.raises(NoProviderAvailableError):
        await gateway.handle_chat_completion(REQUEST, registry, virtual_key_id=1)

    assert failing_provider.calls == 1
    assert gateway._inflight == {}

    with pytest.raises(NoProviderAvailableError):
        await gateway.handle_chat_completion(REQUEST, registry, virtual_key_id=1)

    assert failing_provider.calls == 2  # the second attempt reached the provider again


async def test_gateway_prices_by_requested_not_echoed_model(monkeypatch, redis_stub) -> None:
    """Non-streaming precifica pelo modelo requisitado (estável), não pelo ecoado.

    Provedor devolve `response.model="alias"` (sem preço na tabela) para um
    request `gpt-4o` (com preço). Se o cálculo usasse `response.model`, o custo
    sairia $0.00; deve sair o preço de `gpt-4o`.
    """
    config = ProviderConfig(
        name="openai",
        base_url="https://fake/v1",
        supported_models=["gpt-4o"],
        model_pricing={
            "gpt-4o": ModelPricing(input_cost_per_1m=1_000_000, output_cost_per_1m=2_000_000)
        },
    )
    reply = ChatResponse(
        id="x",
        created=1,
        model="alias",  # provedor ecoa um nome sem preço configurado
        choices=[ChatResponseChoice(message=ChatMessage(role="assistant", content="ok"))],
        usage=Usage(prompt_tokens=1, completion_tokens=1, total_tokens=2),
    )

    class EchoProvider(BaseProvider):
        calls = 0

        def __init__(self) -> None:
            super().__init__(config, httpx.AsyncClient())

        async def chat_completion(self, request: ChatRequest) -> ChatResponse:
            self.calls += 1
            return reply

        async def stream_chat_completion(self, request: ChatRequest) -> AsyncIterator[str]:
            raise AssertionError("streaming not used here")
            yield ""  # pragma: no cover

    registry = ProviderRegistry([EchoProvider()], httpx.AsyncClient())

    seen: dict[str, Decimal] = {}

    async def fake_persist(record) -> None:
        seen["cost"] = record.estimated_cost

    monkeypatch.setattr(gateway, "persist_usage", fake_persist)

    req = ChatRequest(model="gpt-4o", messages=[ChatMessage(role="user", content="hi")])
    await gateway.handle_chat_completion(req, registry, virtual_key_id=1)
    await asyncio.gather(*list(gateway._background_tasks))

    # custo esperado = input 1e6 * 1/1e6 + output 2e6 * 1/1e6 = 3 (preço de gpt-4o)
    assert seen["cost"] == Decimal("3")


async def test_lock_held_by_other_replica_falls_back_to_provider(
    redis_stub, monkeypatch
) -> None:
    """Se outra réplica segura o lock e nada chega ao cache, calcula localmente."""
    async def _no_wait(cache_key, *, timeout_s=2.0):
        return None

    monkeypatch.setattr(gateway.cache_service, "wait_for_result", _no_wait)
    release = asyncio.Event()
    release.set()
    provider = SlowStubProvider(make_response(), release=release)
    registry = ProviderRegistry([provider], httpx.AsyncClient())

    key = gateway.cache_service.build_cache_key(REQUEST, namespace=1)
    redis_stub.store[f"lock:{key}"] = "outra-replica"  # lock preso por outra réplica

    response = await gateway.handle_chat_completion(REQUEST, registry, virtual_key_id=1)
    assert response.choices[0].message.content == "ok"
    assert provider.calls == 1  # caiu no provider (fallback), não travou


async def test_two_leaders_for_same_key_do_not_crash_on_inflight_cleanup(
    redis_stub, monkeypatch
) -> None:
    """Regressão: dois "líderes" para o MESMO cache key (nenhum obtém o lock Redis
    e o wait estoura) registravam cada um um future em `_inflight`; o `del`
    incondicional no finally do segundo dava KeyError → 500 cru."""
    gate = asyncio.Event()
    lock_calls = {"n": 0}

    async def _gated_lock(cache_key, *, ttl_seconds=None):
        # O 1º request segura o loop no gate (já passou pela checagem de
        # `_inflight` sem ter registrado o future); o 2º recebe None na hora —
        # é a janela em que os dois viram "líderes".
        lock_calls["n"] += 1
        if lock_calls["n"] == 1:
            await gate.wait()
        return None

    async def _no_wait(cache_key, *, timeout_s=2.0):
        return None

    monkeypatch.setattr(gateway.cache_service, "acquire_lock", _gated_lock)
    monkeypatch.setattr(gateway.cache_service, "wait_for_result", _no_wait)

    release = asyncio.Event()
    provider = SlowStubProvider(make_response(), release=release)
    registry = ProviderRegistry([provider], httpx.AsyncClient())

    first = asyncio.create_task(
        gateway.handle_chat_completion(REQUEST, registry, virtual_key_id=1)
    )
    await asyncio.sleep(0)  # first para no gate, ANTES de registrar o future
    second = asyncio.create_task(
        gateway.handle_chat_completion(REQUEST, registry, virtual_key_id=1)
    )
    await asyncio.sleep(0)  # second passa por _inflight (vazio) e registra o seu

    gate.set()
    await asyncio.sleep(0)  # first retoma e sobrescreve _inflight com o futuro dele
    release.set()
    results = await asyncio.gather(first, second, return_exceptions=True)

    assert not any(isinstance(r, Exception) for r in results), results
    assert all(r.choices[0].message.content == "ok" for r in results)
    assert gateway._inflight == {}


async def test_lock_ttl_covers_the_whole_upstream_call(redis_stub, monkeypatch) -> None:
    """Regressão: o TTL do lock de single-flight era fixo em 10s, menor que o
    timeout do provedor (30s default).

    Numa chamada de LLM mais lenta que 10s — o caso comum — o lock expirava com
    o líder AINDA esperando o provedor; a réplica seguinte encontrava o lock
    "livre" e pagava a mesma chamada de novo. O TTL agora é o pior caso da
    cadeia de fallback (soma dos timeouts) + folga.
    """
    captured: dict[str, float | None] = {}
    real_acquire = gateway.cache_service.acquire_lock

    async def _spy(cache_key, *, ttl_seconds=None):
        captured["ttl"] = ttl_seconds
        return await real_acquire(cache_key, ttl_seconds=ttl_seconds)

    monkeypatch.setattr(gateway.cache_service, "acquire_lock", _spy)

    release = asyncio.Event()
    release.set()
    registry = ProviderRegistry(
        [SlowStubProvider(make_response(), release=release)], httpx.AsyncClient()
    )

    await gateway.handle_chat_completion(REQUEST, registry, virtual_key_id=1)

    # ProviderConfig.timeout default = 30s, uma única rota possível para "m".
    assert captured["ttl"] == pytest.approx(30.0 + gateway._LOCK_TTL_GRACE_SECONDS)
    # E o lock foi liberado ao fim (não fica preso pelo TTL longo).
    key = gateway.cache_service.build_cache_key(REQUEST, namespace=1)
    assert await redis_stub.get(f"lock:{key}") is None

async def test_cache_is_written_before_the_lock_is_released(redis_stub, monkeypatch) -> None:
    """Regressão: o lock cross-réplica era liberado ANTES da escrita no cache.

    A ordem antiga era `release_lock` no `finally` e `cache_service.set` só
    depois. Na janela entre os dois, outra réplica adquiria o lock, não achava
    nada em `wait_for_result` e chamava o provedor de novo para o MESMO prompt
    — o custo dobrado que o single-flight existe para evitar. Com a escrita
    antes do release, quem pegar o lock em seguida já encontra o resultado.
    """
    key = gateway.cache_service.build_cache_key(REQUEST, namespace=1)
    events: list[str] = []
    cached_at_release: dict[str, object] = {}

    real_set = gateway.cache_service.set
    real_release = gateway.cache_service.release_lock

    async def _spy_set(cache_key, value):
        events.append("set")
        await real_set(cache_key, value)

    async def _spy_release(cache_key, token):
        events.append("release")
        # Estado do cache no instante em que o lock deixa de ser nosso.
        cached_at_release["value"] = await redis_stub.get(key)
        await real_release(cache_key, token)

    monkeypatch.setattr(gateway.cache_service, "set", _spy_set)
    monkeypatch.setattr(gateway.cache_service, "release_lock", _spy_release)

    release = asyncio.Event()
    release.set()
    registry = ProviderRegistry(
        [SlowStubProvider(make_response(), release=release)], httpx.AsyncClient()
    )

    await gateway.handle_chat_completion(REQUEST, registry, virtual_key_id=1)

    assert events == ["set", "release"], "o cache deve ser gravado antes de soltar o lock"
    assert cached_at_release["value"] is not None, "lock livre com cache vazio duplica a chamada"


async def test_follower_is_released_when_leader_is_cancelled(redis_stub) -> None:
    """Regressão: líder cancelado deixava os followers pendurados para sempre.

    `CancelledError` NÃO herda de `Exception` (desde o Python 3.8), então o
    `except Exception` do single-flight não resolvia o future quando o request
    líder era cancelado (cliente desconectou, shutdown do servidor, timeout do
    ASGI). Quem já estava no `await inflight` — todo request idêntico coalescido
    no MESMO cache key — esperava um future que ninguém mais resolveria, sem
    timeout, até o cliente desistir da conexão.
    """
    release = asyncio.Event()
    provider = SlowStubProvider(make_response(), release=release)
    registry = ProviderRegistry([provider], httpx.AsyncClient())

    leader = asyncio.create_task(
        gateway.handle_chat_completion(REQUEST, registry, virtual_key_id=1)
    )
    await asyncio.sleep(0)  # líder está dentro da chamada ao provedor
    assert provider.calls == 1
    follower = asyncio.create_task(
        gateway.handle_chat_completion(REQUEST, registry, virtual_key_id=1)
    )
    await asyncio.sleep(0)  # follower achou o future em `_inflight` e está esperando

    leader.cancel()
    with pytest.raises(asyncio.CancelledError):
        await leader

    # Sem a correção este await nunca retorna (o wait_for estoura com 1s).
    with pytest.raises(ProviderError):
        await asyncio.wait_for(follower, timeout=1.0)
    assert provider.calls == 1  # o follower não repetiu a chamada ao provedor
    assert gateway._inflight == {}


async def test_cancelled_follower_does_not_break_the_leader(redis_stub) -> None:
    """Regressão: follower cancelado cancelava o future COMPARTILHADO.

    `await inflight` propaga o cancelamento da task que espera para o Future
    aguardado. Então um cliente que desconecta (ou o timeout do ASGI) no meio
    do single-flight cancelava o future de TODOS — e o líder, que tinha a
    resposta do provedor na mão, estourava `InvalidStateError` no `set_result`
    e devolvia 500. Com `asyncio.shield` no follower, o cancelamento fica só
    com quem cancelou.
    """
    release = asyncio.Event()
    provider = SlowStubProvider(make_response(), release=release)
    registry = ProviderRegistry([provider], httpx.AsyncClient())

    leader = asyncio.create_task(
        gateway.handle_chat_completion(REQUEST, registry, virtual_key_id=1)
    )
    await asyncio.sleep(0)  # líder está dentro da chamada ao provedor
    follower = asyncio.create_task(
        gateway.handle_chat_completion(REQUEST, registry, virtual_key_id=1)
    )
    await asyncio.sleep(0)  # follower está no `await inflight`

    follower.cancel()  # cliente do follower desconectou
    with pytest.raises(asyncio.CancelledError):
        await follower

    release.set()
    response = await asyncio.wait_for(leader, timeout=1.0)
    assert response.choices[0].message.content == "ok"
    assert provider.calls == 1  # o cancelamento do follower não duplicou a chamada
    assert gateway._inflight == {}


async def test_inflight_future_cancelled_by_someone_else_does_not_crash_the_leader(
    redis_stub,
) -> None:
    """Future compartilhado cancelado por fora (shutdown, cancelamento direto):
    resolver o future vira no-op em vez de `InvalidStateError` → 500 no líder,
    que já tem a resposta do provedor."""
    release = asyncio.Event()
    provider = SlowStubProvider(make_response(), release=release)
    registry = ProviderRegistry([provider], httpx.AsyncClient())

    leader = asyncio.create_task(
        gateway.handle_chat_completion(REQUEST, registry, virtual_key_id=1)
    )
    await asyncio.sleep(0)
    key = gateway.cache_service.build_cache_key(REQUEST, namespace=1)
    gateway._inflight[key].cancel()
    release.set()

    response = await asyncio.wait_for(leader, timeout=1.0)
    assert response.choices[0].message.content == "ok"
    assert gateway._inflight == {}


async def test_result_is_resolved_before_the_lock_is_released(redis_stub, monkeypatch) -> None:
    """Regressão: um cancelamento durante a liberação do lock (no `finally`)
    propagava antes do `future.set_result` (que ficava DEPOIS do finally) e
    deixava todo follower coalescido esperando para sempre."""

    async def _cancelled_release(cache_key: str, token: str) -> None:
        raise asyncio.CancelledError()

    monkeypatch.setattr(gateway.cache_service, "release_lock", _cancelled_release)

    release = asyncio.Event()
    provider = SlowStubProvider(make_response(), release=release)
    registry = ProviderRegistry([provider], httpx.AsyncClient())

    leader = asyncio.create_task(
        gateway.handle_chat_completion(REQUEST, registry, virtual_key_id=1)
    )
    await asyncio.sleep(0)
    follower = asyncio.create_task(
        gateway.handle_chat_completion(REQUEST, registry, virtual_key_id=1)
    )
    await asyncio.sleep(0)

    release.set()
    with pytest.raises(asyncio.CancelledError):
        await leader
    # Sem a correção este await nunca retorna (o wait_for estoura em 1s).
    response = await asyncio.wait_for(follower, timeout=1.0)
    assert response.choices[0].message.content == "ok"
    assert provider.calls == 1
    assert gateway._inflight == {}
