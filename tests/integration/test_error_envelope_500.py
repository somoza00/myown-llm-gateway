"""Unhandled exceptions keep the API's OpenAI-style error envelope (500 JSON)."""

from __future__ import annotations

import httpx
import pytest
from fastapi import FastAPI

HEADER = "X-Request-ID"


def _client(app: FastAPI) -> httpx.AsyncClient:
    """ASGI client que NÃO re-levanta a exceção: queremos ver a resposta de 500."""
    transport = httpx.ASGITransport(app=app, raise_app_exceptions=False)
    return httpx.AsyncClient(transport=transport, base_url="http://test")


async def test_unhandled_exception_returns_json_envelope(app: FastAPI) -> None:
    """Exceção inesperada vira 500 JSON com type/message/request_id — sem vazar o erro."""

    @app.get("/_boom")
    async def _boom() -> None:  # pragma: no cover - rota só existe neste teste
        raise RuntimeError("postgresql://gateway:senha-real@db:5432/llm_gateway caiu")

    async with _client(app) as client:
        response = await client.get("/_boom")

    assert response.status_code == 500
    assert response.headers["content-type"].startswith("application/json")
    error = response.json()["error"]
    assert error["type"] == "internal_error"
    # Mensagem fixa: o detalhe da exceção fica no log, nunca no corpo.
    assert error["message"] == "Internal server error"
    assert "senha-real" not in response.text
    # request_id no corpo E no header: é o que correlaciona com a linha de log.
    assert error["request_id"] == response.headers[HEADER]
    assert error["request_id"]


async def test_unhandled_exception_reuses_client_request_id(app: FastAPI) -> None:
    """O `X-Request-ID` válido do cliente é reaproveitado no 500 (correlação)."""

    @app.get("/_boom")
    async def _boom() -> None:  # pragma: no cover - rota só existe neste teste
        raise ValueError("falha inesperada")

    async with _client(app) as client:
        response = await client.get("/_boom", headers={HEADER: "cliente-123"})

    assert response.status_code == 500
    assert response.json()["error"]["request_id"] == "cliente-123"
    assert response.headers[HEADER] == "cliente-123"


async def test_unhandled_exception_generates_id_when_client_id_is_invalid(app: FastAPI) -> None:
    """Um `X-Request-ID` inutilizável (charset livre) é trocado por um id nosso."""

    @app.get("/_boom")
    async def _boom() -> None:  # pragma: no cover - rota só existe neste teste
        raise RuntimeError("falha inesperada")

    async with _client(app) as client:
        response = await client.get("/_boom", headers={HEADER: "id com espacos"})

    assert response.status_code == 500
    generated = response.json()["error"]["request_id"]
    assert generated != "id com espacos"
    assert len(generated) == 36  # uuid4


@pytest.mark.parametrize(
    ("headers", "expected"),
    [({}, "internal_error"), ({"Accept": "text/plain"}, "internal_error")],
)
async def test_internal_error_envelope_is_stable_across_accept_headers(
    app: FastAPI, headers: dict[str, str], expected: str
) -> None:
    """O formato do 500 não depende do que o cliente pede em `Accept`."""

    @app.get("/_boom")
    async def _boom() -> None:  # pragma: no cover - rota só existe neste teste
        raise RuntimeError("falha inesperada")

    async with _client(app) as client:
        response = await client.get("/_boom", headers=headers)

    assert response.status_code == 500
    assert response.json()["error"]["type"] == expected
