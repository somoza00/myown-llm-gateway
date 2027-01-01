"""Testes do MaxBodySizeMiddleware — corte por bytes no nível ASGI, antes do parse.

Os limites de campo do Pydantic só rodam após o body inteiro ser lido; estes
testes cobrem o corte antecipado (Content-Length e chunked) e o fio do app.
"""

from __future__ import annotations

from collections.abc import AsyncIterator

from httpx import ASGITransport, AsyncClient
from starlette.applications import Starlette
from starlette.middleware import Middleware
from starlette.requests import Request
from starlette.responses import JSONResponse
from starlette.routing import Route

from llm_gateway.core.body_limit import MaxBodySizeMiddleware
from llm_gateway.core.config import get_settings
from llm_gateway.main import create_app


async def _echo(request: Request) -> JSONResponse:
    body = await request.body()
    return JSONResponse({"len": len(body)})


def _build_app(max_bytes: int) -> Starlette:
    return Starlette(
        routes=[Route("/echo", _echo, methods=["POST"])],
        middleware=[Middleware(MaxBodySizeMiddleware, max_bytes=max_bytes)],
    )


async def test_allows_body_within_limit() -> None:
    app = _build_app(max_bytes=1_000)
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        response = await client.post("/echo", content=b"x" * 10)
    assert response.status_code == 200
    assert response.json() == {"len": 10}


async def test_rejects_oversized_body_via_content_length() -> None:
    """Body com Content-Length acima do limite é cortado sem nem ser lido."""
    app = _build_app(max_bytes=10)
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        response = await client.post("/echo", content=b"x" * 100)
    assert response.status_code == 413
    assert response.json()["error"]["type"] == "invalid_request_error"


async def test_rejects_oversized_chunked_body_without_content_length() -> None:
    """Sem Content-Length (chunked), o corte vem da contagem durante o streaming."""

    async def body_gen() -> AsyncIterator[bytes]:
        yield b"x" * 5
        yield b"x" * 5
        yield b"x" * 5  # total 15 > max_bytes=10

    app = _build_app(max_bytes=10)
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        response = await client.post("/echo", content=body_gen())
    assert response.status_code == 413


async def test_app_wires_the_configured_body_limit(monkeypatch) -> None:
    """`create_app` instala o middleware com o teto do `Settings` (413 antes da rota)."""
    monkeypatch.setattr(get_settings(), "MAX_REQUEST_BODY_BYTES", 10)
    app = create_app()
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        response = await client.post("/v1/chat/completions", content=b"x" * 100)
    assert response.status_code == 413


async def test_413_through_the_app_carries_the_request_id(monkeypatch) -> None:
    """O 413 do middleware sai no mesmo envelope dos demais erros, com request_id.

    O `MaxBodySizeMiddleware` é interno ao de request-id, então o id já está no
    contexto quando o 413 é montado — antes o corpo era só `{error:{message,type}}`
    e não havia como correlacionar a resposta com a linha de log da requisição.
    """
    monkeypatch.setattr(get_settings(), "MAX_REQUEST_BODY_BYTES", 10)
    app = create_app()
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        response = await client.post(
            "/v1/chat/completions", content=b"x" * 100, headers={"X-Request-ID": "cid-413"}
        )
    assert response.status_code == 413
    error = response.json()["error"]
    assert error["type"] == "invalid_request_error"
    assert error["request_id"] == "cid-413"
    assert response.headers["X-Request-ID"] == "cid-413"
