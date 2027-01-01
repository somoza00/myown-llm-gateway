"""Application entrypoint: FastAPI app factory, lifespan, and the `run()` CLI entry point."""

from __future__ import annotations

import os
import re
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from typing import cast

import httpx
import structlog
import uvicorn
from fastapi import FastAPI, Request, Response, status
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from starlette.exceptions import HTTPException as StarletteHTTPException

from llm_gateway.core.body_limit import MaxBodySizeMiddleware
from llm_gateway.core.config import get_settings
from llm_gateway.core.logging import (
    bind_request_context,
    clear_request_context,
    configure_logging,
    get_logger,
)
from llm_gateway.routers import chat, health, keys, logs, metrics, models, usage
from llm_gateway.storage.database import dispose_engine
from llm_gateway.storage.redis import close_redis
from llm_gateway.storage.redis import healthcheck as redis_healthcheck

REQUEST_ID_HEADER = "X-Request-ID"

# O `X-Request-ID` do cliente atravessa TRÊS fronteiras: é gravado em toda linha
# de log da requisição (contextvars), ecoado no header da resposta e repassado
# ao provedor upstream (providers/base.py) para correlação. Aceito como veio,
# ele era um campo livre: um valor de vários KB inflava cada log daquela
# requisição, e espaço/quebra/`"` embutido sujava o campo nos logs JSON e podia
# quebrar o header no upstream. Um id nosso é curto e restrito; qualquer coisa
# fora disso não é um id que valha correlacionar, então geramos um.
_MAX_REQUEST_ID_LENGTH = 128
_REQUEST_ID_RE = re.compile(rf"^[A-Za-z0-9._:@+/-]{{1,{_MAX_REQUEST_ID_LENGTH}}}$")


def _safe_request_id(raw: str | None) -> str:
    """Devolve o `X-Request-ID` do cliente se for utilizável; senão gera um novo.

    "Utilizável" = até 128 caracteres de `[A-Za-z0-9._:@+/-]` (o alfabeto que
    ids de correlação — UUID, W3C traceparent curto, hash — de fato usam).
    """
    if raw is not None and _REQUEST_ID_RE.fullmatch(raw):
        return raw
    return str(uuid.uuid4())

settings = get_settings()
logger = get_logger("main")


async def _ollama_healthcheck() -> bool | None:
    """Best-effort reachability check for a locally-configured Ollama instance.

    Returns None (and is omitted from the startup log) when Ollama isn't
    enabled. Never raises: Ollama being down at startup is expected (it's a
    local, self-hosted dependency, not a paid API) and must not prevent the
    gateway itself from starting — the provider still gets registered and
    request-time calls fail normally like any other unreachable provider.
    """
    if not settings.OLLAMA_ENABLED:
        return None
    try:
        async with httpx.AsyncClient(timeout=3.0) as client:
            response = await client.get(f"{settings.OLLAMA_BASE_URL.rstrip('/')}/models")
        return response.status_code < 500
    except Exception:
        return False


@asynccontextmanager
async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
    """Open connections on startup and close them (including the provider registry) on shutdown."""
    configure_logging(settings.LOG_LEVEL)
    redis_ok = await redis_healthcheck()
    db_ok = await health.database_ok()
    ollama_ok = await _ollama_healthcheck()
    if ollama_ok is False:
        logger.warning("ollama_unreachable_at_startup", base_url=settings.OLLAMA_BASE_URL)
    log_fields = {"redis": redis_ok, "database": db_ok}
    if ollama_ok is not None:
        log_fields["ollama"] = ollama_ok
    logger.info("startup_complete", **log_fields)
    yield
    await chat.close_registry()
    await close_redis()
    await dispose_engine()
    logger.info("shutdown_complete")


async def _request_id_middleware(
    request: Request, call_next: Callable[[Request], Awaitable[Response]]
) -> Response:
    """Bind a request id (client-supplied or generated) to every log line for this
    request, and echo it back in the response header for cross-referencing.

    O id do cliente só é reaproveitado se passar em `_safe_request_id`: ele vai
    para o log da requisição inteira, para o header da resposta e para o
    upstream, então um valor livre (tamanho/charset) não pode entrar cru.
    """
    request_id = _safe_request_id(request.headers.get(REQUEST_ID_HEADER))
    bind_request_context(request_id=request_id)
    try:
        response = await call_next(request)
    finally:
        clear_request_context()
    response.headers[REQUEST_ID_HEADER] = request_id
    return response


# Headers de hardening em toda resposta. API não serve HTML, mas os headers
# são padrão de segurança (defaults seguros em navegadores/proxies), e o FastAPI
# expõe /docs em dev — janela pequena onde sniffing/iframe importam.
SECURITY_HEADERS = {
    "X-Content-Type-Options": "nosniff",
    "X-Frame-Options": "DENY",
    "Referrer-Policy": "no-referrer",
}


async def _security_headers_middleware(
    request: Request, call_next: Callable[[Request], Awaitable[Response]]
) -> Response:
    """Set standard security headers on every response (does not override an existing value)."""
    response = await call_next(request)
    for header, value in SECURITY_HEADERS.items():
        response.headers.setdefault(header, value)
    return response


async def _openai_style_exception_handler(_request: Request, exc: Exception) -> JSONResponse:
    """Normalize HTTPException responses to the OpenAI-compatible {"error": {...}} envelope.

    Registrado para `StarletteHTTPException` (a classe-mãe): o `HTTPException` do
    FastAPI herda dela, e o 404 de rota inexistente / 405 de método não permitido
    é levantado pela PRÓPRIA Starlette com a classe-mãe. Antes, o handler estava
    registrado só no filho, então esses dois casos caíam no handler default e
    respondiam `{"detail": "Not Found"}` — fora do envelope `{"error": {...}}`
    que todo o resto da API fala; um SDK OpenAI-compatible recebia um corpo sem
    campo `error` e falhava na desserialização em vez de reportar o 404/405.
    """
    assert isinstance(exc, StarletteHTTPException)
    detail = exc.detail
    # `dict(detail)`: o corpo é montado a partir do `detail` da exceção e ganha
    # o `request_id` abaixo. Sem a cópia, um `detail` que fosse um dict
    # compartilhado (constante de módulo) passaria a carregar o request_id da
    # PRIMEIRA requisição — e uma resposta posterior ecoaria o id de outra.
    body = (
        dict(detail)
        if isinstance(detail, dict) and "error" in detail
        else {"error": {"message": str(detail), "type": "invalid_request_error"}}
    )
    request_id = structlog.contextvars.get_contextvars().get("request_id")
    if request_id:
        body.setdefault("error", {})["request_id"] = str(request_id)
    return JSONResponse(status_code=exc.status_code, content=body, headers=exc.headers)


async def _validation_exception_handler(_request: Request, exc: Exception) -> JSONResponse:
    """Normalize FastAPI body-validation failures to the OpenAI-style 400 envelope.

    Out-of-range `temperature`/`top_p`/penalties, malformed `messages`, and other
    Pydantic constraint violations would otherwise surface as FastAPI's default
    422 `{"detail": [...]}` — a shape and status that OpenAI clients neither
    expect nor understand, and inconsistent with every other error response on
    this API (which speaks `{"error": {"type", "message", "request_id"}}`).
    """
    verr = cast("RequestValidationError", exc)
    first = verr.errors()[0] if verr.errors() else {}
    loc = ".".join(str(part) for part in first.get("loc", []) if part != "body")
    msg = str(first.get("msg", "Invalid request"))
    error_body: dict[str, str] = {"type": "invalid_request_error", "message": msg}
    if loc:
        error_body["param"] = loc
    # Mesmo `request_id` que os outros handlers de erro ecoam (`_openai_style_*`
    # e `_internal_error_*`): é o que liga a resposta 400 à linha de log da
    # requisição. Sem ele, o caso MAIS comum de erro do cliente (body fora de
    # faixa, campo malformado) era o único que não dava para correlacionar com
    # o log do servidor — o DOD pede `{error: {message, type, request_id}}`.
    request_id = structlog.contextvars.get_contextvars().get("request_id")
    if request_id:
        error_body["request_id"] = str(request_id)
    return JSONResponse(status_code=status.HTTP_400_BAD_REQUEST, content={"error": error_body})


async def _internal_error_exception_handler(request: Request, exc: Exception) -> JSONResponse:
    """Unhandled exception -> 500 no MESMO envelope de erro do resto da API.

    Toda resposta de erro desta API fala `{"error": {"type", "message",
    "request_id"}}` (ver `_openai_style_exception_handler`), mas só o que era
    `HTTPException`/`RequestValidationError` passava por um handler. Uma falha
    NÃO prevista (banco fora no `get_key_by_hash`, bug de programação, o pool
    de conexões esgotado) saía com o 500 cru do Starlette: corpo `text/plain`
    ("Internal Server Error") — que um cliente OpenAI-compatible não consegue
    parsear, então o SDK cuspia um erro de desserialização em vez do 500 — e,
    com `debug` ligado em qualquer camada, podia carregar a mensagem da
    exceção.

    Aqui o corpo é json e a mensagem é fixa: o detalhe (que pode conter string
    de conexão, caminho de arquivo, query SQL) fica SÓ no log, correlacionável
    pelo `request_id` que também vai na resposta. O exception handler do
    Starlette re-levanta a exceção depois de responder, então o traceback não
    se perde no log do servidor.

    O `request_id` vem do contextvar quando ainda está bound; no caminho de
    exceção os middlewares já desenrolaram e limparam o contexto (ver
    `_request_id_middleware`), então o fallback é o header do cliente (mesmo
    `_safe_request_id`, que gera um uuid se ele não servir) — o id devolvido é
    sempre o mesmo gravado na linha de log daqui.
    """
    request_id = structlog.contextvars.get_contextvars().get("request_id")
    if not request_id:
        request_id = _safe_request_id(request.headers.get(REQUEST_ID_HEADER))
    logger.error("unhandled_exception", request_id=request_id, error=repr(exc), exc_info=exc)
    return JSONResponse(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        content={
            "error": {
                "message": "Internal server error",
                "type": "internal_error",
                "request_id": str(request_id),
            }
        },
        headers={REQUEST_ID_HEADER: str(request_id)},
    )


def create_app() -> FastAPI:
    """Build the FastAPI application with all routers and the lifespan handler."""
    # `ENVIRONMENT` existia no Settings e não era lido em lugar nenhum: subir
    # com `ENVIRONMENT=production` não mudava nada, e `/docs`, `/redoc` e
    # `/openapi.json` continuavam públicos. Numa instância de produção isso
    # entrega de graça o mapa completo da API (todo endpoint, todo schema, os
    # nomes dos campos de administração de chaves) para qualquer um que
    # alcançar a porta — é a mesma decisão que o backend do
    # evaluation-framework já toma, e o gateway é justamente a superfície
    # pública. Em desenvolvimento os três continuam disponíveis.
    is_production = get_settings().ENVIRONMENT == "production"
    app = FastAPI(
        title="LLM Gateway",
        version="0.1.0",
        lifespan=lifespan,
        docs_url=None if is_production else "/docs",
        redoc_url=None if is_production else "/redoc",
        openapi_url=None if is_production else "/openapi.json",
    )
    # Teto de bytes do corpo no nível ASGI (antes do parse): sem ele um POST
    # gigante estoura memória antes de qualquer limite de campo rodar. Fica
    # interno aos middlewares de request-id/headers (adicionados depois =
    # mais externos), então o 413 ainda sai com log e headers de hardening.
    app.add_middleware(
        MaxBodySizeMiddleware, max_bytes=get_settings().MAX_REQUEST_BODY_BYTES
    )
    app.middleware("http")(_request_id_middleware)
    app.middleware("http")(_security_headers_middleware)
    app.add_exception_handler(StarletteHTTPException, _openai_style_exception_handler)
    app.add_exception_handler(RequestValidationError, _validation_exception_handler)
    # Qualquer exceção NÃO prevista: 500 no mesmo envelope JSON (ver
    # `_internal_error_exception_handler`). Sem isto, o 500 saía como
    # `text/plain` do Starlette, quebrando o contrato de erro da API.
    app.add_exception_handler(Exception, _internal_error_exception_handler)
    app.include_router(chat.router)
    app.include_router(health.router)
    app.include_router(models.router)
    app.include_router(logs.router)  # GET /api/logs para a UI /ui
    app.include_router(usage.router)  # GET /api/usage/spend para a UI /ui
    app.include_router(keys.router)  # GET /api/keys (só leitura, sem hash)
    app.include_router(metrics.router)  # GET /metrics (Prometheus/Grafana)

    # UI /ui: assa o build do frontend Vite (copiado para /app/ui na imagem).
    # Sem build presente (dev/test local), silenciosamente não monta.
    ui_dir = os.environ.get("UI_ASSETS_DIR", "/app/ui")
    if os.path.isdir(ui_dir):
        app.mount("/ui", StaticFiles(directory=ui_dir, html=True), name="ui")
    return app


app = create_app()


def run() -> None:
    """CLI entry point: serve the app with uvicorn using Settings host/port."""
    configure_logging(settings.LOG_LEVEL)
    uvicorn.run("llm_gateway.main:app", host=settings.GATEWAY_HOST, port=settings.GATEWAY_PORT)
