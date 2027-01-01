"""Limite de tamanho de request body no nível ASGI.

Os limites de campo do `ChatRequest` (`messages` até 100 itens, `content` até
50_000 chars, `model` até 128) só são validados DEPOIS que o body inteiro já
foi lido para memória — sozinhos não impedem um POST de payload gigante de
estourar a memória do processo antes da validação rodar. Este middleware corta
a conexão antes disso, olhando Content-Length quando presente e contando bytes
durante o streaming (cobre também o caso de Content-Length ausente/errado).

Mesmo remédio já aplicado no `evaluation-framework`
(`backend/app/core/body_limit.py`); aqui o envelope de erro é o da API
OpenAI-compatible deste gateway (`{"error": {"message", "type"}}`).
"""

from __future__ import annotations

import json

from starlette.types import ASGIApp, Message, Receive, Scope, Send

from llm_gateway.core.logging import current_request_id


class _BodyTooLarge(Exception):
    pass


class MaxBodySizeMiddleware:
    """ASGI puro (não BaseHTTPMiddleware) para interceptar antes do parse do body."""

    def __init__(self, app: ASGIApp, max_bytes: int) -> None:
        self.app = app
        self.max_bytes = max_bytes

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        headers = dict(scope.get("headers") or [])
        content_length = headers.get(b"content-length")
        if content_length is not None:
            try:
                too_big = int(content_length) > self.max_bytes
            except ValueError:
                too_big = False
            if too_big:
                await _send_413(send)
                return

        seen = 0

        async def limited_receive() -> Message:
            nonlocal seen
            message = await receive()
            if message["type"] == "http.request":
                seen += len(message.get("body", b"") or b"")
                if seen > self.max_bytes:
                    raise _BodyTooLarge()
            return message

        try:
            await self.app(scope, limited_receive, send)
        except _BodyTooLarge:
            await _send_413(send)


async def _send_413(send: Send) -> None:
    error: dict[str, str] = {
        "message": "Request body too large",
        "type": "invalid_request_error",
    }
    # Mesmo envelope de erro do resto da API: o `request_id` correlaciona esta
    # resposta com a linha de log da requisição (o middleware de request-id é
    # externo a este, então o contexto já está ligado aqui). Fora de um request
    # (testes do middleware isolado) o campo simplesmente não vai.
    request_id = current_request_id()
    if request_id:
        error["request_id"] = request_id
    body = json.dumps({"error": error}, separators=(",", ":")).encode("utf-8")
    await send(
        {
            "type": "http.response.start",
            "status": 413,
            "headers": [
                (b"content-type", b"application/json"),
                (b"content-length", str(len(body)).encode("ascii")),
            ],
        }
    )
    await send({"type": "http.response.body", "body": body})
