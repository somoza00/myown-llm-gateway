"""404 de rota inexistente e 405 de método errado falam o envelope `{"error": ...}`.

Esses dois casos são levantados pela PRÓPRIA Starlette (`StarletteHTTPException`),
não por um `HTTPException` do FastAPI dentro de um router. O handler do envelope
estava registrado só na subclasse: 404/405 caíam no handler default e respondiam
`{"detail": "Not Found"}` — corpo que um SDK OpenAI-compatible não consegue
interpretar como erro (não há campo `error`), justamente no caminho de um cliente
que errou a URL ou o método.
"""

from __future__ import annotations

import httpx

HEADER = "X-Request-ID"


async def test_unknown_route_404_uses_error_envelope(client: httpx.AsyncClient) -> None:
    """Rota inexistente vira 404 com type/message/request_id — não `{"detail": ...}`."""
    response = await client.get("/nao-existe")

    assert response.status_code == 404
    body = response.json()
    assert "detail" not in body
    error = body["error"]
    assert error["type"] == "invalid_request_error"
    assert error["message"] == "Not Found"
    assert error["request_id"] == response.headers[HEADER]


async def test_method_not_allowed_405_uses_error_envelope(client: httpx.AsyncClient) -> None:
    """Método errado numa rota existente: envelope de erro e header `Allow` preservado."""
    response = await client.delete("/v1/models")

    assert response.status_code == 405
    body = response.json()
    assert "detail" not in body
    error = body["error"]
    assert error["type"] == "invalid_request_error"
    assert error["message"] == "Method Not Allowed"
    assert error["request_id"] == response.headers[HEADER]
    # O `Allow` diz qual método a rota aceita; é o que clientes/SDKs leem no 405.
    assert "GET" in response.headers["allow"]


async def test_client_request_id_is_echoed_on_404(client: httpx.AsyncClient) -> None:
    """O `X-Request-ID` válido do cliente continua correlacionando o 404."""
    response = await client.get("/nao-existe", headers={HEADER: "cliente-404"})

    assert response.status_code == 404
    assert response.json()["error"]["request_id"] == "cliente-404"
    assert response.headers[HEADER] == "cliente-404"
