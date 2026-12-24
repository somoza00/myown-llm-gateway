"""Virtual-key admin endpoints: list (no secrets), create and revoke keys for the /ui dashboard.

Criar devolve a chave crua **uma única vez** (só o hash é persistido, como no CLI
`create-key`); revogar apenas desativa. Toda ação é auditada
(`key_created`/`key_revoked`) e o `hashed_key` NUNCA aparece em resposta alguma.
"""

from __future__ import annotations

import hmac
import secrets
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from typing import Literal

from fastapi import APIRouter, Depends, Header, HTTPException, Request, Response, status
from pydantic import BaseModel, Field, field_validator

from llm_gateway.core.config import get_settings
from llm_gateway.core.security import hash_key
from llm_gateway.routers.chat import authenticate_request
from llm_gateway.storage.database import async_session_factory
from llm_gateway.storage.orm import ApiKey
from llm_gateway.storage.repositories import (
    create_audit_log,
    deactivate_key,
    list_keys,
    update_key,
)

router = APIRouter(prefix="/api", tags=["keys"])

# Same default as the CLI: keys expire unless the caller explicitly opts out,
# so a leaked key does not authenticate forever.
_DEFAULT_KEY_EXPIRY_DAYS = 90

# Teto de `spend_limit_usd` que cabe em `api_keys.spend_limit_usd`
# (`Numeric(12,2)` = 10 dígitos inteiros + 2 casas). Acima disso o Postgres
# recusa o INSERT/UPDATE com `numeric field overflow` (500) em vez de a API
# responder 400 na validação. A CLI (`--spend-limit-usd`) espelha este mesmo
# domínio (ver `MAX_SPEND_LIMIT_USD` em `cli.py`).
MAX_SPEND_LIMIT_USD = 9_999_999_999.99


def _presented_bearer(authorization: str | None) -> str:
    """Extrai o token do header `Authorization: Bearer <token>` (vazio se ausente)."""
    if not authorization or not authorization.startswith("Bearer "):
        return ""
    return authorization.removeprefix("Bearer ").strip()


async def require_admin_key(authorization: str | None = Header(default=None)) -> None:
    """Exige `ADMIN_API_KEY` nas rotas que MUTAM o cadastro de chaves virtuais.

    Antes, criar e revogar chave era protegido por `authenticate_request`: qualquer
    chave VIRTUAL (a credencial que um cliente recebe para chamar `/v1/...`) podia
    `POST /api/keys` e emitir uma chave nova sem teto de gasto — contornando o
    limite da própria chave e o `GLOBAL_SPEND_LIMIT_USD` — e `DELETE
    /api/keys/{id}` para revogar a chave de outro cliente (negação de serviço).
    A chave emitida nem precisa de acesso ao banco: uma chave de cliente vazada
    escalava para administração total do gateway.

    Fail-closed: sem `ADMIN_API_KEY` configurada, as mutações respondem 403 em vez
    de voltar a aceitar qualquer chave virtual. Criar chaves continua disponível
    pelo CLI (`llm-gateway create-key`), que roda dentro do container e fala
    direto com o banco — o bootstrap de um deploy não depende desta rota.
    """
    admin_key = get_settings().ADMIN_API_KEY
    if not admin_key:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail=(
                "administração de chaves desabilitada: defina ADMIN_API_KEY para "
                "criar/revogar chaves via HTTP (ou use o CLI `create-key`)"
            ),
        )
    presented = _presented_bearer(authorization)
    # Comparação em bytes e em tempo constante: `compare_digest` com `str` levanta
    # TypeError num caractere não-ASCII (o header chega decodificado em latin-1),
    # e `==` vazaria o comprimento do prefixo correto pelo tempo de resposta.
    if not presented or not hmac.compare_digest(
        presented.encode("utf-8"), admin_key.encode("utf-8")
    ):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="ADMIN_API_KEY inválida ou ausente",
        )


async def keys_scope(request: Request) -> int | None:
    """Devolve o id da chave virtual do chamador, ou None quando é o operador.

    `GET /api/keys` aceitava QUALQUER chave virtual e devolvia o cadastro
    inteiro: id, nome do cliente, teto de gasto, estado e data de expiração de
    TODAS as chaves. Uma chave emitida para um cliente (e que ele guarda no
    próprio código) enxergava a carteira de clientes do operador — quem é
    cliente, quanto cada um pode gastar, quem foi desativado e até quando cada
    credencial vale. É o mesmo vazamento cross-tenant que o `/api/logs` já
    tinha e que passou a ser escopado por chave (ver `logs_scope`).

    Aqui a chave virtual continua autenticando (o painel segue funcionando com a
    chave que ele já usa), mas só vê o PRÓPRIO registro. A visão completa exige
    `ADMIN_API_KEY` no mesmo header `Authorization: Bearer` — o mesmo segredo que
    já protege criar/editar/revogar chaves (ver `require_admin_key`).
    """
    admin_key = get_settings().ADMIN_API_KEY
    if admin_key:
        presented = _presented_bearer(request.headers.get("Authorization"))
        if presented and hmac.compare_digest(
            presented.encode("utf-8"), admin_key.encode("utf-8")
        ):
            return None
    return await authenticate_request(request)


class KeyCreate(BaseModel):
    """Body do POST /api/keys."""

    client_name: str = Field(min_length=1, max_length=120)
    expires_in_days: int | None = Field(default=_DEFAULT_KEY_EXPIRY_DAYS, ge=1, le=3650)
    # O teto vira `Decimal` na coluna `api_keys.spend_limit_usd` (Numeric(12,2):
    # 10 dígitos inteiros + 2 casas, máximo 9_999_999_999.99). Um `float` não
    # finito ou maior que a coluna passava pelo `ge=0` e só explodia depois:
    # `1e999` no JSON (o `json` do Python aceita e converte em `inf`) gravava
    # `Infinity` no SQLite de dev/teste — a API respondia
    # `"spend_limit_usd": "Infinity"` — e no Postgres de produção o INSERT
    # falhava com `numeric field overflow`, virando 500 em vez de 400 na borda.
    spend_limit_usd: float | None = Field(
        default=None, ge=0, le=MAX_SPEND_LIMIT_USD, allow_inf_nan=False
    )

    @field_validator("client_name")
    @classmethod
    def _client_name_not_blank(cls, value: str) -> str:
        """Rejeita nome vazio/só-espaços: é o rótulo usado na auditoria."""
        stripped = value.strip()
        if not stripped:
            raise ValueError("client_name não pode ser vazio")
        return stripped


class KeyCreated(BaseModel):
    """Resposta do POST /api/keys (a chave crua aparece só aqui)."""

    id: int
    client_name: str
    api_key: str
    spend_limit_usd: str | None
    created_at: datetime
    expires_at: datetime | None


class KeySummary(BaseModel):
    """Chave sem segredo (o que o dashboard lista)."""

    id: int
    client_name: str
    is_active: bool
    spend_limit_usd: str | None
    created_at: datetime | None
    expires_at: datetime | None


class KeyUpdate(BaseModel):
    """Body do PATCH /api/keys/{key_id} — todos os campos opcionais.

    Campo AUSENTE = não mexe. Campo presente com `null` = remove o valor
    (`spend_limit_usd: null` tira o teto, `expires_in_days: null` tira a
    expiração). É a diferença entre "não falei do teto" e "quero ficar sem teto".
    """

    spend_limit_usd: float | None = Field(
        default=None, ge=0, le=MAX_SPEND_LIMIT_USD, allow_inf_nan=False
    )
    expires_in_days: int | None = Field(default=None, ge=1, le=3650)
    is_active: bool | None = None


def _summary(key: ApiKey) -> KeySummary:
    """Converte o registro ORM na visão sem segredo usada por GET e PATCH."""
    return KeySummary(
        id=key.id,
        client_name=key.client_name,
        is_active=key.is_active,
        spend_limit_usd=str(key.spend_limit_usd) if key.spend_limit_usd is not None else None,
        created_at=key.created_at,
        expires_at=key.expires_at,
    )


class KeyList(BaseModel):
    """Resposta do GET /api/keys: chaves sem segredo + qual visão foi aplicada."""

    scope: Literal["all", "own"]
    keys: list[KeySummary]


@router.get("/keys", response_model=KeyList)
async def get_keys(
    virtual_key_id: int | None = Depends(keys_scope),
) -> KeyList:
    """Lista as chaves virtuais (id, cliente, ativa, teto, datas) — sem o hash.

    Autenticação: chave virtual (Bearer) ou `ADMIN_API_KEY`. A chave virtual vê
    só o próprio registro; o operador (`ADMIN_API_KEY`) vê todas — o campo
    `scope` na resposta (`own`/`all`) diz qual visão foi aplicada.
    """
    keys = await list_keys(virtual_key_id)
    return KeyList(
        scope="all" if virtual_key_id is None else "own",
        keys=[_summary(key) for key in keys],
    )


@router.post("/keys", status_code=status.HTTP_201_CREATED, response_model=KeyCreated)
async def create_key(
    payload: KeyCreate, _admin: None = Depends(require_admin_key)
) -> KeyCreated:
    """Cria uma chave virtual e devolve a chave CRUA (uma única vez).

    Mesmo contrato do CLI `create-key`: expira em 90 dias por padrão
    (`expires_in_days=null` ⇒ sem expiração), `spend_limit_usd` opcional. A ação
    é auditada (`key_created`); apenas o hash é persistido — a chave crua não
    pode ser recuperada depois.

    Exige `ADMIN_API_KEY` (não uma chave virtual): emitir credencial é uma
    operação administrativa, e uma chave de cliente conseguindo emitir outra
    tornaria inútil o teto de gasto/prazo da primeira.
    """
    expires_at = (
        datetime.now(UTC) + timedelta(days=payload.expires_in_days)
        if payload.expires_in_days is not None
        else None
    )
    raw_key = f"sk-{secrets.token_urlsafe(32)}"
    async with async_session_factory() as session:
        key = ApiKey(
            hashed_key=hash_key(raw_key),
            client_name=payload.client_name,
            is_active=True,
            spend_limit_usd=(
                Decimal(str(payload.spend_limit_usd))
                if payload.spend_limit_usd is not None
                else None
            ),
            expires_at=expires_at,
        )
        session.add(key)
        await session.commit()
        await session.refresh(key)

    await create_audit_log(
        action="key_created",
        virtual_key_id=key.id,
        client_name=key.client_name,
        detail=f"expires_at={expires_at.isoformat()}" if expires_at else None,
    )
    return KeyCreated(
        id=key.id,
        client_name=key.client_name,
        api_key=raw_key,
        spend_limit_usd=(
            str(key.spend_limit_usd) if key.spend_limit_usd is not None else None
        ),
        created_at=key.created_at,
        expires_at=key.expires_at,
    )


@router.patch("/keys/{key_id}", response_model=KeySummary)
async def edit_key(
    key_id: int,
    payload: KeyUpdate,
    _admin: None = Depends(require_admin_key),
) -> KeySummary:
    """Ajusta teto de gasto, expiração e estado de uma chave; 404 se não existir.

    Antes, o teto só podia ser definido na criação: subir o limite de um cliente
    exigia revogar a chave, criar outra e pedir que o cliente trocasse a
    credencial (e o histórico de uso ficava órfão na chave antiga). Desativar
    sem apagar (`is_active=False`) e reativar também não tinham caminho HTTP —
    só o DELETE definitivo.

    Semântica por campo: ausente = não mexe; `null` = remove o valor.
    `expires_in_days: null` remove a expiração; `is_active: null` é 422 (não há
    "nem ativa nem inativa"). Reativar NÃO estende o prazo: uma chave com
    `expires_at` no passado continua sem autenticar até receber um novo
    `expires_in_days`. Ação auditada (`key_updated`).
    """
    provided = payload.model_fields_set
    if not provided:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="informe ao menos um campo: spend_limit_usd, expires_in_days ou is_active",
        )

    changes: dict[str, object] = {}
    if "spend_limit_usd" in provided:
        changes["spend_limit_usd"] = (
            Decimal(str(payload.spend_limit_usd))
            if payload.spend_limit_usd is not None
            else None
        )
    if "expires_in_days" in provided:
        changes["expires_at"] = (
            datetime.now(UTC) + timedelta(days=payload.expires_in_days)
            if payload.expires_in_days is not None
            else None
        )
    if "is_active" in provided:
        if payload.is_active is None:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail="is_active não aceita null: use true para reativar ou false para desativar",
            )
        changes["is_active"] = payload.is_active

    key = await update_key(key_id, changes)
    if key is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="chave não encontrada"
        )
    await create_audit_log(
        action="key_updated",
        virtual_key_id=key.id,
        client_name=key.client_name,
        detail=",".join(sorted(changes)),
    )
    return _summary(key)


@router.delete("/keys/{key_id}", status_code=status.HTTP_204_NO_CONTENT)
async def revoke_key(
    key_id: int, _admin: None = Depends(require_admin_key)
) -> Response:
    """Revoga (desativa) uma chave virtual; 404 se não existir. Ação auditada.

    Revogar é idempotente na prática: a chave já inativa continua inativa e a
    rota responde 204 (o importante é que ela não autentique mais).

    Exige `ADMIN_API_KEY`: com uma chave virtual qualquer, revogar era um
    caminho de negação de serviço contra as chaves dos outros clientes.
    """
    key = await deactivate_key(key_id)
    if key is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="chave não encontrada")
    await create_audit_log(
        action="key_revoked", virtual_key_id=key.id, client_name=key.client_name
    )
    return Response(status_code=status.HTTP_204_NO_CONTENT)
