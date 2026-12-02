"""Data-access layer: repository functions for API key management and usage-log persistence."""

from __future__ import annotations

from decimal import Decimal
from typing import TypedDict

from sqlalchemy import func, select

from llm_gateway.storage.database import async_session_factory
from llm_gateway.storage.orm import ApiKey, AuditLog, UsageLog


class UsageLogData(TypedDict):
    """Plain data needed to persist a usage-log entry, without leaking the ORM type."""

    virtual_key_id: int
    provider: str
    model: str
    input_tokens: int
    output_tokens: int
    latency_ms: int
    estimated_cost: Decimal
    status: str
    error_type: str | None


async def get_key_by_hash(key_hash: str) -> ApiKey | None:
    """Return the API key record matching the given SHA-256 hash, or None."""
    async with async_session_factory() as session:
        result = await session.execute(select(ApiKey).where(ApiKey.hashed_key == key_hash))
        return result.scalar_one_or_none()


async def get_key_by_id(key_id: int) -> ApiKey | None:
    """Return the API key record by its numeric id, or None."""
    async with async_session_factory() as session:
        return await session.get(ApiKey, key_id)


async def get_key_spend_usd(key_id: int) -> Decimal:
    """Accumulated estimated cost (USD) of successful usage for a virtual key."""
    async with async_session_factory() as session:
        result = await session.execute(
            select(func.coalesce(func.sum(UsageLog.estimated_cost), 0)).where(
                UsageLog.virtual_key_id == key_id, UsageLog.status == "ok"
            )
        )
        return Decimal(str(result.scalar_one()))


async def get_global_spend_usd() -> Decimal:
    """Accumulated estimated cost (USD) of all successful usage (global cap)."""
    async with async_session_factory() as session:
        result = await session.execute(
            select(func.coalesce(func.sum(UsageLog.estimated_cost), 0)).where(
                UsageLog.status == "ok"
            )
        )
        return Decimal(str(result.scalar_one()))


async def create_usage_log(data: UsageLogData) -> None:
    """Persist a usage-log entry."""
    async with async_session_factory() as session:
        session.add(UsageLog(**data))
        await session.commit()


async def create_failed_usage_log(
    *, virtual_key_id: int, provider: str = "", model: str = "", latency_ms: int = 0,
    error_type: str,
) -> None:
    """Persist a failed request (status='error') for the logs UI."""
    async with async_session_factory() as session:
        session.add(
            UsageLog(
                virtual_key_id=virtual_key_id,
                provider=provider,
                model=model,
                input_tokens=0,
                output_tokens=0,
                latency_ms=latency_ms,
                estimated_cost=Decimal("0"),
                status="error",
                error_type=error_type,
            )
        )
        await session.commit()


async def list_usage_logs(
    limit: int, *, status: str | None = None, model: str | None = None,
    provider: str | None = None, offset: int = 0, virtual_key_id: int | None = None,
) -> list[UsageLog]:
    """Return the most recent `limit` usage logs (newest first), optionally filtered
    by exact `status` ('ok'/'error'), exact `model`, exact `provider`
    (e.g. 'openai', 'cache') and/or the caller's `virtual_key_id`.
    `offset` skips the first N rows (pagination)."""
    stmt = select(UsageLog)
    if status is not None:
        stmt = stmt.where(UsageLog.status == status)
    if model is not None:
        stmt = stmt.where(UsageLog.model == model)
    if provider is not None:
        stmt = stmt.where(UsageLog.provider == provider)
    if virtual_key_id is not None:
        stmt = stmt.where(UsageLog.virtual_key_id == virtual_key_id)
    async with async_session_factory() as session:
        result = await session.execute(
            stmt.order_by(UsageLog.id.desc()).limit(limit).offset(offset)
        )
        return list(result.scalars().all())


async def count_usage_logs(
    *,
    status: str | None = None,
    model: str | None = None,
    provider: str | None = None,
    virtual_key_id: int | None = None,
) -> int:
    """Count the usage logs matching the same filters as `list_usage_logs`.

    `limit`/`offset` are deliberately NOT applied: the count is the size of the
    filtered result set, so the dashboard can page without guessing when to stop.
    """
    stmt = select(func.count()).select_from(UsageLog)
    if status is not None:
        stmt = stmt.where(UsageLog.status == status)
    if model is not None:
        stmt = stmt.where(UsageLog.model == model)
    if provider is not None:
        stmt = stmt.where(UsageLog.provider == provider)
    if virtual_key_id is not None:
        stmt = stmt.where(UsageLog.virtual_key_id == virtual_key_id)
    async with async_session_factory() as session:
        result = await session.execute(stmt)
        return int(result.scalar_one())


async def list_keys(virtual_key_id: int | None = None) -> list[ApiKey]:
    """Return API keys, oldest first; `virtual_key_id` limits it to that single key."""
    async with async_session_factory() as session:
        stmt = select(ApiKey).order_by(ApiKey.id)
        if virtual_key_id is not None:
            stmt = stmt.where(ApiKey.id == virtual_key_id)
        result = await session.execute(stmt)
        return list(result.scalars().all())


async def deactivate_key(key_id: int) -> ApiKey | None:
    """Set is_active=False for the given key id; return the updated record, or None if not found."""
    async with async_session_factory() as session:
        key = await session.get(ApiKey, key_id)
        if key is None:
            return None
        key.is_active = False
        await session.commit()
        await session.refresh(key)
        return key


# Colunas que um PATCH pode tocar. A lista é fechada de propósito: `update_key`
# recebe um dict e faz `setattr`, então aceitar chave arbitrária deixaria a rota
# HTTP escrever em `hashed_key` (sequestrando a chave de outro cliente) ou em
# `created_at`.
_UPDATABLE_KEY_COLUMNS = frozenset({"spend_limit_usd", "expires_at", "is_active"})


async def update_key(key_id: int, changes: dict[str, object]) -> ApiKey | None:
    """Apply `changes` to one key; return the updated record, or None if it does not exist.

    Só campos presentes no dict são alterados — é isso que permite distinguir
    "não mexi no teto" de "removi o teto" num PATCH (o router decide: campo
    ausente não entra no dict, campo `null` entra com valor None).
    """
    unknown = set(changes) - _UPDATABLE_KEY_COLUMNS
    if unknown:
        raise ValueError(f"colunas não editáveis: {', '.join(sorted(unknown))}")
    async with async_session_factory() as session:
        key = await session.get(ApiKey, key_id)
        if key is None:
            return None
        for column, value in changes.items():
            setattr(key, column, value)
        await session.commit()
        await session.refresh(key)
        return key


async def create_audit_log(
    *, action: str, virtual_key_id: int, client_name: str, detail: str | None = None
) -> None:
    """Append an audit-log entry for a sensitive key action. Never updated or deleted."""
    async with async_session_factory() as session:
        session.add(
            AuditLog(
                action=action,
                virtual_key_id=virtual_key_id,
                client_name=client_name,
                detail=detail,
            )
        )
        await session.commit()
