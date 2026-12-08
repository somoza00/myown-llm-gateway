"""SQLAlchemy ORM models: api_keys, usage_logs, and audit_logs tables."""

from __future__ import annotations

from datetime import datetime
from decimal import Decimal

from sqlalchemy import Boolean, DateTime, ForeignKey, Index, Integer, Numeric, String, func
from sqlalchemy.orm import Mapped, mapped_column

from llm_gateway.storage.database import Base


class ApiKey(Base):
    """A virtual API key; stores only the SHA-256 hash of the raw key."""

    __tablename__ = "api_keys"

    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    hashed_key: Mapped[str] = mapped_column(String(64), unique=True, index=True)
    client_name: Mapped[str] = mapped_column(String(255))
    is_active: Mapped[bool] = mapped_column(Boolean, default=True)
    # Teto de gasto em USD para esta chave (None = sem limite). Aplicado por
    # acumulador de `estimated_cost` das linhas de uso com status='ok'.
    spend_limit_usd: Mapped[Decimal | None] = mapped_column(Numeric(12, 2), nullable=True)
    expires_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


class UsageLog(Base):
    """A single upstream request record for usage accounting.

    `status` distingue uma requisição completada (`ok`) de uma que falhou antes
    de gerar uso (`error`), permitindo à UI de logs mostrar verde/vermelho.
    `error_type` guarda o tipo curto (ex.: `model_not_found`, `rate_limited`).
    """

    __tablename__ = "usage_logs"

    # Índice composto para o enforcement de teto de gasto, que roda em TODA
    # requisição de `/v1/chat/completions` (`enforce_spend_cap`): o teto global
    # soma `estimated_cost` filtrando só por `status='ok'` (sem índice, era um
    # SCAN da tabela inteira a cada request) e o teto por chave filtra
    # `virtual_key_id` + `status` (o índice simples de virtual_key_id obrigava a
    # ler todas as linhas da chave, inclusive as de erro, para descartá-las
    # depois). `usage_logs` ganha uma linha por requisição, então o custo
    # crescia junto com o histórico. A migration equivalente é
    # `e7a5c3b1d9f2`; declarar aqui mantém o schema criado por
    # `Base.metadata.create_all` (testes/dev) igual ao que o Alembic aplica.
    __table_args__ = (Index("ix_usage_logs_status_virtual_key_id", "status", "virtual_key_id"),)

    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    virtual_key_id: Mapped[int] = mapped_column(ForeignKey("api_keys.id"), index=True)
    provider: Mapped[str] = mapped_column(String(64), default="")
    model: Mapped[str] = mapped_column(String(128), default="")
    input_tokens: Mapped[int] = mapped_column(Integer, default=0)
    output_tokens: Mapped[int] = mapped_column(Integer, default=0)
    latency_ms: Mapped[int] = mapped_column(Integer, default=0)
    estimated_cost: Mapped[Decimal] = mapped_column(Numeric(12, 6), default=Decimal("0"))
    status: Mapped[str] = mapped_column(String(16), server_default="ok", default="ok")
    error_type: Mapped[str | None] = mapped_column(String(64), nullable=True)
    timestamp: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), index=True
    )


class AuditLog(Base):
    """Append-only record of sensitive actions (key creation, revocation). Never updated."""

    __tablename__ = "audit_logs"

    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    action: Mapped[str] = mapped_column(String(64), index=True)
    virtual_key_id: Mapped[int] = mapped_column(ForeignKey("api_keys.id"), index=True)
    client_name: Mapped[str] = mapped_column(String(255))
    detail: Mapped[str | None] = mapped_column(String(255), nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), index=True
    )
