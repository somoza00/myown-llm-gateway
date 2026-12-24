"""Unit tests for the `llm-gateway` CLI: serve dispatch and virtual-key provisioning."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest
from sqlalchemy import select

from llm_gateway import cli
from llm_gateway.core.security import hash_key
from llm_gateway.storage.database import async_session_factory
from llm_gateway.storage.orm import ApiKey, AuditLog


def test_no_subcommand_serves(monkeypatch) -> None:
    called = {}
    monkeypatch.setattr("llm_gateway.main.run", lambda: called.setdefault("ran", True))
    monkeypatch.setattr("sys.argv", ["llm-gateway"])
    cli.main()
    assert called == {"ran": True}


def test_serve_subcommand_serves(monkeypatch) -> None:
    called = {}
    monkeypatch.setattr("llm_gateway.main.run", lambda: called.setdefault("ran", True))
    monkeypatch.setattr("sys.argv", ["llm-gateway", "serve"])
    cli.main()
    assert called == {"ran": True}


async def test_create_key_persists_and_prints_raw_key(db, capsys) -> None:
    await cli._create_key("integration-test-client")

    captured = capsys.readouterr()
    assert "integration-test-client" in captured.out
    assert "sk-" in captured.out

    raw_key = next(line for line in captured.out.splitlines() if line.startswith("sk-"))

    async with async_session_factory() as session:
        result = await session.execute(
            select(ApiKey).where(ApiKey.hashed_key == hash_key(raw_key))
        )
        key = result.scalar_one()
    assert key.client_name == "integration-test-client"
    assert key.is_active is True
    assert key.expires_at is None


async def test_create_key_without_expiry_writes_audit_log(db) -> None:
    await cli._create_key("audit-no-expiry-client")

    async with async_session_factory() as session:
        result = await session.execute(
            select(AuditLog).where(AuditLog.client_name == "audit-no-expiry-client")
        )
        entries = result.scalars().all()
    assert len(entries) == 1
    assert entries[0].action == "key_created"
    assert entries[0].detail is None


async def test_create_key_with_expiry_persists_expires_at(db, capsys) -> None:
    before = datetime.now(UTC)
    await cli._create_key("expiring-client", expires_in_days=7)
    after = datetime.now(UTC)

    captured = capsys.readouterr()
    assert "Expires at:" in captured.out

    async with async_session_factory() as session:
        result = await session.execute(
            select(ApiKey).where(ApiKey.client_name == "expiring-client")
        )
        key = result.scalar_one()
    assert key.expires_at is not None
    expires_at = key.expires_at.replace(tzinfo=UTC)
    assert before + timedelta(days=7) <= expires_at <= after + timedelta(days=7)

    async with async_session_factory() as session:
        result = await session.execute(
            select(AuditLog).where(AuditLog.client_name == "expiring-client")
        )
        entry = result.scalar_one()
    assert entry.action == "key_created"
    assert entry.detail is not None and "expires_at=" in entry.detail


def test_create_key_subcommand_dispatches(monkeypatch) -> None:
    called = {}

    async def fake_create_key(client_name: str, *, expires_in_days: int | None = None,
                              spend_limit_usd: float | None = None) -> None:
        called["client_name"] = client_name
        called["expires_in_days"] = expires_in_days
        called["spend_limit_usd"] = spend_limit_usd

    monkeypatch.setattr(cli, "_create_key", fake_create_key)
    monkeypatch.setattr(
        "sys.argv", ["llm-gateway", "create-key", "--client-name", "acme"]
    )
    cli.main()
    # No --expires-in-days / --no-expiry given: falls back to the safe default.
    assert called == {
        "client_name": "acme",
        "expires_in_days": cli.DEFAULT_KEY_EXPIRY_DAYS,
        "spend_limit_usd": None,
    }


def test_create_key_subcommand_passes_expires_in_days(monkeypatch) -> None:
    called = {}

    async def fake_create_key(client_name: str, *, expires_in_days: int | None = None,
                              spend_limit_usd: float | None = None) -> None:
        called["client_name"] = client_name
        called["expires_in_days"] = expires_in_days
        called["spend_limit_usd"] = spend_limit_usd

    monkeypatch.setattr(cli, "_create_key", fake_create_key)
    monkeypatch.setattr(
        "sys.argv",
        ["llm-gateway", "create-key", "--client-name", "acme", "--expires-in-days", "30"],
    )
    cli.main()
    assert called == {
        "client_name": "acme",
        "expires_in_days": 30,
        "spend_limit_usd": None,
    }


async def test_create_key_with_spend_limit_persists(db, capsys) -> None:
    """--spend-limit-usd persiste o teto e aparece na saída/audit."""
    await cli._create_key("budget-client", spend_limit_usd=3.5)

    captured = capsys.readouterr()
    assert "Spend limit: $3.5" in captured.out

    async with async_session_factory() as session:
        result = await session.execute(
            select(ApiKey).where(ApiKey.client_name == "budget-client")
        )
        key = result.scalar_one()
    assert key.spend_limit_usd is not None
    assert float(key.spend_limit_usd) == 3.5


def test_create_key_subcommand_forwards_spend_limit(monkeypatch) -> None:
    called = {}

    async def fake_create_key(client_name: str, *, expires_in_days: int | None = None,
                              spend_limit_usd: float | None = None) -> None:
        called["client_name"] = client_name
        called["spend_limit_usd"] = spend_limit_usd

    monkeypatch.setattr(cli, "_create_key", fake_create_key)
    monkeypatch.setattr(
        "sys.argv",
        ["llm-gateway", "create-key", "--client-name", "acme", "--spend-limit-usd", "7.5"],
    )
    cli.main()
    assert called["client_name"] == "acme"
    assert called["spend_limit_usd"] == 7.5


async def test_revoke_key_deactivates_and_writes_audit_log(db, capsys) -> None:
    await cli._create_key("revoke-me")
    async with async_session_factory() as session:
        result = await session.execute(select(ApiKey).where(ApiKey.client_name == "revoke-me"))
        key = result.scalar_one()

    await cli._revoke_key(key.id)

    captured = capsys.readouterr()
    assert f"Revoked key id={key.id}" in captured.out

    async with async_session_factory() as session:
        refreshed = await session.get(ApiKey, key.id)
    assert refreshed is not None
    assert refreshed.is_active is False

    async with async_session_factory() as session:
        result = await session.execute(
            select(AuditLog).where(
                AuditLog.virtual_key_id == key.id, AuditLog.action == "key_revoked"
            )
        )
        entries = result.scalars().all()
    assert len(entries) == 1


async def test_revoke_key_unknown_id_exits_nonzero(db, capsys) -> None:
    with pytest.raises(SystemExit) as exc_info:
        await cli._revoke_key(999_999)
    assert exc_info.value.code == 1
    assert "No API key found" in capsys.readouterr().err


def test_revoke_key_subcommand_dispatches(monkeypatch) -> None:
    called = {}

    async def fake_revoke_key(key_id: int) -> None:
        called["key_id"] = key_id

    monkeypatch.setattr(cli, "_revoke_key", fake_revoke_key)
    monkeypatch.setattr("sys.argv", ["llm-gateway", "revoke-key", "--key-id", "5"])
    cli.main()
    assert called == {"key_id": 5}


async def test_list_keys_prints_metadata_but_never_raw_key(db, capsys) -> None:
    await cli._create_key("list-me")
    capsys.readouterr()  # discard create-key's own output (contains the raw key)

    await cli._list_keys()

    out = capsys.readouterr().out
    assert "list-me" in out
    assert "sk-" not in out


def test_list_keys_subcommand_dispatches(monkeypatch) -> None:
    called = {"ran": False}

    async def fake_list_keys() -> None:
        called["ran"] = True

    monkeypatch.setattr(cli, "_list_keys", fake_list_keys)
    monkeypatch.setattr("sys.argv", ["llm-gateway", "list-keys"])
    cli.main()
    assert called == {"ran": True}


async def test_list_keys_empty_prints_notice(monkeypatch, capsys) -> None:
    """Sem chaves no banco: _list_keys avisa que não há chaves (UX correta)."""

    async def _empty() -> list:
        return []

    # _list_keys importa list_keys de dentro da função; patch no módulo real.
    monkeypatch.setattr("llm_gateway.storage.repositories.list_keys", _empty)
    await cli._list_keys()
    assert "No API keys found" in capsys.readouterr().out


def test_create_key_no_expiry_and_days_are_mutually_exclusive(monkeypatch) -> None:
    """--no-expiry combinado com --expires-in-days é recusado (argparse error)."""
    monkeypatch.setattr(
        "sys.argv",
        [
            "llm-gateway", "create-key", "--client-name", "x",
            "--no-expiry", "--expires-in-days", "30",
        ],
    )
    with pytest.raises(SystemExit) as ei:
        cli.main()
    assert ei.value.code == 2  # parser.error() sai com código 2


def _dispatch_create_key(monkeypatch, argv: list[str]) -> dict[str, object]:
    """Roda o parser de `create-key` com `_create_key` trocado por um espião."""
    called: dict[str, object] = {}

    async def fake_create_key(
        client_name: str,
        *,
        expires_in_days: int | None = None,
        spend_limit_usd: float | None = None,
    ) -> None:
        called["client_name"] = client_name
        called["expires_in_days"] = expires_in_days
        called["spend_limit_usd"] = spend_limit_usd

    monkeypatch.setattr(cli, "_create_key", fake_create_key)
    monkeypatch.setattr("sys.argv", ["llm-gateway", "create-key", *argv])
    cli.main()
    return called


def test_create_key_rejects_zero_expiry(monkeypatch, capsys) -> None:
    """`--expires-in-days 0` virava 90 dias silenciosamente (`0 or DEFAULT`).

    Zero não é uma expiração válida: quem quer chave permanente usa
    `--no-expiry`. O parser precisa recusar em vez de inventar um valor.
    """
    with pytest.raises(SystemExit):
        _dispatch_create_key(monkeypatch, ["--client-name", "acme", "--expires-in-days", "0"])

    assert "--expires-in-days" in capsys.readouterr().err


def test_create_key_rejects_negative_expiry(monkeypatch, capsys) -> None:
    """Expiração negativa criava chave que já nasce expirada (inútil, e silenciosa)."""
    with pytest.raises(SystemExit):
        _dispatch_create_key(monkeypatch, ["--client-name", "acme", "--expires-in-days", "-5"])

    assert "--expires-in-days" in capsys.readouterr().err


def test_create_key_rejects_expiry_above_the_api_ceiling(monkeypatch, capsys) -> None:
    """`POST /api/keys` limita a 3650 dias; a CLI tem de aceitar o mesmo domínio."""
    with pytest.raises(SystemExit):
        _dispatch_create_key(monkeypatch, ["--client-name", "acme", "--expires-in-days", "99999"])

    assert "3650" in capsys.readouterr().err


def test_create_key_rejects_negative_spend_limit(monkeypatch, capsys) -> None:
    """Teto de gasto negativo é recusado pela API (`ge=0`); a CLI aceitava."""
    with pytest.raises(SystemExit):
        _dispatch_create_key(monkeypatch, ["--client-name", "acme", "--spend-limit-usd", "-1"])

    assert "--spend-limit-usd" in capsys.readouterr().err


@pytest.mark.parametrize("raw", ["inf", "nan", "10000000000"])
def test_create_key_rejects_non_finite_or_oversized_spend_limit(
    monkeypatch, capsys, raw: str
) -> None:
    """`--spend-limit-usd inf|nan|1e10` não cabe em `Numeric(12,2)` (nem é finito).

    `float("inf")`/`float("nan")` passavam pelo único teste da CLI (`< 0`, que é
    False para os dois) e viravam `Decimal('Infinity')`/`Decimal('NaN')` no
    INSERT — o mesmo furo que o `POST /api/keys` tinha. A API agora recusa com
    400 (`allow_inf_nan=False` + `le`), e a CLI espelha o mesmo domínio.
    """
    with pytest.raises(SystemExit):
        _dispatch_create_key(monkeypatch, ["--client-name", "acme", "--spend-limit-usd", raw])

    assert "--spend-limit-usd" in capsys.readouterr().err


def test_create_key_rejects_blank_client_name(monkeypatch, capsys) -> None:
    """`client_name` só com espaços viraria rótulo vazio na auditoria."""
    with pytest.raises(SystemExit):
        _dispatch_create_key(monkeypatch, ["--client-name", "   "])

    assert "--client-name" in capsys.readouterr().err


def test_create_key_strips_client_name_and_keeps_valid_input(monkeypatch) -> None:
    """Caminho feliz: nome com espaço em volta é limpo e os limites válidos passam."""
    called = _dispatch_create_key(
        monkeypatch,
        ["--client-name", "  acme  ", "--expires-in-days", "3650", "--spend-limit-usd", "0"],
    )

    assert called == {"client_name": "acme", "expires_in_days": 3650, "spend_limit_usd": 0.0}
