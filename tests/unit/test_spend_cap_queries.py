"""As duas somas do teto de gasto, medidas no BANCO (não substituídas por mock).

A regra de decisão de `enforce_spend_cap` já é testada em `test_spend_cap.py`,
mas lá `get_global_spend_usd`/`get_key_spend_usd` são funções falsas: o teste
prova o `if`, não o número. As consultas em si (o `SUM` de `estimated_cost`
filtrando `status='ok'`) não tinham nenhum teste, e são elas que definem quanto
o operador já gastou.

O filtro errado aqui falha nos dois sentidos, sem quebrar nada visível:

- somar as linhas de erro (`status='error'`) faz o teto disparar antes da conta
  real — clientes recebem `429 insufficient_quota` sem ter consumido nada;
- deixar de somar as linhas `ok` desliga o teto — a "fatura surpresa" que o
  DOD (`Spend cap por chave/global definido`) existe para evitar.

Também é o alvo do índice composto `(status, virtual_key_id)`: a soma global
filtra só por `status`, a da chave por `status` + `virtual_key_id`.
"""

from __future__ import annotations

from decimal import Decimal

from llm_gateway.storage.database import async_session_factory
from llm_gateway.storage.orm import ApiKey, UsageLog
from llm_gateway.storage.repositories import get_global_spend_usd, get_key_spend_usd


async def _insert_usage(
    virtual_key_id: int, *, cost: str, status: str = "ok"
) -> None:
    """Grava uma linha de uso com o custo/status pedidos (linha mínima válida)."""
    async with async_session_factory() as session:
        session.add(
            UsageLog(
                virtual_key_id=virtual_key_id,
                provider="openai",
                model="gpt-4o-mini",
                input_tokens=10,
                output_tokens=20,
                latency_ms=7,
                estimated_cost=Decimal(cost),
                status=status,
                error_type=None if status == "ok" else "upstream_error",
            )
        )
        await session.commit()


async def _new_key(client_name: str) -> int:
    """Cria uma chave virtual só para isolar as somas deste teste."""
    async with async_session_factory() as session:
        key = ApiKey(hashed_key=f"hash-{client_name}", client_name=client_name, is_active=True)
        session.add(key)
        await session.commit()
        await session.refresh(key)
        return int(key.id)


async def test_global_spend_soma_apenas_linhas_ok(db, api_key) -> None:
    """O teto GLOBAL conta o custo das requisições `ok` e ignora as de erro."""
    before = await get_global_spend_usd()

    await _insert_usage(api_key, cost="0.25")
    await _insert_usage(api_key, cost="0.50", status="error")

    assert await get_global_spend_usd() - before == Decimal("0.25")


async def test_key_spend_soma_so_a_propria_chave_e_so_ok(db, api_key) -> None:
    """O teto POR CHAVE soma só as linhas `ok` daquela chave (não as de outros)."""
    other_key = await _new_key("outro-cliente")
    before = await get_key_spend_usd(api_key)

    await _insert_usage(api_key, cost="1.10")
    await _insert_usage(api_key, cost="9.90", status="error")
    await _insert_usage(other_key, cost="4.20")

    assert await get_key_spend_usd(api_key) - before == Decimal("1.10")


async def test_key_spend_sem_linhas_e_zero_nao_none(db) -> None:
    """Chave sem uso devolve `Decimal("0")` (o `coalesce` do SUM), não None.

    `enforce_spend_cap` compara o retorno com `>=`; um `None` viraria
    `TypeError` no lugar de "sem gasto".
    """
    fresh_key = await _new_key("sem-uso")

    spend = await get_key_spend_usd(fresh_key)

    assert spend == Decimal("0")
    assert isinstance(spend, Decimal)
