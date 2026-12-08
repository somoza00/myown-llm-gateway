"""O índice que sustenta o teto de gasto existe no schema dos testes/dev.

`enforce_spend_cap` consulta `usage_logs` em TODA requisição de chat (soma global
filtrando por `status`, soma por chave filtrando `virtual_key_id` + `status`). O
teste garante que o composto (status, virtual_key_id) está declarado no modelo —
ou seja, o schema criado por `Base.metadata.create_all` (o que os testes e o dev
em SQLite usam) tem o mesmo índice que a migration `e7a5c3b1d9f2` aplica em
produção. Sem ele, as duas somas voltam a varrer a tabela inteira.
"""

from __future__ import annotations

from llm_gateway.storage.orm import UsageLog

_INDEX_NAME = "ix_usage_logs_status_virtual_key_id"


def test_usage_logs_declara_indice_do_teto_de_gasto() -> None:
    """O composto (status, virtual_key_id) está no metadata de `usage_logs`."""
    index = next(
        (i for i in UsageLog.__table__.indexes if i.name == _INDEX_NAME),
        None,
    )
    assert index is not None, f"índice {_INDEX_NAME} ausente em usage_logs"
    assert [column.name for column in index.columns] == ["status", "virtual_key_id"]


def test_indice_do_teto_de_gasto_nao_e_unico() -> None:
    """Não é UNIQUE: usage_logs tem muitas linhas por (status, chave)."""
    index = next(i for i in UsageLog.__table__.indexes if i.name == _INDEX_NAME)
    assert index.unique is False
