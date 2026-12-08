"""index (status, virtual_key_id) em usage_logs

O teto de gasto (`enforce_spend_cap`, dependência de toda requisição de
`/v1/chat/completions`) roda duas somas em cima de `usage_logs`:

- teto global: `SUM(estimated_cost) WHERE status = 'ok'`;
- teto por chave: `SUM(estimated_cost) WHERE virtual_key_id = ? AND status = 'ok'`.

Até aqui os únicos índices da tabela eram `timestamp` e `virtual_key_id`, então a
soma global varria a tabela inteira (`SCAN usage_logs`) e a por chave lia todas
as linhas daquela chave — inclusive as de erro — para descartá-las depois. Como
a tabela ganha uma linha por requisição, o custo de cada request crescia junto
com o histórico acumulado. O composto (status, virtual_key_id) atende as duas
consultas (prefixo `status` para a global; `status` + `virtual_key_id` para a
por chave), virando busca por índice nas duas.

Revision ID: e7a5c3b1d9f2
Revises: d4e6f8a0b2c4
Create Date: 2026-12-08 13:40:00.000000
"""

from __future__ import annotations

from collections.abc import Sequence

from alembic import op


revision: str = 'e7a5c3b1d9f2'
down_revision: str | None = 'd4e6f8a0b2c4'
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.create_index(
        'ix_usage_logs_status_virtual_key_id',
        'usage_logs',
        ['status', 'virtual_key_id'],
        unique=False,
    )


def downgrade() -> None:
    op.drop_index('ix_usage_logs_status_virtual_key_id', table_name='usage_logs')
