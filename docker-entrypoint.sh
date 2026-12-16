#!/bin/sh
set -e

# O banco pode não estar pronto no instante em que o container sobe. No compose
# local isso é coberto pelo `depends_on: postgres: condition: service_healthy`,
# mas a imagem também é publicada no GHCR e documentada para rodar com
# `docker run` contra um Postgres externo (ver README) — aí não existe essa
# espera: um "connection refused"/"timeout expired" transitório no boot
# derrubava o container (o `set -e` saía na primeira falha) e o orquestrador
# reiniciava em crash-loop, com backoff crescente, por causa de um banco que só
# precisava de alguns segundos. As tentativas são FIXAS de propósito: migration
# quebrada de verdade (erro de SQL, revisão duplicada) tem de falhar rápido e
# alto, não ficar em retry.
DB_WAIT_ATTEMPTS="${DB_WAIT_ATTEMPTS:-10}"
DB_WAIT_DELAY_SECONDS="${DB_WAIT_DELAY_SECONDS:-3}"

attempt=1
# `until` em vez de `if`: com `set -e`, um comando que falha dentro de `if`
# não aborta o script, e a falha vira a própria condição do laço.
until alembic upgrade head; do
    if [ "$attempt" -ge "$DB_WAIT_ATTEMPTS" ]; then
        echo "[entrypoint] migrations falharam apos ${attempt} tentativas; saindo para o orquestrador reiniciar" >&2
        exit 1
    fi
    echo "[entrypoint] migrations falharam (tentativa ${attempt}/${DB_WAIT_ATTEMPTS}); retentando em ${DB_WAIT_DELAY_SECONDS}s" >&2
    attempt=$((attempt + 1))
    sleep "$DB_WAIT_DELAY_SECONDS"
done

exec "$@"
