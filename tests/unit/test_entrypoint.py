"""Testes do `docker-entrypoint.sh`: retry das migrations antes de subir a API.

O entrypoint rodava `alembic upgrade head` uma única vez e, com `set -e`,
qualquer falha derrubava o container. No compose local o `depends_on: postgres:
condition: service_healthy` esconde esse caso; na imagem publicada no GHCR e
documentada para `docker run` contra um Postgres externo (README) não existe
essa espera — um "connection refused"/"timeout expired" transitório no boot
deixava o gateway em crash-loop por causa de um banco que só precisava de
alguns segundos. Estes testes fixam o contrato do retry SEM precisar de Docker
nem de banco: `alembic` e o CMD viram scripts de mentira no PATH.
"""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

_ENTRYPOINT = Path(__file__).resolve().parents[2] / "docker-entrypoint.sh"


def _stub(dir_path: Path, name: str, body: str) -> None:
    """Cria um executável `name` em `dir_path` com o corpo dado."""
    path = dir_path / name
    path.write_text("#!/bin/sh\n" + body)
    path.chmod(0o755)


def _run_entrypoint(
    tmp_path: Path, *, fail_times: int, attempts: str | None = None
) -> subprocess.CompletedProcess[str]:
    """Roda o entrypoint com `alembic` falhando nas `fail_times` primeiras vezes."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    calls = tmp_path / "calls"
    ran = tmp_path / "cmd_ran"

    # `alembic` de mentira: conta as chamadas e falha enquanto o contador não
    # passa de `fail_times` (o counter vive num arquivo, como um exit code real).
    _stub(
        bin_dir,
        "alembic",
        f'count=$(cat "{calls}" 2>/dev/null || echo 0)\n'
        "count=$((count + 1))\n"
        f'echo "$count" > "{calls}"\n'
        f'[ "$count" -gt {fail_times} ] || {{\n'
        '  echo "could not connect to server" >&2; exit 1; }\n'
        "exit 0\n",
    )
    # CMD de mentira (o `exec "$@"` do entrypoint): só registra que foi chamado.
    _stub(bin_dir, "fake-api", f'echo ran > "{ran}"\nexit 0\n')

    env = {
        **os.environ,
        "PATH": f"{bin_dir}{os.pathsep}{os.environ.get('PATH', '')}",
        # Sem espera real: o teste não pode levar DB_WAIT_ATTEMPTS * 3s.
        "DB_WAIT_DELAY_SECONDS": "0",
    }
    if attempts is not None:
        env["DB_WAIT_ATTEMPTS"] = attempts

    return subprocess.run(
        ["sh", str(_ENTRYPOINT), "fake-api"],
        capture_output=True,
        text=True,
        env=env,
        cwd=tmp_path,
        timeout=30,
        check=False,
    )


def test_entrypoint_retries_migrations_until_database_answers(tmp_path: Path) -> None:
    """Banco indisponível nas 2 primeiras tentativas: o entrypoint insiste e sobe a API."""
    result = _run_entrypoint(tmp_path, fail_times=2)

    assert result.returncode == 0, result.stderr
    assert "tentativa 1/10" in result.stderr
    assert "tentativa 2/10" in result.stderr
    # alembic rodou 3x (2 falhas + 1 sucesso) e o CMD subiu UMA vez.
    assert (tmp_path / "calls").read_text().strip() == "3"
    assert (tmp_path / "cmd_ran").exists()


def test_entrypoint_succeeds_on_first_try_without_waiting(tmp_path: Path) -> None:
    """Banco pronto de primeira: nenhuma tentativa extra (o caminho normal não mudou)."""
    result = _run_entrypoint(tmp_path, fail_times=0)

    assert result.returncode == 0, result.stderr
    assert "retentando" not in result.stderr
    assert (tmp_path / "calls").read_text().strip() == "1"
    assert (tmp_path / "cmd_ran").exists()


def test_entrypoint_gives_up_after_bounded_attempts(tmp_path: Path) -> None:
    """Migration quebrada de verdade: falha rápido, alto, e NÃO sobe a API sem schema."""
    result = _run_entrypoint(tmp_path, fail_times=99, attempts="3")

    assert result.returncode == 1
    assert "tentativa 2/3" in result.stderr
    assert "tentativa 3/3" not in result.stderr  # a última tentativa não anuncia retry
    assert "apos 3 tentativas" in result.stderr
    assert (tmp_path / "calls").read_text().strip() == "3"
    assert not (tmp_path / "cmd_ran").exists()


def test_entrypoint_is_posix_sh() -> None:
    """`sh` puro: a imagem python-slim não tem bash (e o shebang é o que o exec usa)."""
    assert shutil.which("sh") is not None
    assert _ENTRYPOINT.read_text().splitlines()[0] == "#!/bin/sh"
