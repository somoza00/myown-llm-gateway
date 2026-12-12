"""Guard de documentação: `.env.example` e `docker-compose.yml` vs `Settings`.

Um clone novo é instruído a fazer `cp .env.example .env` e `docker compose up`.
Duas coisas quebram esse caminho em silêncio:

1. campo novo no `Settings` que ninguém documentou — o operador não descobre a
   variável sem ler o código (aconteceu com `DEEPSEEK_BASE_URL`, `OLLAMA_*`);
2. `${VAR}` no compose SEM default que não está no `.env.example` — o
   `docker compose up` aborta com "The VAR variable is not set" no meio do
   caminho documentado, em vez de subir.

Este teste não altera comportamento nenhum; ele só impede que a documentação
volte a divergir do código. Variável documentada pode estar comentada (formato
`# VAR=valor`, usado para exemplos de override) — o que conta é o nome aparecer.
"""

from __future__ import annotations

import re
from pathlib import Path

from llm_gateway.core.config import Settings

_ROOT = Path(__file__).resolve().parents[2]
_ENV_EXAMPLE = _ROOT / ".env.example"
_COMPOSE = _ROOT / "docker-compose.yml"

_ACTIVE_KEY_RE = re.compile(r'^([A-Z0-9_]+)=', re.MULTILINE)
# `# VAR=...` documenta um override opcional (ex.: DEEPSEEK_BASE_URL).
_DOCUMENTED_KEY_RE = re.compile(r'^(?:#[ \t]*)?([A-Z0-9_]+)=', re.MULTILINE)
_COMPOSE_VAR_RE = re.compile(r'\$\{([A-Z0-9_]+)(:?-[^}]*)?\}')


def _documented_keys() -> set[str]:
    """Nomes documentados no `.env.example` (ativos e comentados)."""
    return set(_DOCUMENTED_KEY_RE.findall(_ENV_EXAMPLE.read_text(encoding="utf-8")))


def _compose_without_comments() -> str:
    """Conteúdo do compose sem comentários (um `${VAR}` num comentário não é uso)."""
    lines = []
    for line in _COMPOSE.read_text(encoding="utf-8").splitlines():
        stripped = line.lstrip()
        if stripped.startswith("#"):
            continue
        # Comentário de fim de linha: o `#` só conta se vier precedido de espaço
        # (valores como `sha256:...` não têm `#`).
        lines.append(line.split(" #", 1)[0])
    return "\n".join(lines)


def test_env_example_has_no_duplicated_keys() -> None:
    """`.env.example` é copiado inteiro para `.env`: chave repetida = valor ambíguo."""
    keys = _ACTIVE_KEY_RE.findall(_ENV_EXAMPLE.read_text(encoding="utf-8"))
    duplicated = {key for key in keys if keys.count(key) > 1}
    assert duplicated == set(), f"chaves duplicadas no .env.example: {sorted(duplicated)}"


def test_every_setting_field_is_documented() -> None:
    """Todo campo do `Settings` tem de aparecer no `.env.example` (ativo ou comentado)."""
    documented = _documented_keys()
    undocumented = sorted(set(Settings.model_fields) - documented)
    assert undocumented == [], (
        "campos do Settings sem entrada no .env.example: "
        f"{undocumented} — documente (mesmo que seja `# VAR=default`)."
    )


def test_compose_vars_without_default_are_documented() -> None:
    """`${VAR}` sem `:-default` no compose precisa existir no `.env.example`.

    Sem isso, o passo documentado (`cp .env.example .env` + `docker compose up`)
    falha com "The VAR variable is not set" — e o erro aparece no comando do
    usuário, não no clone.
    """
    documented = _documented_keys()
    used_without_default = {
        name
        for name, default in _COMPOSE_VAR_RE.findall(_compose_without_comments())
        if not default
    }
    missing = sorted(used_without_default - documented)
    assert missing == [], (
        f"variáveis do compose sem default e sem entrada no .env.example: {missing}"
    )
