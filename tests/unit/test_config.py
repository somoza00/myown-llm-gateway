"""Unit tests for Settings env parsing, focused on blank optional values.

`.env.example` ships `GLOBAL_SPEND_LIMIT_USD=` (empty) on purpose — "no global
cap" is the default — and the README tells you to copy that file to `.env`.
An empty string reaching a `float | None` field used to abort Settings
construction ("unable to parse string as a number"), so the gateway refused to
start on the documented setup.
"""

from __future__ import annotations

import pytest

from llm_gateway.core.config import Settings


@pytest.mark.parametrize("blank", ["", "   "])
def test_blank_global_spend_limit_means_no_cap(monkeypatch: pytest.MonkeyPatch, blank: str) -> None:
    monkeypatch.setenv("GLOBAL_SPEND_LIMIT_USD", blank)
    assert Settings(_env_file=None).GLOBAL_SPEND_LIMIT_USD is None


def test_missing_global_spend_limit_defaults_to_no_cap(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("GLOBAL_SPEND_LIMIT_USD", raising=False)
    assert Settings(_env_file=None).GLOBAL_SPEND_LIMIT_USD is None


def test_numeric_global_spend_limit_is_still_parsed(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GLOBAL_SPEND_LIMIT_USD", "12.5")
    assert Settings(_env_file=None).GLOBAL_SPEND_LIMIT_USD == 12.5


@pytest.mark.parametrize("value", ["nan", "inf", "-inf", "-0.01", "-1"])
def test_invalid_global_spend_limit_is_rejected(
    monkeypatch: pytest.MonkeyPatch, value: str
) -> None:
    """`nan`/`inf`/negativo quebravam o `enforce_spend_cap` em runtime.

    `nan` fazia `Decimal(spent) >= Decimal('nan')` levantar InvalidOperation
    (500 em todo chat); negativo rejeitava todo tráfego com 429; `inf` deixava o
    cap silenciosamente desligado. Mesmo contrato dos outros campos: falha no
    boot apontando a variável.
    """
    monkeypatch.setenv("GLOBAL_SPEND_LIMIT_USD", value)
    with pytest.raises(ValueError):
        Settings(_env_file=None)


def test_zero_global_spend_limit_is_accepted(monkeypatch: pytest.MonkeyPatch) -> None:
    """`0` é um cap válido (bloqueia todo gasto); não pode ser rejeitado."""
    monkeypatch.setenv("GLOBAL_SPEND_LIMIT_USD", "0")
    assert Settings(_env_file=None).GLOBAL_SPEND_LIMIT_USD == 0.0


def test_blank_optional_numeric_does_not_break_other_fields(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The blank validator must not swallow real values from other fields."""
    monkeypatch.setenv("GLOBAL_SPEND_LIMIT_USD", "")
    monkeypatch.setenv("MAX_TOKENS_PER_REQUEST", "512")
    settings = Settings(_env_file=None)
    assert settings.GLOBAL_SPEND_LIMIT_USD is None
    assert settings.MAX_TOKENS_PER_REQUEST == 512


@pytest.mark.parametrize(
    "var", ["REDIS_SOCKET_TIMEOUT_SECONDS", "REDIS_SOCKET_CONNECT_TIMEOUT_SECONDS"]
)
@pytest.mark.parametrize("value", ["0", "-1"])
def test_non_positive_redis_timeout_is_rejected(
    monkeypatch: pytest.MonkeyPatch, var: str, value: str
) -> None:
    """`0` no redis-py não é "sem limite", é timeout imediato: falha no boot.

    Sem a validação o gateway subia com um pool que estourava todo comando ao
    Redis (cache/rate limit sempre em fallback) e o erro só aparecia em runtime.
    """
    monkeypatch.setenv(var, value)
    with pytest.raises(ValueError):
        Settings(_env_file=None)


@pytest.mark.parametrize(
    "var", ["REDIS_SOCKET_TIMEOUT_SECONDS", "REDIS_SOCKET_CONNECT_TIMEOUT_SECONDS"]
)
@pytest.mark.parametrize("value", ["nan", "inf", "-inf"])
def test_non_finite_redis_timeout_is_rejected(
    monkeypatch: pytest.MonkeyPatch, var: str, value: str
) -> None:
    """`nan`/`inf` passavam pelo `value <= 0` (comparação com nan é False).

    `inf` desligava o deadline do pool em silêncio; `nan` ia cru para o
    `socket_timeout`. Os dois precisam falhar no boot, como o `0`/negativo.
    """
    monkeypatch.setenv(var, value)
    with pytest.raises(ValueError):
        Settings(_env_file=None)


@pytest.mark.parametrize("var", ["RATE_LIMIT_REQUESTS", "RATE_LIMIT_WINDOW_SECONDS"])
@pytest.mark.parametrize("value", ["0", "-1"])
def test_non_positive_rate_limit_is_rejected(
    monkeypatch: pytest.MonkeyPatch, var: str, value: str
) -> None:
    """`0` no rate limit não desliga o limiter, ele some em silêncio.

    O Redis trata `EXPIRE key 0` como "apague a chave agora", e esse `EXPIRE`
    roda no mesmo pipeline do `ZADD`/`ZCARD` (core/rate_limiter.py): a contagem
    zera a cada requisição e o limite nunca é atingido. Falhar no boot é o
    único desfecho que não deixa o operador achando que o limite está valendo.
    """
    monkeypatch.setenv(var, value)
    with pytest.raises(ValueError):
        Settings(_env_file=None)


def test_valid_rate_limit_values_are_still_parsed(monkeypatch: pytest.MonkeyPatch) -> None:
    """A validação não pode rejeitar um par válido (o do `.env.example`)."""
    monkeypatch.setenv("RATE_LIMIT_REQUESTS", "120")
    monkeypatch.setenv("RATE_LIMIT_WINDOW_SECONDS", "30")
    settings = Settings(_env_file=None)
    assert settings.RATE_LIMIT_REQUESTS == 120
    assert settings.RATE_LIMIT_WINDOW_SECONDS == 30


def test_rate_limit_one_is_the_lowest_accepted_value(monkeypatch: pytest.MonkeyPatch) -> None:
    """`1` é o piso (limite apertado, porém efetivo): rejeitar aqui seria errado."""
    monkeypatch.setenv("RATE_LIMIT_REQUESTS", "1")
    monkeypatch.setenv("RATE_LIMIT_WINDOW_SECONDS", "1")
    assert Settings(_env_file=None).RATE_LIMIT_REQUESTS == 1


@pytest.mark.parametrize("var", ["MAX_TOKENS_PER_REQUEST", "CACHE_TTL_SECONDS"])
@pytest.mark.parametrize("value", ["0", "-1"])
def test_non_positive_tokens_or_cache_ttl_is_rejected(
    monkeypatch: pytest.MonkeyPatch, var: str, value: str
) -> None:
    """`0`/negativo aqui não "desliga": quebra o chat todo ou mata o cache em silêncio.

    `MAX_TOKENS_PER_REQUEST=0` rejeita toda requisição com `max_tokens` explícito
    e manda `max_tokens=0` nas que omitem o campo; `CACHE_TTL_SECONDS=0` faz o
    Redis recusar o `SET ... EX 0` e o cache nunca grava. Os dois falham no boot.
    """
    monkeypatch.setenv(var, value)
    with pytest.raises(ValueError):
        Settings(_env_file=None)


def test_one_is_the_lowest_accepted_tokens_and_cache_ttl(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("MAX_TOKENS_PER_REQUEST", "1")
    monkeypatch.setenv("CACHE_TTL_SECONDS", "1")
    settings = Settings(_env_file=None)
    assert settings.MAX_TOKENS_PER_REQUEST == 1
    assert settings.CACHE_TTL_SECONDS == 1
