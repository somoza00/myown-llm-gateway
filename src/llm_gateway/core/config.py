"""Pydantic-settings application configuration: gateway, storage URLs, provider
credentials, cache and rate-limit tuning.
"""

from __future__ import annotations

import math
from functools import lru_cache
from typing import Literal

from pydantic import field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    GATEWAY_HOST: str = "0.0.0.0"
    GATEWAY_PORT: int = 8000
    ENVIRONMENT: Literal["development", "production"] = "development"
    LOG_LEVEL: str = "INFO"

    DATABASE_URL: str = "sqlite+aiosqlite:///./llm_gateway.db"
    REDIS_URL: str = "redis://redis:6379/0"
    # Teto de tempo de CADA comando ao Redis (leitura/resposta) e do handshake
    # TCP. Sem eles o pool abre conexões sem deadline: um Redis que aceita a
    # conexão e nunca responde (TCP meio-aberto depois de troca de rede/VPN,
    # host suspenso, proxy no meio) deixava o comando pendurado para sempre.
    # O `/health/ready` já tinha um teto próprio, mas os caminhos de request
    # (cache, rate limit, spend cap) não — e são eles que seguram a requisição
    # do cliente. Com o teto, a falha vira `RedisError` em segundos e os
    # fallbacks que já existem (fail-open do rate limit, cache miss) assumem.
    REDIS_SOCKET_TIMEOUT_SECONDS: float = 5.0
    REDIS_SOCKET_CONNECT_TIMEOUT_SECONDS: float = 2.0

    OPENAI_API_KEY: str | None = None
    ANTHROPIC_API_KEY: str | None = None
    MISTRAL_API_KEY: str | None = None
    GROQ_API_KEY: str | None = None
    GEMINI_API_KEY: str | None = None
    DEEPSEEK_API_KEY: str | None = None
    DEEPSEEK_BASE_URL: str = "https://api.deepseek.com/v1"

    # Ollama is local/self-hosted, not credential-gated like the others, so it's
    # opt-in via a flag rather than "enabled because a key is set". Left off by
    # default: most people who clone this repo won't have Ollama running, and
    # registering it unconditionally would mean a provider that's silently
    # unreachable for everyone who didn't ask for it.
    OLLAMA_ENABLED: bool = False
    OLLAMA_BASE_URL: str = "http://localhost:11434/v1"
    OLLAMA_API_KEY: str | None = None

    CACHE_TTL_SECONDS: int = 300

    RATE_LIMIT_REQUESTS: int = 60
    RATE_LIMIT_WINDOW_SECONDS: int = 60
    # If the rate limiter can't reach Redis, should requests be allowed through
    # unmetered (True) or rejected (False)? Defaults to rejecting: an operator
    # who wants availability over cost protection during a Redis outage can
    # opt in explicitly.
    RATE_LIMIT_FAIL_OPEN: bool = False

    # Teto global de gasto em USD (None = sem limite). Soma o estimated_cost de
    # todas as linhas de uso ok; quando atingido, todas as requisições são
    # rejeitadas (hard-stop fail-closed) até o limite ser elevado/removido.
    GLOBAL_SPEND_LIMIT_USD: float | None = None

    # Chave de ADMINISTRAÇÃO do gateway. Não é uma chave virtual: é comparada no
    # header `Authorization: Bearer` e só serve para os endpoints que MUTAM o
    # cadastro de chaves (`POST /api/keys`, `DELETE /api/keys/{id}`). Sem ela, a
    # API não tinha noção de privilégio nenhum: qualquer chave virtual — inclusive
    # uma de cliente, com teto de gasto e prazo curtos — podia criar chaves novas
    # SEM teto (bypassando o próprio spend cap) e revogar as chaves dos outros.
    # None (default) => essas mutações respondem 403; criar chaves continua
    # possível pelo CLI (`llm-gateway create-key`), que fala direto com o banco.
    ADMIN_API_KEY: str | None = None

    # Hard ceiling on `max_tokens` per request; requests above it are rejected,
    # and requests that omit `max_tokens` get this value instead of an
    # unbounded provider default. Protects against a single request generating
    # an unexpectedly large (expensive) completion.
    MAX_TOKENS_PER_REQUEST: int = 4096

    # Teto do corpo da requisição HTTP em bytes, aplicado no nível ASGI por
    # `core/body_limit.py` — ANTES do corpo ser bufferizado/parseado. Os
    # limites de campo do `ChatRequest` (`messages`, `content`, `model`) só
    # rodam depois que o body inteiro já foi lido para a memória; sem este
    # teto, um POST gigante (Content-Length enorme ou chunked) consumia RAM do
    # processo sem sequer chegar à validação. 5 MB comporta o pior caso
    # ASCII do schema (100 mensagens x 50.000 chars) e corta payloads
    # absurdos com 413. Mesmo remédio do `evaluation-framework`.
    MAX_REQUEST_BODY_BYTES: int = 5_000_000

    @field_validator("MAX_REQUEST_BODY_BYTES")
    @classmethod
    def _positive_body_limit(cls, value: int) -> int:
        """`0`/negativo rejeitaria TODA requisição com 413; falha no boot."""
        if value < 1:
            raise ValueError("MAX_REQUEST_BODY_BYTES precisa ser maior que zero")
        return value

    @field_validator("GLOBAL_SPEND_LIMIT_USD", mode="before")
    @classmethod
    def _blank_spend_limit_means_unset(cls, value: object) -> object:
        """Empty `GLOBAL_SPEND_LIMIT_USD=` (as shipped in `.env.example`) means "no cap".

        Without this, the documented setup (copy `.env.example` to `.env`) fed an
        empty string into a `float | None` field and pydantic aborted with
        "unable to parse string as a number" — the gateway did not even start,
        and the error pointed at the env var instead of the intended default.
        """
        if isinstance(value, str) and not value.strip():
            return None
        return value

    @field_validator("GLOBAL_SPEND_LIMIT_USD")
    @classmethod
    def _finite_non_negative_spend_limit(cls, value: float | None) -> float | None:
        """Teto global de gasto precisa ser finito e nao-negativo.

        Antes o valor ia cru para `enforce_spend_cap`, que compara
        `global_spent >= Decimal(str(GLOBAL_SPEND_LIMIT_USD))` em TODA
        requisicao de chat:
        - `nan` faz a comparacao levantar `decimal.InvalidOperation` (nao
          capturada) e derruba TODA chamada com 500;
        - negativo faz `spent >= limite` ser sempre verdadeiro (429 em todo
          trafego, o gateway parece fora do ar);
        - `inf` nunca e atingido, entao o operador acha que tem teto e o cap
          esta silenciosamente desligado.
        Falhar no boot, apontando a variavel, e o mesmo contrato dos demais
        campos numericos do Settings.
        """
        if value is None:
            return None
        if not math.isfinite(value) or value < 0:
            raise ValueError(
                "GLOBAL_SPEND_LIMIT_USD precisa ser um numero finito e maior ou igual a zero"
            )
        return value

    @field_validator("ADMIN_API_KEY", mode="before")
    @classmethod
    def _blank_admin_key_means_unset(cls, value: object) -> object:
        """`ADMIN_API_KEY=` vazio (como vem no `.env.example`) significa "sem admin".

        Sem isto, um `.env` copiado do exemplo traz a string vazia e o admin
        ficaria "configurado" com um segredo que todo mundo conhece — o
        `Bearer ` (vazio) passaria a comparação.
        """
        if isinstance(value, str) and not value.strip():
            return None
        return value

    @field_validator("REDIS_SOCKET_TIMEOUT_SECONDS", "REDIS_SOCKET_CONNECT_TIMEOUT_SECONDS")
    @classmethod
    def _positive_redis_timeout(cls, value: float) -> float:
        """`0`/negativo não significa "sem limite" no redis-py: vira timeout
        imediato e derrubaria TODO comando ao Redis. Falha no boot em vez de
        deixar o gateway silenciosamente sem cache/rate limit.

        `nan`/`inf` passavam pelo `value <= 0` (qualquer comparação com nan é
        False): `inf` desligava o deadline em silêncio (de volta ao pool que
        pendura para sempre numa conexão meio-aberta) e `nan` ia direto para
        `socket_timeout`. Exigir `isfinite`, como os stacks irmãos já fazem nos
        timeouts deles.
        """
        if not math.isfinite(value) or value <= 0:
            raise ValueError(
                "os timeouts do Redis precisam ser finitos e maiores que zero"
            )
        return value

    @field_validator("RATE_LIMIT_REQUESTS", "RATE_LIMIT_WINDOW_SECONDS")
    @classmethod
    def _positive_rate_limit(cls, value: int) -> int:
        """`0` (ou negativo) não "desliga" o rate limit: ele some em silêncio.

        O limiter é um sorted set no Redis cuja chave recebe
        `EXPIRE key RATE_LIMIT_WINDOW_SECONDS` no MESMO pipeline do
        `ZADD`/`ZCARD` (`core/rate_limiter.py`). O Redis interpreta TTL `0` (ou
        negativo) como "apague a chave AGORA": a contagem zera a cada
        requisição, o `ZCARD` devolve 1 e o limite nunca é atingido — um
        controle de custo desarmado por uma linha do `.env`, sem nenhum sinal
        na subida (o `/health/ready` não sonda o limiter). Do outro lado,
        `RATE_LIMIT_REQUESTS=0` rejeita 100% do tráfego com 429, o que parece
        "Redis/limiter fora do ar" e não "configuração inválida".

        Falha no boot, como já acontece com os timeouts do Redis: um gateway
        que se recusa a subir com um valor inválido é melhor do que um que
        sobe sem o limite que o operador acredita estar valendo.
        """
        if value < 1:
            raise ValueError(
                "RATE_LIMIT_REQUESTS e RATE_LIMIT_WINDOW_SECONDS precisam ser maiores ou iguais a 1"
            )
        return value

    @field_validator("MAX_TOKENS_PER_REQUEST", "CACHE_TTL_SECONDS")
    @classmethod
    def _positive_int_tuning(cls, value: int) -> int:
        """Teto de tokens e TTL de cache precisam ser >= 1.

        `MAX_TOKENS_PER_REQUEST=0` (ou negativo) passa pelo guard do chat
        (`body.max_tokens is not None and body.max_tokens > limit`): qualquer
        `max_tokens` explícito vira 400 e a requisição sem o campo recebe
        `max_tokens=0` e falha no provedor — o gateway inteiro parece fora do
        ar sem nenhum erro no boot. `CACHE_TTL_SECONDS=0` não desliga o cache:
        o `SET ... EX 0` do Redis devolve `invalid expire time` (RedisError),
        que o `services/cache.py` ignora, então todo cache miss passa a chamar
        o provedor pago com o cache silenciosamente morto. Falhar no boot,
        como os limites acima, é melhor do que subir sem o que o operador
        acredita estar valendo.
        """
        if value < 1:
            raise ValueError(
                "MAX_TOKENS_PER_REQUEST e CACHE_TTL_SECONDS precisam ser maiores ou iguais a 1"
            )
        return value


@lru_cache
def get_settings() -> Settings:
    """Return the process-wide cached Settings instance."""
    return Settings()
