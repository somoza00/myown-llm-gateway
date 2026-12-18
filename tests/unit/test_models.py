"""Unit tests for ChatRequest's request-size guards: message count and content length."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from llm_gateway.models.api import ChatRequest, ChatResponse, Usage


def _messages(n: int) -> list[dict[str, str]]:
    return [{"role": "user", "content": "hi"} for _ in range(n)]


def test_accepts_a_reasonable_number_of_messages() -> None:
    ChatRequest(model="m", messages=_messages(100))


def test_rejects_too_many_messages() -> None:
    with pytest.raises(ValidationError):
        ChatRequest(model="m", messages=_messages(101))


def test_accepts_a_reasonably_long_message() -> None:
    ChatRequest(model="m", messages=[{"role": "user", "content": "x" * 50_000}])


def test_rejects_an_excessively_long_message() -> None:
    with pytest.raises(ValidationError):
        ChatRequest(model="m", messages=[{"role": "user", "content": "x" * 50_001}])


def test_model_name_up_to_the_usage_log_column_length_is_accepted() -> None:
    """`model` até o tamanho da coluna `usage_logs.model` (128) continua válido."""
    from llm_gateway.storage.orm import UsageLog

    column_length = UsageLog.__table__.columns["model"].type.length
    assert column_length == 128  # o limite do ChatRequest abaixo acompanha a coluna
    ChatRequest(model="m" * column_length, messages=_messages(1))


def test_model_name_longer_than_the_usage_log_column_is_rejected() -> None:
    """>128 chars não cabe em `usage_logs.model` (VARCHAR(128)) no Postgres.

    Sem o limite, a linha de erro (`model_not_found`) da task fire-and-forget
    falhava no INSERT e era descartada — o SQLite dos testes não impõe VARCHAR,
    então o bug só aparecia no banco real.
    """
    from llm_gateway.storage.orm import UsageLog

    column_length = UsageLog.__table__.columns["model"].type.length
    with pytest.raises(ValidationError):
        ChatRequest(model="m" * (column_length + 1), messages=_messages(1))


def test_rejects_empty_model_name() -> None:
    with pytest.raises(ValidationError):
        ChatRequest(model="", messages=_messages(1))


def test_accepts_penalties_in_range() -> None:
    ChatRequest(model="m", messages=_messages(1), frequency_penalty=0.5, presence_penalty=1.0)


def test_rejects_penalties_out_of_range() -> None:
    with pytest.raises(ValidationError):
        ChatRequest(model="m", messages=_messages(1), frequency_penalty=3.0)
    with pytest.raises(ValidationError):
        ChatRequest(model="m", messages=_messages(1), presence_penalty=-3.0)


def test_accepts_top_p_in_range() -> None:
    ChatRequest(model="m", messages=_messages(1), top_p=0.9)


def test_rejects_top_p_out_of_range() -> None:
    with pytest.raises(ValidationError):
        ChatRequest(model="m", messages=_messages(1), top_p=1.5)
    with pytest.raises(ValidationError):
        ChatRequest(model="m", messages=_messages(1), top_p=0.0)


def test_rejects_conversation_without_a_user_message() -> None:
    with pytest.raises(ValidationError, match="role 'user'"):
        ChatRequest(model="m", messages=[{"role": "system", "content": "be nice"}])


def test_accepts_conversation_with_user_among_others() -> None:
    ChatRequest(
        model="m",
        messages=[
            {"role": "system", "content": "be nice"},
            {"role": "user", "content": "hi"},
        ],
    )


def test_accepts_stop_as_string_or_up_to_four_sequences() -> None:
    ChatRequest(model="m", messages=_messages(1), stop="###")
    ChatRequest(model="m", messages=_messages(1), stop=["###", "</answer>"])


def test_rejects_blank_stop_sequence() -> None:
    with pytest.raises(ValidationError):
        ChatRequest(model="m", messages=_messages(1), stop="")
    with pytest.raises(ValidationError):
        ChatRequest(model="m", messages=_messages(1), stop=["ok", ""])


def test_rejects_more_than_four_stop_sequences() -> None:
    with pytest.raises(ValidationError):
        ChatRequest(model="m", messages=_messages(1), stop=["a", "b", "c", "d", "e"])


def test_accepts_seed_and_user() -> None:
    ChatRequest(model="m", messages=_messages(1), seed=42, user="user-123")


def test_rejects_oversized_user_field() -> None:
    with pytest.raises(ValidationError):
        ChatRequest(model="m", messages=_messages(1), user="x" * 256)


def test_usage_clamps_negative_token_counts_to_zero() -> None:
    """Token negativo do upstream não pode virar custo negativo (bypass do spend cap)."""
    usage = Usage(prompt_tokens=-100_000, completion_tokens=-5, total_tokens=-100_005)
    assert usage.prompt_tokens == 0
    assert usage.completion_tokens == 0
    assert usage.total_tokens == 0


def test_usage_from_upstream_payload_clamps_negatives_but_keeps_positives() -> None:
    """O caminho real é `ChatResponse.model_validate(json do provedor)`."""
    response = ChatResponse.model_validate(
        {
            "id": "x",
            "created": 0,
            "model": "gpt-4o",
            "choices": [{"index": 0, "message": {"role": "assistant", "content": "hi"}}],
            "usage": {"prompt_tokens": -10, "completion_tokens": 7, "total_tokens": -3},
        }
    )
    assert response.usage.prompt_tokens == 0
    assert response.usage.completion_tokens == 7
    assert response.usage.total_tokens == 0


def test_accepts_response_format_json_object() -> None:
    """JSON mode: `{"type": "json_object"}` é aceito como está."""
    request = ChatRequest(
        model="m", messages=_messages(1), response_format={"type": "json_object"}
    )
    assert request.response_format == {"type": "json_object"}


def test_accepts_response_format_json_schema() -> None:
    """`json_schema` com o objeto de schema é aceito (structured outputs)."""
    schema = {"name": "resposta", "schema": {"type": "object"}}
    request = ChatRequest(
        model="m",
        messages=_messages(1),
        response_format={"type": "json_schema", "json_schema": schema},
    )
    assert request.response_format is not None
    assert request.response_format["json_schema"] == schema


def test_response_format_is_optional() -> None:
    assert ChatRequest(model="m", messages=_messages(1)).response_format is None


def test_rejects_unknown_response_format_type() -> None:
    """Tipo desconhecido é rejeitado na borda (422), não no upstream (400)."""
    with pytest.raises(ValidationError, match="response_format.type"):
        ChatRequest(model="m", messages=_messages(1), response_format={"type": "xml"})


def test_rejects_json_schema_without_schema_object() -> None:
    with pytest.raises(ValidationError, match="exige o objeto 'json_schema'"):
        ChatRequest(model="m", messages=_messages(1), response_format={"type": "json_schema"})


def test_max_completion_tokens_is_normalized_into_max_tokens() -> None:
    """`max_completion_tokens` (nome atual da OpenAI) vira `max_tokens` na entrada.

    Sem isto o campo era descartado em silêncio e o teto pedido pelo cliente nunca
    chegava ao provedor.
    """
    request = ChatRequest(model="m", messages=_messages(1), max_completion_tokens=256)
    assert request.max_tokens == 256


def test_max_completion_tokens_is_not_forwarded_upstream() -> None:
    """O corpo enviado ao provedor (model_dump) tem só `max_tokens`.

    Mandar os dois campos faria a OpenAI recusar a requisição (400) — a tradução
    existe justamente para o payload continuar num único nome.
    """
    request = ChatRequest(model="m", messages=_messages(1), max_completion_tokens=256)
    payload = request.model_dump(exclude_none=True)
    assert payload["max_tokens"] == 256
    assert "max_completion_tokens" not in payload


def test_rejects_both_max_tokens_and_max_completion_tokens() -> None:
    """Os dois campos juntos são ambíguos: falha na borda, não escolhe um."""
    with pytest.raises(ValidationError, match="não os dois"):
        ChatRequest(
            model="m", messages=_messages(1), max_tokens=10, max_completion_tokens=20
        )


def test_null_max_completion_tokens_is_ignored() -> None:
    """`max_completion_tokens: null` é "não informado", não erro."""
    request = ChatRequest.model_validate(
        {"model": "m", "messages": _messages(1), "max_completion_tokens": None}
    )
    assert request.max_tokens is None
