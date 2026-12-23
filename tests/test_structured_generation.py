"""Schema-capable generation preserves strict parsing and legacy provider compatibility."""

from __future__ import annotations

from unittest.mock import Mock

import pytest

from ai.llm import OllamaLLMProvider
from ai.rag import ContextChunk, _AnswerPayload, generate_grounded_answer
from ai.types import LLMMessage, LLMResult
from config.settings import Settings
from tests.test_repository_publication import Environment, client, environment

__all__ = ["environment"]


class PlainProvider:
    def __init__(self) -> None:
        self.calls: list[bool] = []

    def generate(
        self,
        messages: list[LLMMessage],
        *,
        json_mode: bool = False,
        temperature: float | None = None,
    ) -> LLMResult:
        self.calls.append(json_mode)
        return LLMResult(
            model="test", text='{"answer":"Five retries.","citations":[1],"abstained":false}'
        )


class SchemaProvider(PlainProvider):
    def __init__(self, *, raw: str | None = None) -> None:
        super().__init__()
        self.schemas: list[dict[str, object]] = []
        self.raw = raw

    def generate_structured(
        self,
        messages: list[LLMMessage],
        *,
        schema: dict[str, object],
        temperature: float | None = None,
    ) -> LLMResult:
        self.schemas.append(schema)
        return LLMResult(
            model="test",
            text=self.raw or '{"answer":"Five retries.","citations":[1],"abstained":false}',
        )


@pytest.mark.parametrize("enabled", [False, True])
def test_grounded_generation_selects_schema_capability_only_when_enabled(
    monkeypatch: pytest.MonkeyPatch,
    enabled: bool,
) -> None:
    provider = SchemaProvider()
    monkeypatch.setattr("ai.rag.get_llm", lambda: provider)
    monkeypatch.setattr("ai.rag.get_settings", lambda: Settings(structured_output_enabled=enabled))
    answer = generate_grounded_answer("Retries?", [ContextChunk("one", "doc", "Five retries.")])
    assert not answer.abstained
    assert len(provider.schemas) == int(enabled)
    assert provider.calls == ([] if enabled else [True])
    if enabled:
        assert provider.schemas[0] == _AnswerPayload.model_json_schema()


def test_legacy_provider_is_compatible_and_bad_structured_output_is_still_rejected(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("ai.rag.get_settings", lambda: Settings(structured_output_enabled=True))
    legacy = PlainProvider()
    monkeypatch.setattr("ai.rag.get_llm", lambda: legacy)
    context = [ContextChunk("one", "doc", "Five retries.")]
    assert not generate_grounded_answer("Retries?", context).abstained
    assert legacy.calls == [True]
    bad = SchemaProvider(raw='{"answer":"Unverified text","citations":[99],"abstained":false}')
    monkeypatch.setattr("ai.rag.get_llm", lambda: bad)
    rejected = generate_grounded_answer("Retries?", context)
    assert rejected.abstained and "Unverified" not in rejected.answer


def test_ollama_adapter_passes_exact_schema_and_output_budget(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = Mock()
    client.chat.return_value = {"message": {"content": "{}"}}
    monkeypatch.setattr("ai.llm.Client", Mock(return_value=client))
    provider = OllamaLLMProvider("http://test", "model", 8192, max_output_tokens=128)
    schema = _AnswerPayload.model_json_schema()
    provider.generate_structured([], schema=schema, temperature=0)
    assert client.chat.call_args.kwargs["format"] == schema
    assert client.chat.call_args.kwargs["options"]["num_predict"] == 128


def test_recording_wrapper_preserves_schema_generation_and_raw_result() -> None:
    from evals.recording import RecordingLLM

    provider = SchemaProvider()
    recorder = RecordingLLM(provider)
    result = recorder.generate_structured([], schema=_AnswerPayload.model_json_schema())
    assert recorder.last == result and len(provider.schemas) == 1


def test_verification_schema_retains_the_claim_contract(monkeypatch: pytest.MonkeyPatch) -> None:
    provider = SchemaProvider(raw='{"claims":[],"abstained":true}')
    monkeypatch.setattr("ai.rag.get_llm", lambda: provider)
    monkeypatch.setattr("ai.rag.get_nli", lambda: Mock())
    monkeypatch.setattr(
        "ai.rag.get_settings",
        lambda: Settings(structured_output_enabled=True, verification_enabled=True),
    )
    result = generate_grounded_answer("Unknown?", [ContextChunk("one", "doc", "Five retries.")])
    assert result.abstained and result.verification is not None
    assert provider.schemas[0]["required"] == ["claims", "abstained"]


def test_schema_service_failure_is_explicit_and_never_retried_unconstrained(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import httpx

    from ai.llm import GenerationError, generate_contract

    client = Mock()
    client.chat.side_effect = httpx.ConnectError("PRIVATE provider payload")
    monkeypatch.setattr("ai.llm.Client", Mock(return_value=client))
    provider = OllamaLLMProvider("http://test", "model", 8192)
    with pytest.raises(GenerationError) as error:
        generate_contract(provider, [], schema=_AnswerPayload.model_json_schema())
    assert "PRIVATE" not in str(error.value) and client.chat.call_count == 1


@pytest.mark.parametrize("structured", [False, True])
def test_model_failure_returns_503_without_recording_an_answer(
    environment: Environment,
    monkeypatch: pytest.MonkeyPatch,
    structured: bool,
) -> None:
    import uuid

    import httpx
    from sqlalchemy import select

    from ai.rag import RetrievedChunk
    from data.models import QaQuery

    sdk = Mock()
    sdk.chat.side_effect = httpx.ConnectError("PRIVATE provider payload")
    monkeypatch.setattr("ai.llm.Client", Mock(return_value=sdk))
    provider = OllamaLLMProvider("http://test", "model", 8192)
    monkeypatch.setattr("ai.rag.get_llm", lambda: provider)
    monkeypatch.setattr(
        "ai.rag.get_settings", lambda: Settings(structured_output_enabled=structured)
    )
    monkeypatch.setattr(
        "ai.rag.retrieve",
        lambda *a, **k: [
            RetrievedChunk(
                chunk_id=uuid.uuid4(),
                document_id=uuid.uuid4(),
                text="Five retries.",
                score=1,
                title=None,
                url=None,
            )
        ],
    )
    response = client(environment).post(
        f"/knowledge-bases/{environment.kb.id}/ask", json={"question": "Retries?"}
    )
    assert response.status_code == 503
    assert response.json() == {"detail": "The answer model is temporarily unavailable."}
    assert environment.session.scalar(select(QaQuery)) is None
