"""Follow-ups, abstention reasons, cancellation, the model window, and the repository list."""

from __future__ import annotations

import asyncio
import threading
import uuid
from collections.abc import Iterator
from unittest.mock import Mock

import pytest

from ai.cancellation import RequestCancelled, cancellable
from ai.conversation import joined_question
from ai.llm import GenerationError, OllamaLLMProvider
from ai.nli import NliScores
from ai.python_references import importing_roots
from ai.rag import ContextChunk, generate_grounded_answer
from ai.token_budget import estimate_tokens, fitting
from ai.types import LLMMessage, LLMResult
from ai.verification import verify_claims
from app.routers.knowledge import _until_disconnected
from config.settings import Settings
from data.models import QaQuery
from tests.test_repository_publication import (
    Embedder,
    Environment,
    FaultStore,
    client,
    environment,
    manifest,
    publish,
)

__all__ = ["environment"]

ANSWER = '{"answer":"It is true.","citations":[1],"abstained":false}'


@pytest.fixture
def llm(environment: Environment, monkeypatch: pytest.MonkeyPatch) -> Mock:
    store = FaultStore()
    publish(environment, manifest("1"), store)
    model = Mock(spec=["generate"])
    model.generate.return_value = LLMResult(text=ANSWER, model="stub")
    monkeypatch.setattr("ai.rag.get_settings", lambda: Settings(_env_file=None))
    monkeypatch.setattr("ai.rag.get_embedder", lambda: Embedder())
    monkeypatch.setattr("ai.rag.get_vector_store", lambda: store)
    monkeypatch.setattr("ai.rag.get_llm", lambda: model)
    return model


def ask(env: Environment, question: str, **body: object) -> dict[str, object]:
    response = client(env).post(
        f"/knowledge-bases/{env.kb.id}/ask", json={"question": question, **body}
    )
    assert response.status_code == 200, response.text
    return dict(response.json())


def prompt(model: Mock) -> str:
    return str(model.generate.call_args.args[0][1].content)


def test_follow_up_searches_and_prompts_with_its_earlier_questions(
    environment: Environment, llm: Mock
) -> None:
    first = ask(environment, "What is scope_1?")
    assert first["searched_question"] is None
    assert "Earlier questions" not in prompt(llm)
    second = ask(environment, "And its value?", follow_up_to=first["query_id"])
    assert second["searched_question"] == "What is scope_1? And its value?"
    third = ask(environment, "Why?", follow_up_to=second["query_id"])
    assert third["searched_question"] == "What is scope_1? And its value? Why?"
    text = prompt(llm)
    assert "- What is scope_1?\n- And its value?" in text and text.endswith("Question: Why?")
    # Generated text is not evidence and must not be fed back.
    assert "It is true." not in text
    saved = environment.session.get(QaQuery, uuid.UUID(str(third["query_id"])))
    assert saved is not None and saved.question == "Why?"
    history = client(environment).get(f"/knowledge-bases/{environment.kb.id}/answers").json()
    parents = {i["query_id"]: i["assessment"]["follow_up_to"] for i in history["items"]}
    assert parents[third["query_id"]] == second["query_id"] and parents[first["query_id"]] is None


def test_follow_up_to_an_unknown_or_foreign_answer_is_not_found(
    environment: Environment, llm: Mock
) -> None:
    from data.models import KnowledgeBase

    other = KnowledgeBase(workspace_id=environment.workspace.id, subject_person_name="Other")
    environment.session.add(other)
    environment.session.flush()
    foreign = QaQuery(
        workspace_id=environment.workspace.id,
        knowledge_base_id=other.id,
        question="PRIVATE question",
        citations_json=[],
    )
    environment.session.add(foreign)
    environment.session.commit()
    for query_id in (uuid.uuid4(), foreign.id):
        response = client(environment).post(
            f"/knowledge-bases/{environment.kb.id}/ask",
            json={"question": "Why?", "follow_up_to": str(query_id)},
        )
        assert response.status_code == 404 and "PRIVATE" not in response.text
    llm.generate.assert_not_called()


def test_earlier_questions_are_bounded_and_blank_questions_rejected(
    environment: Environment,
) -> None:
    assert joined_question(["a", "b", "c", "d"], " e ") == "b c d e"
    for question in ("", "   ", "x" * 4001):
        response = client(environment).post(
            f"/knowledge-bases/{environment.kb.id}/ask", json={"question": question}
        )
        assert response.status_code == 422


@pytest.mark.parametrize(
    "raw,reason",
    [
        ("not json", "invalid_output"),
        ('{"answer":"x","citations":[9],"abstained":false}', "invalid_output"),
        ('{"answer":"","citations":[],"abstained":true}', "model_abstained"),
    ],
)
def test_abstention_reports_its_reason(
    environment: Environment, llm: Mock, raw: str, reason: str
) -> None:
    llm.generate.return_value = LLMResult(text=raw, model="stub")
    result = ask(environment, "What is scope_1?")
    assert result["abstained"] and result["abstention_reason"] == reason


def test_gaps_name_the_whole_follow_up_and_leave_out_format_failures(
    environment: Environment, llm: Mock
) -> None:
    first = ask(environment, "What is scope_1?")
    llm.generate.return_value = LLMResult(
        text='{"answer":"","citations":[],"abstained":true}', model="stub"
    )
    ask(environment, "Why?", follow_up_to=first["query_id"])
    llm.generate.return_value = LLMResult(text="not json", model="stub")
    ask(environment, "Broken reply?")
    gaps = client(environment).get(f"/knowledge-bases/{environment.kb.id}/unanswered").json()
    assert [g["question"] for g in gaps] == ["What is scope_1? Why?"]


def test_prompt_never_exceeds_the_model_window(monkeypatch: pytest.MonkeyPatch) -> None:
    model = Mock(spec=["generate"])
    model.generate.return_value = LLMResult(text=ANSWER, model="stub")
    monkeypatch.setattr("ai.rag.get_llm", lambda: model)
    monkeypatch.setattr("ai.rag.get_settings", lambda: Settings(_env_file=None, llm_num_ctx=2048))
    passages = [ContextChunk(str(i), "doc", f"passage_{i} " + "word " * 300) for i in range(5)]
    passages.insert(1, ContextChunk("huge", "doc", "oversized " * 5000))
    result = generate_grounded_answer("Which?", passages)
    sent = model.generate.call_args.args[0]
    assert sum(estimate_tokens(m.content) for m in sent) <= 2048 - 1024 + 8
    assert "passage_0" in sent[1].content and "oversized" not in sent[1].content
    assert result.citations[0].chunk_id == "0"
    model.generate.reset_mock()
    nothing = generate_grounded_answer("Which?", passages[1:2])
    assert nothing.abstention_reason == "no_context"
    model.generate.assert_not_called()


def test_token_estimate_errs_high_for_dense_text() -> None:
    # Digits are one token each in the Qwen2.5 tokenizer, unlike ordinary words.
    assert estimate_tokens("1234567890" * 10) >= 100
    assert estimate_tokens("the worker retries five times") >= 5
    assert estimate_tokens("") == 1
    assert fitting([5, 100, 5], 10) == [0, 2]


class Stream:
    """An Ollama stream that records whether it was closed early."""

    def __init__(self, parts: list[dict[str, object]]) -> None:
        self.parts, self.closed = parts, False

    def __iter__(self) -> Iterator[dict[str, object]]:
        yield from self.parts

    def close(self) -> None:
        self.closed = True


def part(text: str, done: bool = False) -> dict[str, object]:
    return {"message": {"content": text}, "done": done, "eval_count": 2}


def test_streamed_generation_matches_and_stops_on_cancellation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ollama = Mock()
    monkeypatch.setattr("ai.llm.Client", Mock(return_value=ollama))
    provider = OllamaLLMProvider("http://test", "model", 8192)
    messages = [LLMMessage(role="user", content="q")]
    ollama.chat.return_value = Stream([part("a"), part("b", done=True)])
    with cancellable(lambda: False):
        assert provider.generate(messages, json_mode=True).text == "ab"
    assert ollama.chat.call_args.kwargs["stream"] is True
    assert ollama.chat.call_args.kwargs["format"] == "json"

    checks = iter([False, False, True])
    stream = Stream([part("a"), part("b"), part("c", done=True)])
    ollama.chat.return_value = stream
    with cancellable(lambda: next(checks)), pytest.raises(RequestCancelled):
        provider.generate(messages)
    assert stream.closed

    ollama.chat.return_value = Stream([part("half")])
    with cancellable(lambda: False), pytest.raises(GenerationError):
        provider.generate(messages)


def test_cancelled_question_saves_nothing(environment: Environment, llm: Mock) -> None:
    from ai.rag import answer_question

    stopped = threading.Event()

    def generate(*args: object, **kwargs: object) -> LLMResult:
        stopped.set()
        return LLMResult(text=ANSWER, model="stub")

    llm.generate.side_effect = generate
    with cancellable(stopped.is_set), pytest.raises(RequestCancelled):
        answer_question(
            environment.session,
            workspace=environment.workspace,
            knowledge_base_id=environment.kb.id,
            question="What is scope_1?",
        )
    assert environment.session.query(QaQuery).count() == 0


def test_disconnect_signals_the_working_thread() -> None:
    stopped = threading.Event()
    request = Mock()

    async def disconnected() -> bool:
        return True

    request.is_disconnected = disconnected

    def work() -> str:
        assert stopped.wait(5)
        raise RequestCancelled("stopped")

    with pytest.raises(RequestCancelled):
        asyncio.run(_until_disconnected(request, work, stopped))


def test_report_mode_keeps_the_answer_and_its_failed_checks() -> None:
    raw = (
        '{"claims":[{"kind":"prose","text":"Retries five times.","citations":[1]}],'
        '"abstained":false}'
    )
    context = [ContextChunk("a", "doc", "The worker does not retry.")]
    nli = Mock()
    nli.score.return_value = [NliScores(0.98, 0.01, 0.01)]
    assert verify_claims(raw, context, nli).abstention_reason == "claims_rejected"
    shown = verify_claims(raw, context, nli, reject_unsupported=False)
    assert not shown.abstained and shown.answer == "Retries five times."
    assert shown.verification is not None
    assert shown.verification.status == "contradicted"
    assert shown.verification.reason == "claim_not_established"
    fact = (
        '{"claims":[{"kind":"source_fact","fact_id":"sf_' + "0" * 64 + '","citations":[1]}],'
        '"abstained":false}'
    )
    assert verify_claims(fact, context, nli, reject_unsupported=False).abstained


def test_repository_list_is_scoped_and_shows_index_readiness(
    environment: Environment, llm: Mock
) -> None:
    api = client(environment)
    rows = api.get(f"/knowledge-bases/{environment.kb.id}/repositories").json()
    assert [(r["source_id"], r["commit"], r["index_ready"]) for r in rows] == [
        (str(environment.source.id), "1" * 40, True)
    ]
    assert api.get(f"/knowledge-bases/{uuid.uuid4()}/repositories").status_code == 404


def test_importing_roots_suggests_only_folders_that_are_imported() -> None:
    texts = ["from pkg.impl import work\n", "import other\n"]
    assert importing_roots("src/pkg/impl.py", texts) == ["src"]
    assert importing_roots("src/pkg/impl.py", texts, current="src") == []
    assert importing_roots("src/pkg/impl.py", ["from pkg.implementation import x"]) == []


def test_titles_are_embedded_but_never_stored(
    environment: Environment, monkeypatch: pytest.MonkeyPatch
) -> None:
    from core.repository_snapshot import SnapshotError
    from data.snapshots import SnapshotRepository

    embedded: list[str] = []

    def record(self: Embedder, texts: list[str]) -> list[list[float]]:
        embedded.extend(texts)
        return [[1.0, 0.0] for _ in texts]

    monkeypatch.setattr(Embedder, "embed_documents", record)
    monkeypatch.setattr(
        "core.repository_ingest.get_settings",
        lambda: Settings(_env_file=None, embed_titles_enabled=True),
    )
    published = publish(environment, manifest("1"), FaultStore())
    assert embedded[0].startswith("Title: src/a.py\n\nscope_1")
    stored = SnapshotRepository(environment.session, environment.workspace.id).chunks(
        published.snapshot_id
    )
    assert stored[0].text.startswith("scope_1")
    # A source never mixes vectors made with and without titles.
    monkeypatch.setattr("core.repository_ingest.get_settings", lambda: Settings(_env_file=None))
    with pytest.raises(SnapshotError, match="profile differs"):
        publish(environment, manifest("2"), FaultStore())
