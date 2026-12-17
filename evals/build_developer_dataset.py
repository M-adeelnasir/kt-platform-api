"""Author the v1 source-checked seed. Refuses to overwrite a frozen dataset.

    uv run python -m evals.build_developer_dataset --output evals/datasets/kt_developer_v1.json

Anchors are resolved BEFORE benchmarking. Updating sources requires a new dataset
version and label review; the evaluator always uses the frozen source text.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from ai.chunking import OVERLAP_WORDS, WORDS_PER_CHUNK
from evals.developer_dataset import (
    Category,
    DeveloperDataset,
    DeveloperQuestion,
    SourceFile,
    SpanJudgment,
    sha256,
    snapshot_hash,
)
from evals.retrieval import _git_output


@dataclass(frozen=True)
class Anchor:
    path: str
    needle: str
    after: int = 0
    before: int = 0
    grade: int = 2
    rationale: str = "This code directly supports the stated expected behavior."


@dataclass(frozen=True)
class Draft:
    number: int
    group: str
    category: Category
    question: str
    claims: tuple[str, ...]
    anchors: tuple[Anchor, ...]
    split: Literal["dev", "test"] = "dev"
    absence: str = ""


DRAFTS = [
    Draft(
        1,
        "retrieval",
        "architecture",
        "How does a knowledge-base question restrict dense search to its workspace and KB?",
        ("The workspace supplies the vector namespace; knowledge_base_id is a metadata filter.",),
        (Anchor("ai/rag.py", "namespace=workspace.pinecone_namespace,", after=3),),
    ),
    Draft(
        2,
        "retrieval",
        "debugging",
        "What happens when search returns a vector whose chunk row has already been deleted?",
        ("The missing chunk is skipped rather than returned as evidence.",),
        (
            Anchor("ai/rag.py", "chunk = chunks.get(uuid.UUID(m.id))", after=2),
            Anchor(
                "core/connectors.py",
                "if doc_repo.get_by_external(source_id, doc.external_id)",
                after=1,
                grade=0,
                rationale="This skips existing source documents, not orphan vectors.",
            ),
        ),
    ),
    Draft(
        3,
        "retrieval",
        "behavior",
        "Which operations does retrieve_candidates perform between a query string and ranked matches?",
        ("It embeds the query and calls the vector store with the namespace, cutoff and filter.",),
        (Anchor("ai/retrieval.py", "vector = embedder.embed_query(query)", after=1),),
    ),
    Draft(
        4,
        "grounding",
        "behavior",
        "If the answer model returns malformed JSON, can the raw text become an answered response?",
        ("Schema validation fails and the parser returns a fixed abstention, not raw model text.",),
        (
            Anchor("ai/rag.py", "data = _AnswerPayload.model_validate_json(raw_text)", after=3),
            Anchor("ai/rag.py", "def _abstain()", after=5),
            Anchor(
                "core/synthesis.py",
                "Falls back to the original body",
                after=1,
                grade=0,
                rationale="The synthesis verifier's fallback is not the oracle answer parser.",
            ),
        ),
    ),
    Draft(
        5,
        "grounding",
        "behavior",
        "Does the oracle silently drop an out-of-range citation and retain the rest of the answer?",
        ("Any out-of-range reference rejects the entire answer with an abstention.",),
        (Anchor("ai/rag.py", "or any(idx < 1 or idx > len(chunks)", after=3, before=3),),
    ),
    Draft(
        6,
        "grounding",
        "unanswerable",
        "What measured entailment accuracy does KT's deployed NLI citation verifier achieve?",
        (),
        (),
        absence="The frozen source does not contain a deployed NLI verifier or its measured accuracy.",
    ),
    Draft(
        7,
        "ingestion",
        "architecture",
        "How are vector IDs linked to stored chunks, and what scope metadata is attached during ingestion?",
        ("Each vector ID is the chunk UUID; metadata includes workspace, KB and document IDs.",),
        (Anchor("core/ingest.py", "id=str(chunk.id),", after=6),),
    ),
    Draft(
        8,
        "ingestion",
        "configuration",
        "What word-window size and overlap does text ingestion use by default?",
        ("The default is 450 words per chunk with 68 overlapping words.",),
        (
            Anchor("ai/chunking.py", "WORDS_PER_CHUNK = 450", after=1),
            Anchor(
                "core/ingest.py",
                "pieces = chunk_text(text)",
                grade=1,
                rationale="The call connects the default chunker to ingestion.",
            ),
        ),
    ),
    Draft(
        9,
        "ingestion",
        "architecture",
        "Who owns the transaction in ingest_text versus ingest_text_standalone?",
        (
            "ingest_text leaves commit to its caller; the standalone wrapper uses session_scope, which commits or rolls back and closes.",
        ),
        (
            Anchor(
                "core/ingest.py",
                '"""Ingest one text document. Caller owns the transaction',
                after=1,
            ),
            Anchor("core/ingest.py", "with session_scope() as session:", after=3),
            Anchor("data/db.py", "session.commit()", after=7, before=1),
        ),
    ),
    Draft(
        10,
        "embedding",
        "lookup",
        "Which task prefixes are applied to document and query inputs before Ollama embedding?",
        ("Documents get search_document: and queries get search_query:.",),
        (Anchor("ai/embedder.py", 'return self._embed([f"search_document:', after=3),),
    ),
    Draft(
        11,
        "embedding",
        "configuration",
        "Which embedding model tag and vector dimension are configured as KT defaults?",
        (
            "Settings default to nomic-embed-text:latest and dimension 768; these are defaults, not runtime measurements.",
        ),
        (
            Anchor(
                "config/settings.py",
                'embed_model: str = Field(default="nomic-embed-text:latest")',
                after=1,
            ),
        ),
    ),
    Draft(
        12,
        "embedding",
        "unanswerable",
        "What is the measured GPU memory usage of the deployed embedding model under 100 concurrent queries?",
        (),
        (),
        absence="The source snapshot specifies model defaults but contains no such hardware/load measurement.",
    ),
    Draft(
        13,
        "sync",
        "debugging",
        "Why can changed connector content remain stale when its external ID stays the same?",
        (
            "sync_source skips a document as soon as get_by_external finds the same source/external ID, without comparing content.",
        ),
        (
            Anchor(
                "core/connectors.py",
                "if doc_repo.get_by_external(source_id, doc.external_id)",
                after=1,
            ),
        ),
    ),
    Draft(
        14,
        "sync",
        "behavior",
        "Does one connector document failing ingestion abort all remaining documents in the sync loop?",
        (
            "The loop catches each document's exception, records the error, and continues; it later stamps last_synced_at.",
        ),
        (
            Anchor("core/connectors.py", "except Exception as exc:  # one doc failing", after=3),
            Anchor("core/connectors.py", "src.last_synced_at =", before=3),
        ),
    ),
    Draft(
        15,
        "sync",
        "architecture",
        "How is the OAuth PKCE verifier carried from connection start to callback and then removed?",
        (
            "start_connection persists code_verifier in source.config_json; complete_connection reads and passes it to exchange_code, then clears it.",
        ),
        (
            Anchor(
                "core/connectors.py",
                'source.config_json = {**(source.config_json or {}), "code_verifier":',
                after=1,
            ),
            Anchor(
                "core/connectors.py",
                'cv = (source.config_json or {}).get("code_verifier")',
                after=2,
            ),
            Anchor("core/connectors.py", "# Clear the one-time verifier", after=3),
        ),
    ),
    Draft(
        16,
        "jobs",
        "architecture",
        "How does the text-ingest HTTP endpoint hand work to a Celery task and then to domain ingestion?",
        (
            "The endpoint commits the upload source and queues ingest_text_task; the task converts string IDs to UUIDs and calls ingest_text_standalone.",
        ),
        (
            Anchor("app/routers/knowledge.py", 'type="upload")', after=7),
            Anchor("jobs/tasks.py", "result = ingest_text_standalone(", after=5),
        ),
    ),
    Draft(
        17,
        "jobs",
        "configuration",
        "Which task does Celery Beat schedule for source polling, at what default interval, and what does it enqueue?",
        (
            "Beat schedules jobs.poll_sources every configured sync_poll_seconds (default 300); it queues sync_source_task for connected sources across workspaces.",
        ),
        (
            Anchor("jobs/celery_app.py", '"task": "jobs.poll_sources",', after=1),
            Anchor("config/settings.py", "sync_poll_seconds: int = Field(default=300)"),
            Anchor("jobs/tasks.py", "for ws in WorkspaceRepository(session).list_all():", after=4),
        ),
    ),
    Draft(
        18,
        "jobs",
        "unanswerable",
        "What sustained production ingestion throughput and availability SLO have been measured for KT?",
        (),
        (),
        absence="Task wiring is present, but the frozen source contains no production throughput study or availability commitment.",
    ),
    Draft(
        19,
        "identity",
        "architecture",
        "Which workspace and member does the current request context choose without an external identity provider?",
        (
            "It resolves the default workspace then that workspace's default member; repository ordering selects the earliest-created rows.",
        ),
        (
            Anchor("app/deps.py", "workspace = WorkspaceRepository(session).get_default()"),
            Anchor("app/deps.py", "member = MemberRepository(session, workspace.id).get_default()"),
            Anchor(
                "data/repositories.py",
                "stmt = select(Workspace).order_by(Workspace.created_at.asc()).limit(1)",
                after=1,
            ),
            Anchor("data/repositories.py", ".order_by(Member.created_at.asc())", after=3, before=2),
        ),
    ),
    Draft(
        20,
        "identity",
        "debugging",
        "What HTTP error does request-context resolution return when the seed workspace or member is missing?",
        (
            "Both missing-row paths raise HTTP 500 and instruct the caller to run alembic upgrade head.",
        ),
        (
            Anchor("app/deps.py", "if workspace is None:", after=6),
            Anchor("app/deps.py", "if member is None:", after=5),
        ),
    ),
    Draft(
        21,
        "identity",
        "unanswerable",
        "Which production OIDC issuer and audience does KT currently verify for user requests?",
        (),
        (),
        absence="This snapshot uses a seeded request identity and does not specify a production OIDC issuer/audience.",
    ),
    Draft(
        22,
        "product_data",
        "behavior",
        "In what order does the successor onboarding view present synthesized artifact kinds?",
        ("overview, glossary, gotcha, then gap; unrecognized kinds sort last.",),
        (
            Anchor(
                "core/onboarding.py", 'ARTIFACT_ORDER = ["overview", "glossary", "gotcha", "gap"]'
            ),
            Anchor("core/onboarding.py", "key=lambda i: ARTIFACT_ORDER.index", after=1, before=2),
        ),
    ),
    Draft(
        23,
        "product_data",
        "behavior",
        "How are repeated unanswered oracle questions normalized, grouped, and ordered for capture?",
        (
            "Only abstained questions are read; normalization lowercases, strips a trailing question mark and collapses whitespace; groups sort by count then last asked, descending.",
        ),
        (
            Anchor("core/insights.py", 'return " ".join(q.lower().strip().rstrip("?").split())'),
            Anchor(
                "core/insights.py",
                "rows = QaQueryRepository(session, workspace_id).list_for_kb(kb_id, abstained_only=True)",
            ),
            Anchor(
                "core/insights.py",
                "return sorted(groups.values(), key=lambda g: (g.count, g.last_asked), reverse=True)",
                before=5,
            ),
        ),
    ),
    Draft(
        24,
        "product_data",
        "lookup",
        "Which uniqueness key prevents duplicate source documents and how is the corresponding repository lookup scoped?",
        (
            "Documents have a unique source_id/external_id index; get_by_external also filters workspace_id.",
        ),
        (
            Anchor(
                "data/models.py",
                'Index("ix_documents_source_external", "source_id", "external_id", unique=True)',
            ),
            Anchor("data/repositories.py", "def get_by_external(self, source_id:", after=7),
        ),
    ),
    Draft(
        25,
        "token_encryption",
        "behavior",
        "How is the configured hex token-encryption secret converted into a Fernet key?",
        (
            "The hex value is decoded to 32 bytes and URL-safe-base64 encoded before Fernet construction.",
        ),
        (Anchor("core/crypto.py", "raw = bytes.fromhex(key_hex)", after=3),),
        split="test",
    ),
    Draft(
        26,
        "token_encryption",
        "behavior",
        "How does connector-token JSON cross the encryption and decryption boundary?",
        (
            "encrypt_json UTF-8-encodes serialized JSON and encrypts it; decrypt_json decrypts, decodes UTF-8 and parses JSON.",
        ),
        (
            Anchor("core/crypto.py", "return _fernet().encrypt(json.dumps(data).encode", before=1),
            Anchor("core/crypto.py", "decoded: dict[str, object] = json.loads", after=1),
        ),
        split="test",
    ),
    Draft(
        27,
        "token_encryption",
        "debugging",
        "What happens if TOKEN_ENCRYPTION_KEY is absent or decodes to a length other than 32 bytes?",
        (
            "The Fernet factory raises RuntimeError for either missing configuration or incorrect decoded length.",
        ),
        (Anchor("core/crypto.py", "if not key_hex:", after=5),),
        split="test",
    ),
    Draft(
        28,
        "interview",
        "behavior",
        "When finishing an interview, which transcript messages become indexed answers and how are repeat finishes deduplicated?",
        (
            "An AI question is paired with the next human answer; interview/id/message-index external IDs are checked before ingestion; pending question is cleared after the pair.",
        ),
        (
            Anchor("core/interview.py", "for i, m in enumerate(msgs):", after=9),
            Anchor("core/interview.py", "pending_q = None", before=2),
        ),
        split="test",
    ),
    Draft(
        29,
        "interview",
        "configuration",
        "How many source artifacts and characters per artifact can the interview digest use by default?",
        ("It takes up to 20 documents and at most 400 characters of each document's text.",),
        (
            Anchor("core/interview.py", "DOC_DIGEST_MAX = 20", after=1),
            Anchor("core/interview.py", "for d in docs[:DOC_DIGEST_MAX]:", after=3),
        ),
        split="test",
    ),
    Draft(
        30,
        "interview",
        "unanswerable",
        "What independently measured reduction in successor onboarding time has the interview engine achieved?",
        (),
        (),
        split="test",
        absence="The source describes interview behavior but contains no independently measured onboarding-time outcome.",
    ),
]


def build_dataset(root: Path) -> DeveloperDataset:
    sources: list[SourceFile] = []
    # Explicit code-only scope: never read .env, private attachments, tests, or eval answers.
    for directory in ("ai", "app", "config", "connectors", "core", "data", "jobs", "vector"):
        for path in sorted((root / directory).rglob("*.py")):
            text = path.read_text(encoding="utf-8")
            if text.strip():
                sources.append(
                    SourceFile(
                        path=path.relative_to(root).as_posix(), text=text, sha256=sha256(text)
                    )
                )
    by_path = {s.path: s for s in sources}
    questions: list[DeveloperQuestion] = []
    for draft in DRAFTS:
        judgments = []
        for anchor in draft.anchors:
            lines = by_path[anchor.path].text.splitlines()
            matches = [i for i, line in enumerate(lines) if anchor.needle in line]
            if len(matches) != 1:
                raise ValueError(f"anchor must resolve uniquely: {draft.number}, {anchor}")
            lo, hi = max(0, matches[0] - anchor.before), matches[0] + anchor.after + 1
            judgments.append(
                SpanJudgment(
                    path=anchor.path,
                    start_line=lo + 1,
                    end_line=hi,
                    quote="\n".join(lines[lo:hi]),
                    grade=anchor.grade,
                    rationale=anchor.rationale,
                )
            )
        questions.append(
            DeveloperQuestion(
                question_id=f"kt-{draft.number:03d}",
                group=draft.group,
                split=draft.split,
                category=draft.category,
                question=draft.question,
                answerable=bool(draft.claims),
                expected_claims=list(draft.claims),
                judgments=judgments,
                unanswerable_reason=draft.absence,
            )
        )
    status = _git_output(root, "status", "--porcelain")
    return DeveloperDataset.model_validate(
        {
            "schema_version": 1,
            "dataset_id": "kt_developer_v1",
            "created_on": "2026-12-13",
            "parent_git_revision": _git_output(root, "rev-parse", "HEAD"),
            "working_tree_dirty": status != "",
            "snapshot_sha256": snapshot_hash(sources),
            "review_status": "agent_checked_human_review_pending",
            "reviewer": "Codex",
            "words_per_chunk": WORDS_PER_CHUNK,
            "overlap_words": OVERLAP_WORDS,
            "sources": sources,
            "questions": questions,
        }
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("refusing to overwrite a frozen dataset; choose a new version/path")
    dataset = build_dataset(Path(__file__).resolve().parents[1])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(dataset.model_dump_json(indent=2) + "\n", encoding="utf-8")
    schema_path = args.output.with_suffix(".schema.json")
    schema_path.write_text(
        json.dumps(DeveloperDataset.model_json_schema(), indent=2) + "\n", "utf-8"
    )
    print(f"Saved {len(dataset.questions)} source-checked questions to {args.output}")


if __name__ == "__main__":
    main()
