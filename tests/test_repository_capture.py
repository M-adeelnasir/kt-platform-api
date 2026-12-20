"""Real Git object capture, without checkout changes, source execution, or network."""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

import pytest
from pydantic import ValidationError

from ai.chunking import chunk_source, chunk_text
from core.repository_snapshot import (
    CaptureLimits,
    SnapshotError,
    SnapshotManifest,
    capture_repository,
)
from evals.embedding_models import PROFILES
from scripts.repository_snapshot import PinnedEmbedder, main


def git(root: Path, *args: str, data: bytes | None = None) -> str:
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    env.update(GIT_CONFIG_GLOBAL=os.devnull, GIT_CONFIG_NOSYSTEM="1")
    result = subprocess.run(
        [
            "git",
            "-c",
            "user.name=Snapshot Test",
            "-c",
            "user.email=test@example.invalid",
            "-c",
            "core.autocrlf=false",
            "-C",
            str(root),
            *args,
        ],
        input=data,
        capture_output=True,
        check=True,
        env=env,
        timeout=15,
    )
    return result.stdout.decode("utf-8").strip()


@pytest.fixture
def repository(tmp_path: Path) -> Path:
    git(tmp_path, "init", "--template=")
    (tmp_path / "src").mkdir()
    (tmp_path / "src/a.py").write_bytes("# café\r\nanswer = 42\r\n".encode())
    (tmp_path / "src/secrets.py").write_text("NEVER_INDEX_THIS", encoding="utf-8")
    (tmp_path / "src/.env").write_text("NEVER_INDEX_ENV", encoding="utf-8")
    (tmp_path / "src/logo.png").write_bytes(b"not text")
    (tmp_path / "src-other").mkdir()
    (tmp_path / "src-other/out.py").write_text("outside = True", encoding="utf-8")
    git(tmp_path, "add", ".")
    git(tmp_path, "commit", "-m", "initial")
    return tmp_path


def test_capture_uses_fixed_commit_and_preserves_original_bytes(repository: Path) -> None:
    commit = git(repository, "rev-parse", "HEAD")
    (repository / "src/a.py").write_text("dirty = 'not committed'", encoding="utf-8")
    (repository / "src/untracked.py").write_text("untracked = True", encoding="utf-8")
    before = git(repository, "status", "--porcelain")
    manifest = capture_repository(
        repository, revision="HEAD", repository_key="test", include=["src"]
    )
    assert manifest.commit == commit
    assert [f.path for f in manifest.files] == ["src/a.py"]
    assert manifest.files[0].text.encode() == "# café\r\nanswer = 42\r\n".encode()
    assert set(manifest.excluded_paths) == {"src/secrets.py", "src/.env", "src/logo.png"}
    assert git(repository, "status", "--porcelain") == before
    replay = SnapshotManifest.model_validate_json(manifest.model_dump_json())
    assert replay.digest == manifest.digest
    assert replay.files[0].blob == git(repository, "rev-parse", f"{commit}:src/a.py")


@pytest.mark.parametrize(
    "include", [[], ["."], [".."], ["/src"], ["src/../other"], ["src/.env"], ["src\\a.py"]]
)
def test_invalid_allowlists_fail_before_git(repository: Path, include: list[str]) -> None:
    with pytest.raises(SnapshotError, match="allowlist"):
        capture_repository(repository, revision="HEAD", repository_key="test", include=include)


@pytest.mark.parametrize(
    "budget", ["max_files", "max_file_bytes", "max_total_bytes", "max_tree_bytes"]
)
def test_capture_budgets_fail_without_partial_manifest(repository: Path, budget: str) -> None:
    (repository / "src/b.py").write_text("second = 2", encoding="utf-8")
    git(repository, "add", "src/b.py")
    git(repository, "commit", "-m", "second")
    limits = CaptureLimits.model_validate({budget: 1})
    with pytest.raises(SnapshotError, match="budget"):
        capture_repository(
            repository, revision="HEAD", repository_key="test", include=["src"], limits=limits
        )


@pytest.mark.parametrize("mode", ["120000", "160000"])
def test_symlinks_and_submodules_are_never_followed(repository: Path, mode: str) -> None:
    oid = (
        git(repository, "rev-parse", "HEAD")
        if mode == "160000"
        else git(
            repository,
            "hash-object",
            "-w",
            "--stdin",
            data=b"../../outside",
        )
    )
    git(repository, "update-index", "--add", "--cacheinfo", f"{mode},{oid},src/link.py")
    git(repository, "commit", "-m", "special object")
    with pytest.raises(SnapshotError, match="symlink or submodule"):
        capture_repository(repository, revision="HEAD", repository_key="test", include=["src"])


@pytest.mark.parametrize("content", [b"\xff invalid utf8", b"binary\x00data"])
def test_non_text_source_is_rejected(repository: Path, content: bytes) -> None:
    (repository / "src/bad.py").write_bytes(content)
    git(repository, "add", "src/bad.py")
    git(repository, "commit", "-m", "invalid source")
    with pytest.raises(SnapshotError):
        capture_repository(repository, revision="HEAD", repository_key="test", include=["src"])


def test_source_spans_match_existing_children_and_original_line_coordinates() -> None:
    text = "# café\r\n" + "alpha beta\n" * 600
    pieces = chunk_source(text)
    assert [p.text for p in pieces] == [p.text for p in chunk_text(text)]
    assert len(pieces) > 1
    for piece in pieces:
        original = text[piece.start_char : piece.end_char]
        assert " ".join(original.split()) == piece.text
        assert piece.start_line == text.count("\n", 0, piece.start_char) + 1
        assert piece.end_line == text.count("\n", 0, piece.end_char - 1) + 1
    assert pieces[-1].end_char == len(text.rstrip())
    assert chunk_source(" \n") == []


def test_manifest_rejects_hash_tampering_and_source_outside_allowlist(repository: Path) -> None:
    original = capture_repository(
        repository, revision="HEAD", repository_key="test", include=["src"]
    )
    data = original.model_dump(mode="json")
    data["files"][0]["text"] = "tampered"
    with pytest.raises(ValidationError, match="hash"):
        SnapshotManifest.model_validate(data)
    with pytest.raises(ValidationError, match="allowlist"):
        SnapshotManifest.model_validate({**original.model_dump(), "include": ("elsewhere",)})


def test_capture_cli_needs_no_db_or_model(
    repository: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    output = tmp_path / "captured.json"
    assert (
        main(
            [
                "--repo",
                str(repository),
                "--repository-key",
                "test",
                "--include",
                "src",
                "--output",
                str(output),
            ]
        )
        == 0
    )
    summary = json.loads(capsys.readouterr().out)
    assert not summary["published"]
    assert (
        SnapshotManifest.model_validate_json(output.read_text(encoding="utf-8")).digest
        == summary["manifest_sha256"]
    )


def test_pinned_embedder_rejects_changed_artifact_before_returning_vectors() -> None:
    from unittest.mock import Mock

    provider = Mock(dim=2)
    provider.embed_documents.return_value = [[1.0, 0.0]]
    guarded = PinnedEmbedder(provider, lambda: "changed", "expected")
    with pytest.raises(SnapshotError, match="artifact changed"):
        guarded.embed_documents(["source"])


def test_snapshot_smoke_exports_real_git_and_live_adapter_evidence(
    repository: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from unittest.mock import Mock

    from evals.snapshot_smoke import main as smoke_main

    provider = Mock(dim=2)
    provider.embed_documents.side_effect = lambda texts: [[1.0, 0.0] for _ in texts]
    provider.embed_query.return_value = [1.0, 0.0]
    profile = Mock(model="stub", dimensions=2, document_prefix="doc: ", query_prefix="query: ")
    profile.build.return_value = provider
    monkeypatch.setitem(PROFILES, "nomic", profile)
    monkeypatch.setattr("evals.snapshot_smoke._digest", Mock(return_value="pinned"))
    output = tmp_path / "smoke.json"
    assert (
        smoke_main(
            [
                "--repo",
                str(repository),
                "--repository-key",
                "test",
                "--include",
                "src",
                "--output",
                str(output),
            ]
        )
        == 0
    )
    report = json.loads(output.read_text(encoding="utf-8"))
    assert report["snapshot_commit"] == git(repository, "rev-parse", "HEAD")
    assert report["live_retrieval_adapter_exercised"]
    assert not report["production_database_or_vectors_written"]
    assert not report["quality_or_load_benchmark"]
    assert report["evidence"][0]["text"] == "# café\r\nanswer = 42"
    assert report["evidence"][0]["reference"]["commit"] == report["snapshot_commit"]
    provider.embed_query.assert_called_once()


def test_sha256_git_object_format_interoperates_with_capture(tmp_path: Path) -> None:
    git(tmp_path, "init", "--template=", "--object-format=sha256")
    (tmp_path / "src").mkdir()
    (tmp_path / "src/a.py").write_bytes("# café\nanswer = 42\n".encode())
    git(tmp_path, "add", ".")
    git(tmp_path, "commit", "-m", "sha256 source")
    captured = capture_repository(tmp_path, revision="HEAD", repository_key="test", include=["src"])
    assert len(captured.commit) == len(captured.tree) == len(captured.files[0].blob) == 64
    assert captured.files[0].blob == git(tmp_path, "rev-parse", "HEAD:src/a.py")


def test_cli_records_explicit_ast_policy_without_publishing(
    repository: Path, tmp_path: Path
) -> None:
    from ai.code_chunking import AST_POLICY

    output = tmp_path / "ast-manifest.json"
    assert (
        main(
            [
                "--repo",
                str(repository),
                "--repository-key",
                "test",
                "--include",
                "src",
                "--chunking-policy",
                AST_POLICY,
                "--output",
                str(output),
            ]
        )
        == 0
    )
    captured = SnapshotManifest.model_validate_json(output.read_text(encoding="utf-8"))
    assert captured.policy == AST_POLICY
