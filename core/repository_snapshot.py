"""Bounded capture of committed UTF-8 Git blobs. Never checkout or execute source."""

from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import threading
from pathlib import Path, PurePosixPath
from typing import Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

from ai.code_chunking import WORD_POLICY, ChunkPolicy

OBJECT_ID = r"(?:[0-9a-f]{40}|[0-9a-f]{64})"
POLICY = WORD_POLICY
DENIED_PARTS = {
    ".git",
    ".venv",
    "venv",
    "node_modules",
    ".codex",
    ".agents",
    "__pycache__",
    ".local_vectors",
    ".models",
    ".repository_snapshots",
    "attachments",
    "datasets",
    "dist",
    "build",
}
EXTENSIONS = {".py", ".md", ".txt", ".toml"}


class SnapshotError(RuntimeError):
    """Capture or publication failed without authorizing partial current evidence."""


def text_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def blob_hash(text: str, *, object_id_length: int = 40) -> str:
    """Standard Git blob encoding, for functional source/object-ID consistency only."""
    if object_id_length not in (40, 64):
        raise ValueError("unsupported Git object ID length")
    content = text.encode("utf-8")
    encoded = f"blob {len(content)}\0".encode("ascii") + content
    digest = (
        hashlib.sha1(encoded, usedforsecurity=False)
        if object_id_length == 40
        else hashlib.sha256(encoded)
    )
    return digest.hexdigest()


def valid_path(path: str) -> bool:
    pure = PurePosixPath(path)
    return bool(path) and (
        bool(pure.parts)
        and not pure.is_absolute()
        and pure.as_posix() == path
        and ".." not in pure.parts
        and "\\" not in path
        and ":" not in path
        and not any(ord(c) < 32 or ord(c) == 127 for c in path)
        and len(path.encode("utf-8")) <= 384
    )


def denied_path(path: str) -> bool:
    parts = PurePosixPath(path.casefold()).parts
    if not parts:
        return True
    name = parts[-1]
    return (
        any(part in DENIED_PARTS or part.startswith(".env") for part in parts)
        or name.startswith(("credentials", "secrets", "id_rsa", "id_ed25519"))
        or PurePosixPath(name).suffix in {".pem", ".key", ".p12", ".pfx"}
    )


class CaptureLimits(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    max_files: int = Field(default=256, ge=1, le=1000)
    max_file_bytes: int = Field(default=200000, ge=1, le=1000000)
    max_total_bytes: int = Field(default=4000000, ge=1, le=20000000)
    max_tree_bytes: int = Field(default=4000000, ge=1, le=20000000)
    command_timeout_seconds: float = Field(default=15, gt=0, le=60, allow_inf_nan=False)


class SnapshotFile(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    path: str
    blob: str = Field(pattern=f"^{OBJECT_ID}$")
    text: str
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")

    @model_validator(mode="after")
    def check_file(self) -> Self:
        if not valid_path(self.path) or denied_path(self.path):
            raise ValueError("unsafe snapshot path")
        if PurePosixPath(self.path).suffix.casefold() not in EXTENSIONS:
            raise ValueError("unsupported snapshot extension")
        if "\x00" in self.text or text_hash(self.text) != self.sha256:
            raise ValueError("invalid snapshot text/hash")
        if self.blob != blob_hash(self.text, object_id_length=len(self.blob)):
            raise ValueError("Git blob ID differs from source content")
        return self


class SnapshotManifest(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    schema_version: Literal[1] = 1
    policy: ChunkPolicy = WORD_POLICY
    repository_key: str = Field(pattern=r"^[a-zA-Z0-9][a-zA-Z0-9._-]{0,127}$")
    commit: str = Field(pattern=f"^{OBJECT_ID}$")
    tree: str = Field(pattern=f"^{OBJECT_ID}$")
    include: tuple[str, ...]
    limits: CaptureLimits = Field(default_factory=CaptureLimits)
    files: tuple[SnapshotFile, ...]
    excluded_paths: tuple[str, ...] = ()

    @model_validator(mode="after")
    def check_manifest(self) -> Self:
        if not self.include or any(not valid_path(p) or denied_path(p) for p in self.include):
            raise ValueError("an explicit safe path allowlist is required")
        paths = [f.path for f in self.files]
        if len(set(paths)) != len(paths) or paths != sorted(paths):
            raise ValueError("snapshot file paths must be unique and sorted")
        if any(
            not any(f.path == p or f.path.startswith(p + "/") for p in self.include)
            for f in self.files
        ):
            raise ValueError("snapshot file is outside the allowlist")
        sizes = [len(f.text.encode("utf-8")) for f in self.files]
        if (
            len(sizes) > self.limits.max_files
            or sum(sizes) > self.limits.max_total_bytes
            or any(size > self.limits.max_file_bytes for size in sizes)
        ):
            raise ValueError("snapshot exceeds content budgets")
        return self

    @property
    def digest(self) -> str:
        return text_hash(
            json.dumps(
                self.model_dump(mode="json"),
                sort_keys=True,
                separators=(",", ":"),
                ensure_ascii=False,
            )
        )


def _git(root: Path, args: list[str], *, limit: int, timeout: float) -> bytes:
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    env.update(
        {
            "GIT_CONFIG_NOSYSTEM": "1",
            "GIT_CONFIG_GLOBAL": os.devnull,
            "GIT_NO_REPLACE_OBJECTS": "1",
            "GIT_NO_LAZY_FETCH": "1",
            "GIT_TERMINAL_PROMPT": "0",
            "GIT_OPTIONAL_LOCKS": "0",
        }
    )
    command = ["git", "--no-pager", "-c", "protocol.allow=never", "-C", str(root), *args]
    try:
        with subprocess.Popen(
            command, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, env=env
        ) as process:

            def terminate() -> None:
                try:
                    if process.poll() is None:
                        process.kill()
                except OSError:
                    pass

            timer = threading.Timer(timeout, terminate)
            timer.daemon = True
            timer.start()
            try:
                assert process.stdout is not None
                output = process.stdout.read(limit + 1)
                if len(output) > limit:
                    raise SnapshotError("Git output exceeds capture budget")
                if process.wait(timeout=timeout) != 0:
                    raise SnapshotError("Git object read failed or exceeded its deadline")
                return output
            finally:
                timer.cancel()
                terminate()
    except (OSError, subprocess.SubprocessError) as exc:
        raise SnapshotError("Git capture command unavailable or timed out") from exc


def capture_repository(
    root: Path,
    *,
    revision: str,
    repository_key: str,
    include: list[str],
    limits: CaptureLimits | None = None,
    policy: ChunkPolicy = WORD_POLICY,
) -> SnapshotManifest:
    limits = limits or CaptureLimits()
    if not include or any(not valid_path(p) or denied_path(p) for p in include):
        raise SnapshotError("an explicit safe path allowlist is required")
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9._-]{0,127}", repository_key):
        raise SnapshotError("invalid repository key")
    if not revision or len(revision) > 256 or any(ord(c) < 32 for c in revision):
        raise SnapshotError("invalid revision")

    def git(args: list[str], limit: int = 256) -> bytes:
        return _git(root.resolve(), args, limit=limit, timeout=limits.command_timeout_seconds)

    commit = (
        git(["rev-parse", "--verify", "--end-of-options", revision + "^{commit}"]).decode().strip()
    )
    if not re.fullmatch(OBJECT_ID, commit):
        raise SnapshotError("unexpected Git commit identity")
    tree = git(["rev-parse", "--verify", commit + "^{tree}"]).decode().strip()
    listing = git(["ls-tree", "-r", "-l", "-z", "--full-tree", commit], limits.max_tree_bytes)
    selected: list[SnapshotFile] = []
    excluded: list[str] = []
    total = 0
    for entry in listing.split(b"\0"):
        if not entry:
            continue
        fields, raw_path = entry.split(b"\t", 1)
        path = raw_path.decode("utf-8", errors="strict")
        if not any(path == p or path.startswith(p + "/") for p in include):
            continue
        if not valid_path(path) or denied_path(path):
            excluded.append(path)
            continue
        mode, kind, oid, raw_size = fields.split()
        if mode not in (b"100644", b"100755") or kind != b"blob":
            raise SnapshotError("allowlist contains a symlink or submodule")
        if PurePosixPath(path).suffix.casefold() not in EXTENSIONS:
            excluded.append(path)
            continue
        size = int(raw_size)
        total += size
        if (
            size > limits.max_file_bytes
            or total > limits.max_total_bytes
            or len(selected) >= limits.max_files
        ):
            raise SnapshotError("snapshot exceeds content budgets")
        content = git(["cat-file", "blob", oid.decode("ascii")], limits.max_file_bytes)
        if len(content) != size:
            raise SnapshotError("Git blob size changed unexpectedly")
        try:
            text = content.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise SnapshotError("allowlisted source is not UTF-8") from exc
        if "\x00" in text:
            raise SnapshotError("allowlisted source contains binary NUL bytes")
        selected.append(
            SnapshotFile(path=path, blob=oid.decode("ascii"), text=text, sha256=text_hash(text))
        )
    return SnapshotManifest(
        policy=policy,
        repository_key=repository_key,
        commit=commit,
        tree=tree,
        include=tuple(sorted(set(include))),
        limits=limits,
        files=tuple(sorted(selected, key=lambda f: f.path)),
        excluded_paths=tuple(sorted(excluded)),
    )
