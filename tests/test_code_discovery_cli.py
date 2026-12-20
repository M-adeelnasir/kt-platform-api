"""CLI uses only bounded GETs and validates the server's typed output."""

from __future__ import annotations

import uuid

import httpx
import pytest

from scripts.code_discovery import main


@pytest.mark.parametrize("case", ["ok", "status", "oversized", "invalid"])
def test_cli_read_contract_and_error_output(
    case: str,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    kb = uuid.UUID(int=1)

    def handle(request: httpx.Request) -> httpx.Response:
        assert request.method == "GET" and request.url.path == f"/knowledge-bases/{kb}/symbols"
        assert request.url.params["name"] == "Client.fetch"
        if case == "status":
            return httpx.Response(404, text="PRIVATE details")
        if case == "oversized":
            return httpx.Response(200, text="PRIVATE" * 20000)
        if case == "invalid":
            return httpx.Response(200, json={"matches": "PRIVATE malformed"})
        return httpx.Response(
            200, json={"name": "Client.fetch", "candidate_chunks_checked": 0, "matches": []}
        )

    original = httpx.Client
    monkeypatch.setattr(
        "scripts.code_discovery.httpx.Client",
        lambda **kw: original(transport=httpx.MockTransport(handle), **kw),
    )
    assert main(["--kb-id", str(kb), "find-symbol", "Client.fetch"]) == (0 if case == "ok" else 1)
    captured = capsys.readouterr()
    assert "PRIVATE" not in captured.err
    if case == "ok":
        assert '"complete": false' in captured.out
