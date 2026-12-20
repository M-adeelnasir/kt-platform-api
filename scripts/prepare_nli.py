"""Download hash-pinned declarative NLI assets; runtime serving stays offline."""

from __future__ import annotations

import argparse
from pathlib import Path

import httpx

from ai.nli import MODEL_FILES, MODEL_ID, MODEL_REVISION, VerificationError, verify_assets
from ai.reranker import file_sha256


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path(".models/nli/deberta-v3-xsmall"))
    args = parser.parse_args()
    with httpx.Client(follow_redirects=True, timeout=60) as client:
        for name, expected in MODEL_FILES.items():
            target = args.output / name
            if target.is_file() and file_sha256(target) == expected:
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            temporary = target.with_suffix(target.suffix + ".part")
            print(f"Downloading {name} at {MODEL_REVISION}", flush=True)
            url = f"https://huggingface.co/{MODEL_ID}/resolve/{MODEL_REVISION}/{name}?download=true"
            try:
                with client.stream("GET", url) as response:
                    response.raise_for_status()
                    total = 0
                    with temporary.open("wb") as stream:
                        for block in response.iter_bytes(1024 * 1024):
                            total += len(block)
                            if total > 300_000_000:
                                raise VerificationError("NLI asset download exceeds size budget")
                            stream.write(block)
                if file_sha256(temporary) != expected:
                    raise VerificationError("downloaded NLI asset hash mismatch")
                temporary.replace(target)
            finally:
                temporary.unlink(missing_ok=True)
    verify_assets(args.output)
    print(f"Verified pinned NLI assets at {args.output}")


if __name__ == "__main__":
    main()
