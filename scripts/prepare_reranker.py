"""Download a pinned declarative ONNX model/tokenizer; no remote Python is executed.

uv run python -m scripts.prepare_reranker
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import httpx

from ai.reranker import MODEL_FILES, MODEL_ID, MODEL_REVISION, file_sha256, verify_assets


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path(".models/reranker/minilm-l6-v2"))
    args = parser.parse_args()
    if (args.output / "manifest.json").exists():
        verify_assets(args.output)
        print("Pinned reranker assets already verified.")
        return
    args.output.mkdir(parents=True, exist_ok=True)
    hashes = {}
    with httpx.Client(follow_redirects=True, timeout=60) as client:
        for name in MODEL_FILES:
            target = args.output / name
            target.parent.mkdir(parents=True, exist_ok=True)
            temporary = target.with_suffix(target.suffix + ".part")
            print(f"Downloading {name} at {MODEL_REVISION}", flush=True)
            url = f"https://huggingface.co/{MODEL_ID}/resolve/{MODEL_REVISION}/{name}?download=true"
            with client.stream("GET", url) as response:
                response.raise_for_status()
                with temporary.open("wb") as stream:
                    for block in response.iter_bytes(1024 * 1024):
                        stream.write(block)
            temporary.replace(target)
            hashes[name] = file_sha256(target)
    manifest = {
        "schema_version": 1,
        "model_id": MODEL_ID,
        "revision": MODEL_REVISION,
        "files": hashes,
    }
    (args.output / "manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    verify_assets(args.output)
    print(f"Verified pinned model assets at {args.output}")


if __name__ == "__main__":
    main()
