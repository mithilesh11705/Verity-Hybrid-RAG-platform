from __future__ import annotations

import argparse
import asyncio
import time
from pathlib import Path

import httpx

from app.ingest.parsers import SUPPORTED_EXTENSIONS


def _list_supported_files(corpus_dir: Path) -> list[Path]:
    return sorted(
        p for p in corpus_dir.iterdir() if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
    )


async def ingest_directory(
    base_url: str,
    api_key: str,
    corpus_dir: Path,
    poll_interval: float = 3.0,
    timeout_seconds: float = 180.0,
) -> None:
    """Upload all supported files in `corpus_dir` and poll until ready or failed."""
    files = await asyncio.to_thread(_list_supported_files, corpus_dir)
    if not files:
        raise ValueError(f"No supported documents found in {corpus_dir}")

    headers = {"X-API-Key": api_key}
    doc_ids: dict[str, str] = {}

    async with httpx.AsyncClient(base_url=base_url.rstrip("/"), timeout=30.0) as client:
        for path in files:
            content = await asyncio.to_thread(path.read_bytes)
            resp = await client.post(
                "/v1/documents",
                headers=headers,
                files={"file": (path.name, content)},
            )
            resp.raise_for_status()
            payload = resp.json()
            doc_ids[path.name] = payload["document_id"]
            print(
                f"Uploaded {path.name}: id={payload['document_id']} "
                f"status={payload['status']} duplicate={payload['duplicate']}"
            )

        deadline = time.monotonic() + timeout_seconds
        pending = dict(doc_ids)
        while pending and time.monotonic() < deadline:
            for name, doc_id in list(pending.items()):
                resp = await client.get(f"/v1/documents/{doc_id}", headers=headers)
                if resp.status_code == 429:
                    await asyncio.sleep(5.0)
                    break
                resp.raise_for_status()
                info = resp.json()
                status = info["status"]
                if status in {"ready", "failed"}:
                    print(
                        f"[{status.upper()}] {name}: pages={info['page_count']} "
                        f"chunks={info['chunk_count']} error={info['error']}"
                    )
                    del pending[name]
            if pending:
                await asyncio.sleep(poll_interval)

        if pending:
            print(f"Timed out waiting for: {list(pending.keys())}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Upload and wait for a corpus directory.")
    parser.add_argument("--base-url", default="http://localhost:8000")
    parser.add_argument("--api-key", required=True)
    parser.add_argument("--dir", type=Path, default=Path("data/sample_corpus"))
    args = parser.parse_args()
    asyncio.run(ingest_directory(args.base_url, args.api_key, args.dir))


if __name__ == "__main__":
    main()
