from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path


def sha256_file(path: str | Path, chunk_size: int = 1024 * 1024) -> str:
    path = Path(path)
    digest = hashlib.sha256()
    with path.open("rb") as source:
        while block := source.read(chunk_size):
            digest.update(block)
    return digest.hexdigest()


def write_provenance(
    asset: str | Path,
    output: str | Path,
    source_url: str,
    version: str,
    terms: str,
    exclusions: list[str] | None = None,
) -> dict:
    """Write a non-sensitive acquisition record; raw asset contents are never copied."""
    asset = Path(asset)
    if not asset.is_file():
        raise FileNotFoundError(asset)
    if not source_url.startswith(("https://", "http://")):
        raise ValueError("source_url must be an http(s) URL")
    if not version.strip() or not terms.strip():
        raise ValueError("version and terms are required")
    record = {
        "asset_filename": asset.name,
        "asset_size_bytes": asset.stat().st_size,
        "sha256": sha256_file(asset),
        "source_url": source_url,
        "version": version,
        "terms": terms,
        "recorded_at_utc": datetime.now(UTC).isoformat(),
        "exclusions": exclusions or [],
    }
    destination = Path(output)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    return record
