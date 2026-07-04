"""
Small shared utilities. Copied into each source folder (equinor/, sodir/,
sodir_factpages/, ...) rather than imported from a central place — each
source folder is meant to be self-contained, so you can open just this one
folder and understand/run everything without chasing imports elsewhere.
"""

from __future__ import annotations
import hashlib
import json
from pathlib import Path
from typing import Iterator
from urllib.parse import urldefrag

DATA_DIR = Path(__file__).resolve().parents[1] / "data"


def sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def normalize_url(url: str) -> str:
    return urldefrag(url)[0]


def read_jsonl(path: Path) -> Iterator[dict]:
    if not path.exists():
        return
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)


def append_jsonl(path: Path, record: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def write_jsonl(path: Path, records: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def make_doc_id(source: str, fmt: str, language: str, url: str, version: int = 1) -> str:
    """Stable, readable doc id. Same url always maps to the same id."""
    short_hash = sha256(url)[:10]
    return f"{source}_{fmt}_{language}_{short_hash}_v{version}"
