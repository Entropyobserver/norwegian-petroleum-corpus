"""
Split extracted Equinor HTML documents into sentence-level units.
"""

from __future__ import annotations

import re

from common import DATA_DIR, read_jsonl, write_jsonl

SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-ZÆØÅ])")


def split_sentences(text: str) -> list[str]:
    return [sentence.strip() for sentence in SENTENCE_SPLIT.split(text) if len(sentence.strip()) > 10]


def build_units() -> None:
    documents = list(read_jsonl(DATA_DIR / "documents" / "documents.jsonl"))
    sentence_rows = []

    for doc in documents:
        if doc["document_format"] != "html":
            continue

        for position, sentence in enumerate(split_sentences(doc["text"])):
            sentence_rows.append(
                {
                    "sentence_id": f"{doc['doc_id']}_s{position:04d}",
                    "doc_id": doc["doc_id"],
                    "paired_doc_id": doc.get("paired_doc_id"),
                    "language": doc["language"],
                    "text": sentence,
                    "position": position,
                }
            )

    out_path = DATA_DIR / "units" / "sentences.jsonl"
    write_jsonl(out_path, sentence_rows)
    print(f"equinor: {len(sentence_rows)} sentences from {len(documents)} documents")
    print(f"written to {out_path}")


if __name__ == "__main__":
    build_units()
