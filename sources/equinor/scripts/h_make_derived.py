"""
h_make_derived.py — Build the LLM pretraining corpus and RAG chunks from
documents.jsonl. Doesn't require a language pair — every document
(including PDFs and unpaired pages) is useful here.

Usage:
    python h_make_derived.py
"""

from __future__ import annotations

from common import DATA_DIR, read_jsonl, write_jsonl

CHUNK_SIZE = 800
CHUNK_OVERLAP = 150


def make_pretrain_corpus(documents: list[dict]) -> list[dict]:
    return [
        {"doc_id": doc["doc_id"], "language": doc["language"], "text": doc["text"]}
        for doc in documents
        if len(doc["text"]) > 200
    ]


def chunk_text(text: str, size: int, overlap: int) -> list[str]:
    chunks = []
    start = 0
    while start < len(text):
        end = start + size
        chunks.append(text[start:end])
        if end >= len(text):
            break
        start = end - overlap
    return chunks


def make_rag_chunks(documents: list[dict]) -> list[dict]:
    rows = []
    for doc in documents:
        for i, chunk in enumerate(chunk_text(doc["text"], CHUNK_SIZE, CHUNK_OVERLAP)):
            rows.append({
                "chunk_id": f"{doc['doc_id']}_c{i:03d}",
                "doc_id": doc["doc_id"],
                "language": doc["language"],
                "title": doc.get("title", ""),
                "url": doc["url"],
                "text": chunk,
            })
    return rows


def main() -> None:
    documents = list(read_jsonl(DATA_DIR / "documents" / "documents.jsonl"))

    pretrain = make_pretrain_corpus(documents)
    write_jsonl(DATA_DIR / "derived" / "llm" / "pretrain.jsonl", pretrain)
    print(f"equinor llm pretrain corpus: {len(pretrain)} documents")

    chunks = make_rag_chunks(documents)
    write_jsonl(DATA_DIR / "derived" / "rag" / "chunks.jsonl", chunks)
    print(f"equinor rag chunks: {len(chunks)} chunks from {len(documents)} documents")


if __name__ == "__main__":
    main()
