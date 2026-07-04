"""
c_pair.py — Resolve paired_url (a raw URL string from b_extract.py) into an
actual paired_doc_id, by matching it against other documents from this
source. Kept as its own step because a document's pair might not have
been crawled yet within the same run.

Usage:
    python c_pair.py
"""

from __future__ import annotations

from common import DATA_DIR, read_jsonl, write_jsonl


def pair_documents() -> None:
    path = DATA_DIR / "documents" / "documents.jsonl"
    documents = list(read_jsonl(path))

    url_to_doc_id = {doc["url"]: doc["doc_id"] for doc in documents}

    candidate_pairs = {}
    for doc in documents:
        target_url = doc.get("paired_url")
        if target_url and target_url in url_to_doc_id:
            candidate_pairs[doc["doc_id"]] = url_to_doc_id[target_url]

    reciprocal_pairs = set()
    for doc_id, paired_doc_id in candidate_pairs.items():
        if candidate_pairs.get(paired_doc_id) == doc_id:
            reciprocal_pairs.add(tuple(sorted((doc_id, paired_doc_id))))

    paired_doc_ids = set()
    for left_id, right_id in reciprocal_pairs:
        paired_doc_ids.add(left_id)
        paired_doc_ids.add(right_id)

    for doc in documents:
        doc_id = doc["doc_id"]
        candidate_id = candidate_pairs.get(doc_id)
        if doc_id in paired_doc_ids and candidate_id in paired_doc_ids:
            doc["paired_doc_id"] = candidate_id
        else:
            doc["paired_doc_id"] = None

    write_jsonl(path, documents)
    print(f"equinor: {len(reciprocal_pairs)} reciprocal document pairs")
    print(f"equinor: {len(paired_doc_ids)}/{len(documents)} documents paired")
    print(f"equinor: {len(candidate_pairs) - len(paired_doc_ids)} non-reciprocal candidate links ignored")


if __name__ == "__main__":
    pair_documents()
