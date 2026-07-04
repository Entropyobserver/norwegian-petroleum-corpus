"""
i_make_report.py — Summarize this source's pipeline run into a stats file.

Usage:
    python i_make_report.py --version v0.1
"""

from __future__ import annotations
import argparse
import json
from datetime import date

from common import DATA_DIR, read_jsonl


def make_report(version: str) -> dict:
    documents = list(read_jsonl(DATA_DIR / "documents" / "documents.jsonl"))

    html_docs = [d for d in documents if d["document_format"] == "html"]
    pdf_docs = [d for d in documents if d["document_format"] == "pdf"]
    en_docs = [d for d in documents if d["language"] == "en"]
    no_docs = [d for d in documents if d["language"] == "no"]
    paired_docs = [d for d in documents if d.get("paired_doc_id")]
    doc_by_id = {d["doc_id"]: d for d in documents}
    reciprocal_doc_pairs = {
        tuple(sorted((d["doc_id"], d["paired_doc_id"])))
        for d in paired_docs
        if d["paired_doc_id"] in doc_by_id
        and doc_by_id[d["paired_doc_id"]].get("paired_doc_id") == d["doc_id"]
    }

    raw_pairs = list(read_jsonl(DATA_DIR / "derived" / "mt" / "aligned_raw.jsonl"))
    quality_rejected = list(read_jsonl(DATA_DIR / "derived" / "mt" / "aligned_rejected_quality.jsonl"))
    filtered_pairs = list(read_jsonl(DATA_DIR / "derived" / "mt" / "aligned_filtered_bokmal.jsonl"))
    bokmal_rejected = list(read_jsonl(DATA_DIR / "derived" / "mt" / "aligned_rejected_bokmal.jsonl"))
    train_pairs = list(read_jsonl(DATA_DIR / "derived" / "mt" / "train.jsonl"))
    val_pairs = list(read_jsonl(DATA_DIR / "derived" / "mt" / "val.jsonl"))
    test_pairs = list(read_jsonl(DATA_DIR / "derived" / "mt" / "test.jsonl"))
    pretrain_docs = list(read_jsonl(DATA_DIR / "derived" / "llm" / "pretrain.jsonl"))
    rag_chunks = list(read_jsonl(DATA_DIR / "derived" / "rag" / "chunks.jsonl"))
    retained_pct = len(filtered_pairs) / len(raw_pairs) if raw_pairs else 0
    quality_candidate_total = len(raw_pairs) + len(quality_rejected)

    return {
        "source": "equinor",
        "version": version,
        "date": date.today().isoformat(),
        "documents_total": len(documents),
        "documents_html": len(html_docs),
        "documents_pdf": len(pdf_docs),
        "documents_en": len(en_docs),
        "documents_no": len(no_docs),
        "documents_paired_records": len(paired_docs),
        "bilingual_document_pairs": len(reciprocal_doc_pairs),
        "mt_sentence_pairs_quality_candidate_total": quality_candidate_total,
        "mt_sentence_pairs_quality_passed": len(raw_pairs),
        "mt_sentence_pairs_raw": len(raw_pairs),
        "mt_sentence_pairs_quality_rejected": len(quality_rejected),
        "mt_sentence_pairs_filtered": len(filtered_pairs),
        "mt_sentence_pairs_bokmal_rejected": len(bokmal_rejected),
        "bokmal_retained_percent": round(retained_pct, 3),
        "train_pairs": len(train_pairs),
        "val_pairs": len(val_pairs),
        "test_pairs": len(test_pairs),
        "llm_pretrain_documents": len(pretrain_docs),
        "rag_chunks": len(rag_chunks),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate equinor corpus stats report.")
    parser.add_argument("--version", required=True, help="e.g. v0.1")
    args = parser.parse_args()

    report = make_report(args.version)
    out_path = DATA_DIR / "reports" / f"{args.version}_stats.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(json.dumps(report, indent=2))
    print(f"\nwritten to {out_path}")
