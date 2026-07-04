"""
b_extract.py — Turn raw crawled HTML (and downloaded PDFs) into clean,
structured documents. Reads the registries written by a_crawl.py, writes
documents.jsonl with one record per HTML page and per PDF.

PDFs (mainly annual reports) are extracted but not yet paired for MT —
that's a deliberate later step, same as the SODIR pipeline. They go into
documents.jsonl and the LLM/RAG derived data in the meantime.

Usage:
    python b_extract.py
    python b_extract.py --include-pdf
"""

from __future__ import annotations

import argparse

import adapter
from common import DATA_DIR, read_jsonl, write_jsonl, make_doc_id


def extract_html_documents() -> list[dict]:
    registry_path = DATA_DIR / "registry" / "urls.jsonl"
    latest_records = {}
    for rec in read_jsonl(registry_path):
        if rec.get("url"):
            latest_records[rec["url"]] = rec

    documents = []
    for rec in latest_records.values():
        if rec.get("status") != "active" or not rec.get("raw_path"):
            continue

        html_path = DATA_DIR / rec["raw_path"]
        if not html_path.exists():
            continue

        html = html_path.read_text(encoding="utf-8")
        page = adapter.parse_page(rec["url"], html)

        if page.document_type != "news_article":
            continue

        if len(page.text) < 100:
            continue

        paired_url = next((a.url for a in page.alternates if a.lang != page.language), None)

        documents.append({
            "doc_id": make_doc_id(adapter.SOURCE_NAME, "html", page.language, page.url),
            "source": adapter.SOURCE_NAME,
            "source_type": adapter.SOURCE_TYPE,
            "document_format": "html",
            "document_type": page.document_type,
            "url": page.url,
            "paired_url": paired_url,
            "language": page.language,
            "title": page.title,
            "text": page.text,
            "date_published": page.date_published,
            "raw_path": rec["raw_path"],
        })

    return documents


def extract_pdf_documents() -> list[dict]:
    try:
        import pdfplumber
    except ImportError:
        print("pdfplumber is not installed; skipping PDF extraction")
        return []
    from tqdm import tqdm

    pdf_registry_path = DATA_DIR / "registry" / "pdf_urls.jsonl"
    documents = []

    pdf_records = [r for r in read_jsonl(pdf_registry_path) if r.get("status") == "downloaded"]
    for rec in tqdm(pdf_records, desc="extracting equinor PDFs", unit="pdf"):
        pdf_path = DATA_DIR / rec["raw_path"]
        if not pdf_path.exists():
            continue

        try:
            with pdfplumber.open(pdf_path) as pdf:
                pages_text = [p.extract_text() or "" for p in pdf.pages]
                page_count = len(pdf.pages)
        except Exception:
            continue

        text = "\n".join(t for t in pages_text if t.strip())
        if len(text) < 200:
            continue

        documents.append({
            "doc_id": make_doc_id(adapter.SOURCE_NAME, "pdf", "unknown", rec["url"]),
            "source": adapter.SOURCE_NAME,
            "source_type": adapter.SOURCE_TYPE,
            "document_format": "pdf",
            "document_type": "report",
            "url": rec["url"],
            "paired_url": None,
            "language": "unknown",
            "title": pdf_path.stem,
            "text": text,
            "date_published": None,
            "page_count": page_count,
            "raw_path": rec["raw_path"],
        })

    return documents


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract Equinor documents from raw crawl files.")
    parser.add_argument(
        "--include-pdf",
        action="store_true",
        help="Also extract downloaded PDFs. This is slow and not needed for HTML MT data.",
    )
    args = parser.parse_args()

    html_docs = extract_html_documents()
    pdf_docs = extract_pdf_documents() if args.include_pdf else []

    out_path = DATA_DIR / "documents" / "documents.jsonl"
    write_jsonl(out_path, html_docs + pdf_docs)

    print(f"equinor: {len(html_docs)} html documents, {len(pdf_docs)} pdf documents")
    print(f"written to {out_path}")


if __name__ == "__main__":
    main()
