"""
a_crawl.py — Discover and fetch Equinor news pages, save raw HTML, queue PDF
links for download, and keep the URL registry up to date.

equinor.com is not behind Cloudflare's challenge, so plain requests work
fine here — no Playwright needed for this source.

Usage:
    python a_crawl.py
    python a_crawl.py --max-pages 50   # quick test run
"""

from __future__ import annotations
import argparse
import time
from collections import deque
from pathlib import Path

import requests
from tqdm import tqdm

import adapter
from common import DATA_DIR, sha256, read_jsonl, append_jsonl, normalize_url

HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                  "(KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36",
    "Accept-Language": "en-US,en;q=0.9,nb;q=0.8,no;q=0.7",
}
REQUEST_DELAY = 1.0

SESSION = requests.Session()
SESSION.headers.update(HEADERS)


def fetch(url: str) -> requests.Response | None:
    try:
        r = SESSION.get(url, timeout=20)
        return r if r.status_code == 200 else None
    except requests.RequestException:
        return None


def load_registry(registry_path: Path) -> dict[str, dict]:
    return {rec["url"]: rec for rec in read_jsonl(registry_path)}


def save_html(url: str, html: str) -> Path:
    path = DATA_DIR / "raw" / "html" / f"{sha256(url)}.html"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(html, encoding="utf-8")
    return path


def save_pdf(url: str, content: bytes) -> Path:
    path = DATA_DIR / "raw" / "pdf" / f"{sha256(url)}.pdf"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content)
    return path


def load_missing_pair_urls() -> list[str]:
    documents_path = DATA_DIR / "documents" / "documents.jsonl"
    documents = list(read_jsonl(documents_path))
    known_urls = {doc["url"] for doc in documents}

    missing = []
    seen = set()
    for doc in documents:
        paired_url = doc.get("paired_url")
        if not paired_url:
            continue
        paired_url = normalize_url(paired_url)
        if paired_url in known_urls or paired_url in seen:
            continue
        if adapter.in_scope(paired_url):
            missing.append(paired_url)
            seen.add(paired_url)
    return missing


def crawl(max_pages: int | None, missing_pairs: bool = False) -> None:
    registry_path = DATA_DIR / "registry" / "urls.jsonl"
    pdf_queue_path = DATA_DIR / "registry" / "pdf_queue.jsonl"

    registry = load_registry(registry_path)
    seed_urls = load_missing_pair_urls() if missing_pairs else adapter.SEED_URLS
    queue = deque(normalize_url(url) for url in seed_urls)
    if missing_pairs:
        print(f"missing paired URLs queued: {len(queue)}")
    seen_this_run = set()
    pages_crawled = 0

    pbar = tqdm(desc="crawling equinor", unit="page")

    while queue:
        if max_pages and pages_crawled >= max_pages:
            break

        url = normalize_url(queue.popleft())
        if url in seen_this_run:
            continue
        seen_this_run.add(url)

        time.sleep(REQUEST_DELAY)
        response = fetch(url)

        if response is None:
            append_jsonl(registry_path, {"url": url, "status": "fetch_failed"})
            pbar.update(1)
            continue

        content_hash = sha256(response.text)
        previous = registry.get(url)

        if previous and previous.get("content_hash") == content_hash:
            page = adapter.parse_page(url, response.text)
        else:
            html_path = save_html(url, response.text)
            page = adapter.parse_page(url, response.text)
            append_jsonl(registry_path, {
                "url": url,
                "status": "active",
                "http_status": response.status_code,
                "content_hash": content_hash,
                "raw_path": str(html_path.relative_to(DATA_DIR)),
                "language": page.language,
                "alternates": [{"lang": a.lang, "url": a.url} for a in page.alternates],
            })
            registry[url] = {"content_hash": content_hash}

        if not missing_pairs:
            for alternate in page.alternates:
                link = normalize_url(alternate.url)
                if adapter.in_scope(link) and link not in seen_this_run:
                    queue.appendleft(link)

            for link in page.outlinks:
                link = normalize_url(link)
                if adapter.in_scope(link) and link not in seen_this_run:
                    queue.append(link)

            for pdf_url in page.pdf_links:
                append_jsonl(pdf_queue_path, {"url": normalize_url(pdf_url), "found_on": url})

        pages_crawled += 1
        pbar.set_postfix(queued=len(queue), pdfs_found=len(page.pdf_links))
        pbar.update(1)

    pbar.close()
    download_queued_pdfs(pdf_queue_path)


def download_queued_pdfs(pdf_queue_path: Path) -> None:
    pdf_registry_path = DATA_DIR / "registry" / "pdf_urls.jsonl"
    already_downloaded = {rec["url"] for rec in read_jsonl(pdf_registry_path)}

    queued = list({rec["url"] for rec in read_jsonl(pdf_queue_path)})
    todo = [u for u in queued if u not in already_downloaded]
    if not todo:
        return

    for url in tqdm(todo, desc="downloading equinor PDFs", unit="pdf"):
        time.sleep(REQUEST_DELAY)
        response = fetch(url)
        if response is None:
            append_jsonl(pdf_registry_path, {"url": url, "status": "fetch_failed"})
            continue
        pdf_path = save_pdf(url, response.content)
        append_jsonl(pdf_registry_path, {
            "url": url,
            "status": "downloaded",
            "raw_path": str(pdf_path.relative_to(DATA_DIR)),
        })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Crawl Equinor news pages.")
    parser.add_argument("--max-pages", type=int, default=None)
    parser.add_argument(
        "--missing-pairs",
        action="store_true",
        help="Only crawl paired_url values that are missing from documents.jsonl.",
    )
    args = parser.parse_args()
    crawl(args.max_pages, missing_pairs=args.missing_pairs)
