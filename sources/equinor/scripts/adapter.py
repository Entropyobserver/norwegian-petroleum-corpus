"""
adapter.py — Equinor-specific parsing logic.

equinor.com is NOT behind Cloudflare's managed challenge (verified: plain
requests get a normal 200 with full HTML). This is the easiest source to
work with so far.

Pairing mechanism: every page carries an explicit "switch language" link
in its content:

    EN page -> link text "Switch to Norwegian" -> /no/nyheter/...
    NO page -> link text "Bytt til engelsk"     -> /news/...

Norwegian path segments are independently translated (news -> nyheter),
so pairing must use this link's target, not a guessed path transform.

source_type: "company" — used in document records to distinguish from
SODIR's "government" classification.
"""

from __future__ import annotations
import re
from dataclasses import dataclass, field
from urllib.parse import urljoin, urlparse
from bs4 import BeautifulSoup

from common import normalize_url

SOURCE_NAME = "equinor"
SOURCE_TYPE = "company"

SEED_URLS = [
    "https://www.equinor.com/sitemap.xml",
]

LANGUAGE_SWITCH_HINTS = ("switch to norwegian", "switch to english", "bytt til")
TEXT_STOP_MARKERS = (
    "downloadable photos from our mediabank",
    "download images from our mediabank",
    "nedlastbare bilder fra mediabank",
    "last ned bilder fra mediabank",
    "want the full picture",
    "accept marketing cookies",
    "marketing cookies",
    "godta markedsføringskapsler",
    "markedsføringskapsler",
)


@dataclass
class LanguageLink:
    lang: str
    url: str


@dataclass
class ParsedPage:
    url: str
    language: str
    title: str
    text: str
    document_type: str
    date_published: str | None
    alternates: list[LanguageLink] = field(default_factory=list)
    outlinks: list[str] = field(default_factory=list)
    pdf_links: list[str] = field(default_factory=list)


def detect_language(url: str) -> str:
    path = urlparse(url).path
    if path.startswith("/no/") or path == "/no":
        return "no"
    return "en"


def is_sitemap_url(url: str) -> bool:
    parsed = urlparse(url)
    return parsed.path.endswith("sitemap.xml")


def is_news_listing_url(url: str) -> bool:
    path = urlparse(url).path.rstrip("/")
    return path in ("/news", "/no/nyheter")


def is_news_article_url(url: str) -> bool:
    path = urlparse(url).path.rstrip("/")
    return (
        path.startswith("/news/")
        or path.startswith("/en/news/")
        or path.startswith("/no/nyheter/")
        or path.startswith("/no/news/")
    )


def in_scope(url: str) -> bool:
    parsed = urlparse(url)
    if parsed.netloc not in ("www.equinor.com", "equinor.com"):
        return False
    if any(parsed.path.lower().endswith(ext) for ext in (".pdf", ".xlsx", ".zip")):
        return False
    return is_sitemap_url(url) or is_news_listing_url(url) or is_news_article_url(url)


def find_language_switch_link(soup: BeautifulSoup, current_url: str) -> LanguageLink | None:
    for a in soup.find_all("a", href=True):
        link_text = a.get_text(" ", strip=True).lower()
        if any(hint in link_text for hint in LANGUAGE_SWITCH_HINTS):
            target = normalize_url(urljoin(current_url, a["href"]))
            return LanguageLink(lang=detect_language(target), url=target)
    return None


def is_text_stop(text: str) -> bool:
    lower = text.lower()
    if any(marker in lower for marker in TEXT_STOP_MARKERS):
        return True
    return lower.startswith(("pdf ", "xlsx ", "docx "))


def parse_page(url: str, html: str) -> ParsedPage:
    try:
        parser = "xml" if is_sitemap_url(url) else "lxml"
        soup = BeautifulSoup(html, parser)
    except Exception:
        return ParsedPage(url=url, language="unknown", title="", text="",
                           document_type="page", date_published=None)

    if is_sitemap_url(url):
        return parse_sitemap(url, soup)

    language = detect_language(url)

    alternates = []
    switch_link = find_language_switch_link(soup, url)
    if switch_link:
        alternates.append(switch_link)

    title_tag = soup.find("h1")
    title = title_tag.get_text(strip=True) if title_tag else ""

    date_published = None
    time_tag = soup.find("time")
    if time_tag and time_tag.get("datetime"):
        date_published = time_tag["datetime"][:10]

    for tag in soup.select("nav, footer, header, .cookie, script, style"):
        tag.decompose()
    main = soup.select_one("main, article, #mainTitle") or soup.body

    text = ""
    if main:
        paras = []
        for el in main.find_all(["p", "li"]):
            t = re.sub(r"\s+", " ", el.get_text(" ", strip=True))
            if is_text_stop(t):
                break
            if len(t) > 30:
                paras.append(t)
        text = "\n".join(paras)

    document_type = "news_article" if is_news_article_url(url) else "listing"

    outlinks = []
    pdf_links = []
    for a in soup.find_all("a", href=True):
        full = normalize_url(urljoin(url, a["href"]))
        if full.lower().endswith(".pdf"):
            pdf_links.append(full)
        elif in_scope(full):
            outlinks.append(full)

    return ParsedPage(
        url=url,
        language=language,
        title=title,
        text=text,
        document_type=document_type,
        date_published=date_published,
        alternates=alternates,
        outlinks=outlinks,
        pdf_links=pdf_links,
    )


def parse_sitemap(url: str, soup: BeautifulSoup) -> ParsedPage:
    outlinks = []
    for loc in soup.find_all("loc"):
        full = normalize_url(loc.get_text(strip=True))
        if in_scope(full):
            outlinks.append(full)

    return ParsedPage(
        url=url,
        language=detect_language(url),
        title="Equinor sitemap",
        text="",
        document_type="sitemap",
        date_published=None,
        outlinks=outlinks,
    )
