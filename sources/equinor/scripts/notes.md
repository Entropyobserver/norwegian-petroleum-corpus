# Equinor

Corporate news source. Plain `requests` works for this site, so this
source does not need Playwright.

## Crawl Source

The crawler starts from Equinor's sitemap index:

```text
https://www.equinor.com/sitemap.xml
```

That index points to the English and Norwegian sitemaps:

```text
https://www.equinor.com/sitemap.xml?lang=en
https://www.equinor.com/sitemap.xml?lang=no
```

`adapter.py` expands those sitemap files and keeps news/article URLs.
The `/news` and `/no/nyheter` listing pages may be fetched as navigation
pages, but `b_extract.py` does not turn them into corpus documents.

## Pairing

Norwegian path segments are independently translated (`news` -> `nyheter`),
so URLs cannot be paired by a simple prefix swap. Each article carries a
language switch link:

```text
EN page -> "Switch to Norwegian" -> /no/nyheter/...
NO page -> "Bytt til engelsk"    -> /news/...
```

`adapter.py` finds this link and `c_pair.py` resolves it into a paired
document id after both pages have been crawled.

## Pipeline Outputs

```text
data/
  raw/
    html/                 saved HTML/XML pages from a_crawl.py
    pdf/                  downloaded PDFs, if found
  registry/
    urls.jsonl            URL fetch log, content hashes, language links
    pdf_queue.jsonl       PDF URLs discovered from pages
    pdf_urls.jsonl        PDF download log
  documents/
    documents.jsonl       cleaned article/PDF documents
  units/
    sentences.jsonl       sentence-level units from documents
  derived/
    mt/
      aligned_raw.jsonl              EN-NO sentence pairs before Bokmal filtering
      aligned_filtered_bokmal.jsonl  EN-NO pairs after Bokmal filtering
      train.jsonl
      val.jsonl
      test.jsonl
    llm/
      pretrain.jsonl      monolingual text for continual pretraining
    rag/
      chunks.jsonl        chunked documents for retrieval/RAG
  reports/
    *_stats.json          corpus statistics from i_make_report.py
```

## Run Order

```bash
cd sources/equinor/scripts
python a_crawl.py --max-pages 200
python b_extract.py
python c_pair.py
python d_build_units.py
python e_align_mt.py
python f_filter_bokmal.py
python g_make_splits.py
python h_make_derived.py
python i_make_report.py --version v0.1
```

Drop `--max-pages` for a full crawl.

`e_align_mt.py` uses a LaBSE window aligner by default. It searches within
each paired document for semantically similar EN-NO sentences instead of
blindly matching sentence i to sentence i:

```bash
python e_align_mt.py --labse-threshold 0.65
```

For a position-based baseline/comparison:

```bash
python e_align_mt.py --aligner position
```

For a fast debug run without LaBSE:

```bash
python e_align_mt.py --no-labse
```

`b_extract.py` extracts HTML by default. PDF extraction is slow and only
needed if you want PDF text for LLM/RAG:

```bash
python b_extract.py --include-pdf
```

## Bokmal Filtering

`f_filter_bokmal.py` uses UiO LTG's `ltg/SLIDE-base` classifier through
Hugging Face Transformers. A sentence pair is kept when the Norwegian side
passes:

```text
bokmal_score >= 0.80
nynorsk_score < 0.30
```

The filtered MT file includes `bokmal_score`, `nynorsk_score`, and
`bokmal_label` for later inspection.
