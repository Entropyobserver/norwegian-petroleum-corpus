# Equinor Pipeline

The Equinor source is processed as an independent corpus pipeline.

## Steps

### 1. Crawl

```bash
python a_crawl.py
```

Discovers Equinor news pages from the sitemap and follows in-scope article links. Raw HTML is saved locally and URL metadata is written to a registry.

### 2. Extract

```bash
python b_extract.py
```

Converts raw HTML pages into structured document records. PDF extraction is optional:

```bash
python b_extract.py --include-pdf
```

### 3. Pair

```bash
python c_pair.py
```

Pairs English and Norwegian documents using language-switch links and reciprocal document references.

### 4. Build Units

```bash
python d_build_units.py
```

Splits paired documents into sentence-level units.

### 5. Align

```bash
python e_align_mt.py
```

Aligns English and Norwegian sentences within paired documents. The default aligner uses LaBSE semantic similarity with local window search and quality filters.

### 6. Bokmal Filter

```bash
python f_filter_bokmal.py
```

Uses UiO LTG's SLIDE classifier to keep Norwegian target sentences that are confidently Bokmal.

### 7. Split

```bash
python g_make_splits.py
```

Creates document-level train/validation/test splits. The default split is by bilingual document pair:

```text
train: 80%
val:   10%
test:  10%
```

### 8. Derived Data

```bash
python h_make_derived.py
```

Builds LLM pretraining records and RAG chunks from extracted documents.

### 9. Report

```bash
python i_make_report.py --version v0.3_equinor_docratio_split
```

Writes corpus statistics to `data/reports/`.

## Main Outputs

Generated locally:

```text
data/documents/documents.jsonl
data/units/sentences.jsonl
data/derived/mt/aligned_raw.jsonl
data/derived/mt/aligned_filtered_bokmal.jsonl
data/derived/mt/train.jsonl
data/derived/mt/val.jsonl
data/derived/mt/test.jsonl
data/derived/llm/pretrain.jsonl
data/derived/rag/chunks.jsonl
```

Only samples and aggregate reports are included in this public repository.
