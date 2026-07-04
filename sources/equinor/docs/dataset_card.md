# Dataset Card: Equinor Petroleum Corpus

## Dataset Summary

The Equinor Petroleum Corpus is a derived corpus built from public Equinor web pages. It currently includes an English-Norwegian Bokmal machine translation subset, document-level metadata, LLM pretraining format, and RAG chunk format.

## Source

- Source website: Equinor public web pages
- Main content type: news and corporate petroleum-domain articles
- Languages: English and Norwegian
- Target written standard for MT: Norwegian Bokmal

## Processing

The pipeline performs:

- page discovery and crawl
- document extraction
- bilingual document pairing
- sentence segmentation
- sentence alignment with LaBSE
- quality filtering
- Bokmal filtering with SLIDE
- document-level train/validation/test split
- diagnostic reporting

## Current Statistics

```text
documents_total: 11908
documents_html: 11655
documents_pdf: 253
documents_en: 6387
documents_no: 5268
bilingual_document_pairs: 5251
mt_sentence_pairs_raw: 54644
mt_sentence_pairs_filtered: 52865
train_pairs: 42005
val_pairs: 5502
test_pairs: 5358
```

## Split Strategy

The MT split is performed at the bilingual document-pair level. This avoids placing sentences from the same document pair into both training and evaluation data.

## Intended Uses

- English-to-Norwegian Bokmal petroleum MT
- domain adaptation
- continual domain adaptation
- terminology consistency evaluation
- Bokmal output consistency evaluation
- RAG and retrieval experiments
- LLM continual pretraining experiments

## Limitations

- The corpus is derived from public web content and reflects the style and editorial priorities of the source website.
- The MT data depends on automatic sentence alignment and automatic Bokmal filtering.
- Some pages do not preserve a reliable publication date; URL-based date parsing is used for time-distribution diagnostics.
- The repository includes code, samples, and reports, but not the full text corpus.

## Ethical and Legal Considerations

The original source texts remain subject to their publishers' terms and copyright. This repository does not claim ownership over the source text.
