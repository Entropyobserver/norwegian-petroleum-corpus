# Data Statement

## Language

The corpus contains English and Norwegian text. The MT subset targets Norwegian Bokmal.

## Domain

The corpus focuses on petroleum and energy-domain communication from Equinor public web pages.

## Source Type

The current source is corporate public web text, primarily news and company communication.

## Collection Method

Pages are collected from public web pages using a reproducible crawler. The pipeline respects in-scope URLs defined in the source adapter.

## Processing Method

The corpus is processed automatically:

- HTML extraction
- bilingual page pairing
- sentence segmentation
- LaBSE alignment
- rule-based quality filtering
- SLIDE Bokmal filtering
- document-level split creation

## Known Caveats

- Automatic alignment can introduce errors.
- Bokmal classification is model-based and may be uncertain for short or fragmentary sentences.
- Publication dates are not always available in structured metadata, so URL-based parsing is used for diagnostics.
- The full corpus is not distributed in this repository.

## Redistribution

This repository distributes code, samples, aggregate reports, and diagnostic figures. Users who regenerate the full corpus are responsible for complying with source-site terms and applicable copyright rules.
