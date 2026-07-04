"""
Filter Equinor MT sentence pairs with UiO LTG's SLIDE classifier.

The Norwegian target side is classified as Bokmal/Nynorsk. A pair is kept
when the target is confidently Bokmal:

    bokmal_score >= 0.80 and nynorsk_score < 0.30

Usage:
    python f_filter_bokmal.py
    python f_filter_bokmal.py --batch-size 32 --bokmal-threshold 0.80
"""

from __future__ import annotations

import argparse
from typing import Iterable

import torch
from tqdm import tqdm
from transformers import AutoModelForSequenceClassification, AutoTokenizer, pipeline

from common import DATA_DIR, read_jsonl, write_jsonl

MODEL_NAME = "ltg/SLIDE-base"
MAX_CHARS = 512


def normalize_text(text: str) -> str:
    return " ".join(str(text).split())


def load_classifier():
    device = 0 if torch.cuda.is_available() else -1
    print(f"loading {MODEL_NAME} on {'cuda:0' if device == 0 else 'cpu'}")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, trust_remote_code=True)
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME,
        trust_remote_code=True,
    )
    return pipeline(
        "text-classification",
        model=model,
        tokenizer=tokenizer,
        top_k=None,
        device=device,
        trust_remote_code=True,
    )


def iter_batches(items: list[str], batch_size: int) -> Iterable[list[str]]:
    for i in range(0, len(items), batch_size):
        yield items[i:i + batch_size]


def extract_scores(preds: list[dict]) -> dict[str, float]:
    scores: dict[str, float] = {}
    for pred in preds:
        label = pred["label"].lower()
        score = float(pred["score"])
        if any(x in label for x in ("bok", "nob", "nb")):
            scores["bokmal"] = max(scores.get("bokmal", 0.0), score)
        elif any(x in label for x in ("nyn", "nno", "nn")):
            scores["nynorsk"] = max(scores.get("nynorsk", 0.0), score)
    return scores


def is_bokmal(
    scores: dict[str, float],
    bokmal_threshold: float,
    nynorsk_threshold: float,
) -> bool:
    return (
        scores.get("bokmal", 0.0) >= bokmal_threshold
        and scores.get("nynorsk", 0.0) < nynorsk_threshold
    )


def classify_texts(texts: list[str], batch_size: int) -> list[dict[str, float]]:
    clf = load_classifier()
    cleaned = [normalize_text(text)[:MAX_CHARS] for text in texts]
    all_scores: list[dict[str, float]] = []

    for batch in tqdm(list(iter_batches(cleaned, batch_size)), desc="SLIDE Bokmal filter", unit="batch"):
        predictions = clf(batch)
        all_scores.extend(extract_scores(preds) for preds in predictions)

    return all_scores


def filter_bokmal(batch_size: int, bokmal_threshold: float, nynorsk_threshold: float) -> None:
    in_path = DATA_DIR / "derived" / "mt" / "aligned_raw.jsonl"
    pairs = list(read_jsonl(in_path))

    if not pairs:
        out_path = DATA_DIR / "derived" / "mt" / "aligned_filtered_bokmal.jsonl"
        write_jsonl(out_path, [])
        print("equinor: no aligned pairs to filter")
        return

    scores_by_pair = classify_texts([pair["no"] for pair in pairs], batch_size)

    kept = []
    rejected = []
    label_counts = {"bokmal": 0, "not_confident_bokmal": 0}
    for pair, scores in zip(pairs, scores_by_pair):
        bokmal_score = scores.get("bokmal", 0.0)
        nynorsk_score = scores.get("nynorsk", 0.0)
        pair["bokmal_score"] = round(bokmal_score, 4)
        pair["nynorsk_score"] = round(nynorsk_score, 4)

        if is_bokmal(scores, bokmal_threshold, nynorsk_threshold):
            pair["bokmal_label"] = "bokmal"
            kept.append(pair)
            label_counts["bokmal"] += 1
        else:
            pair["bokmal_label"] = "not_confident_bokmal"
            rejected.append(pair)
            label_counts["not_confident_bokmal"] += 1

    out_path = DATA_DIR / "derived" / "mt" / "aligned_filtered_bokmal.jsonl"
    rejected_path = DATA_DIR / "derived" / "mt" / "aligned_rejected_bokmal.jsonl"
    write_jsonl(out_path, kept)
    write_jsonl(rejected_path, rejected)

    retained_pct = len(kept) / len(pairs)
    print(f"equinor: kept {len(kept)}/{len(pairs)} pairs ({retained_pct:.1%} Bokmal)")
    print(f"labels: {label_counts}")
    print(f"written to {out_path}")
    print(f"rejected written to {rejected_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Filter Equinor MT pairs with SLIDE.")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--bokmal-threshold", type=float, default=0.80)
    parser.add_argument("--nynorsk-threshold", type=float, default=0.30)
    args = parser.parse_args()

    filter_bokmal(
        batch_size=args.batch_size,
        bokmal_threshold=args.bokmal_threshold,
        nynorsk_threshold=args.nynorsk_threshold,
    )


if __name__ == "__main__":
    main()
