"""
g_make_splits.py - Build document-level train/val/test splits.

The input is a sentence-pair file, but splitting is done by bilingual
document pair. This prevents sentences from the same article pair from
appearing in both training and evaluation data.

Usage:
    python g_make_splits.py
    python g_make_splits.py --val-ratio 0.05 --test-ratio 0.05
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import random

from common import DATA_DIR, read_jsonl, write_jsonl


def document_key(pair: dict) -> tuple[str, str]:
    en_doc_id = pair.get("en_doc_id")
    no_doc_id = pair.get("no_doc_id")
    if not en_doc_id or not no_doc_id:
        raise ValueError("Each sentence pair must contain en_doc_id and no_doc_id.")
    return en_doc_id, no_doc_id


def count_doc_keys(pairs: list[dict]) -> set[tuple[str, str]]:
    return {document_key(pair) for pair in pairs}


def flatten(groups: list[list[dict]]) -> list[dict]:
    return [pair for group in groups for pair in group]


def make_splits(val_ratio: float, test_ratio: float, seed: int) -> None:
    if not 0 < val_ratio < 1 or not 0 < test_ratio < 1:
        raise ValueError("val_ratio and test_ratio must be between 0 and 1.")
    if val_ratio + test_ratio >= 1:
        raise ValueError("val_ratio + test_ratio must be smaller than 1.")

    mt_dir = DATA_DIR / "derived" / "mt"
    test_path = mt_dir / "test.jsonl"
    val_path = mt_dir / "val.jsonl"
    train_path = mt_dir / "train.jsonl"

    all_pairs = list(read_jsonl(mt_dir / "aligned_filtered_bokmal.jsonl"))
    if not all_pairs:
        raise ValueError("No sentence pairs found in aligned_filtered_bokmal.jsonl.")

    by_doc_pair: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for pair in all_pairs:
        by_doc_pair[document_key(pair)].append(pair)

    doc_groups = list(by_doc_pair.values())
    rng = random.Random(seed)
    rng.shuffle(doc_groups)

    total_docs = len(doc_groups)
    test_docs = round(total_docs * test_ratio)
    val_docs = round(total_docs * val_ratio)

    test_groups = doc_groups[:test_docs]
    val_groups = doc_groups[test_docs:test_docs + val_docs]
    train_groups = doc_groups[test_docs + val_docs:]

    test_split = flatten(test_groups)
    val_split = flatten(val_groups)
    train_split = flatten(train_groups)

    write_jsonl(test_path, test_split)
    write_jsonl(val_path, val_split)
    write_jsonl(train_path, train_split)

    train_keys = count_doc_keys(train_split)
    val_keys = count_doc_keys(val_split)
    test_keys = count_doc_keys(test_split)
    leaked_doc_pairs = (
        len(train_keys & val_keys)
        + len(train_keys & test_keys)
        + len(val_keys & test_keys)
    )

    print(f"created document-level splits from {len(all_pairs)} sentence pairs")
    print(f"document pairs: {len(by_doc_pair)}")
    print(f"split ratios by document pair: train={1 - val_ratio - test_ratio:.2f}, val={val_ratio:.2f}, test={test_ratio:.2f}")
    print(f"train: {len(train_split)} sentence pairs from {len(train_keys)} document pairs")
    print(f"val:   {len(val_split)} sentence pairs from {len(val_keys)} document pairs")
    print(f"test:  {len(test_split)} sentence pairs from {len(test_keys)} document pairs")
    print(f"document-pair leakage across splits: {leaked_doc_pairs}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build train/val/test splits for equinor.")
    parser.add_argument("--val-ratio", type=float, default=0.10)
    parser.add_argument("--test-ratio", type=float, default=0.10)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    make_splits(args.val_ratio, args.test_ratio, args.seed)
