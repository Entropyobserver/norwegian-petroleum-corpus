"""
e_align_mt.py — Align English and Norwegian sentences within each paired
document, producing raw (unfiltered) sentence pairs for MT.

Position-based alignment: paired pages share the same CMS template, so
sentence i on the English side is assumed to correspond to sentence i on
the Norwegian side. Where counts differ, only the overlapping range is
kept. If alignment quality looks poor on inspection, swap this for
hunalign or vecalign without touching anything else.

Usage:
    python e_align_mt.py
    python e_align_mt.py --aligner position
    python e_align_mt.py --no-labse
    python e_align_mt.py --labse-threshold 0.65
"""

from __future__ import annotations
import argparse
import traceback
from collections import defaultdict

from tqdm import tqdm

from common import DATA_DIR, read_jsonl, write_jsonl

MIN_WORDS = 4
MIN_LENGTH_RATIO = 0.40
MAX_LENGTH_RATIO = 2.50
MIN_DOC_SENTENCE_RATIO = 0.67
LABSE_MODEL = "sentence-transformers/LaBSE"
LABSE_THRESHOLD = 0.65
LABSE_BATCH_SIZE = 64
SEMANTIC_MIN_DOC_SENTENCE_RATIO = 0.20
SEMANTIC_WINDOW_RATIO = 0.25
SEMANTIC_MIN_WINDOW = 8
NOISY_MARKERS = (
    "download",
    "downloadable",
    "jpg ",
    "pdf ",
    "cookie",
    "mediabank",
    "last ned",
    "markedsføringskapsler",
)


def sentence_count_ratio(left: list[dict], right: list[dict]) -> float:
    return min(len(left), len(right)) / max(len(left), len(right), 1)


def quality_rejection_reason(en_text: str, no_text: str) -> str | None:
    en_words = en_text.split()
    no_words = no_text.split()
    if len(en_words) < MIN_WORDS or len(no_words) < MIN_WORDS:
        return "too_short"

    length_ratio = len(no_text) / max(len(en_text), 1)
    if length_ratio < MIN_LENGTH_RATIO or length_ratio > MAX_LENGTH_RATIO:
        return "length_ratio"

    en_lower = en_text.lower()
    no_lower = no_text.lower()
    if any(marker in en_lower or marker in no_lower for marker in NOISY_MARKERS):
        return "noise_marker"

    return None


def load_labse_backend():
    try:
        import torch
        from transformers import AutoModel, AutoTokenizer

        device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"loading {LABSE_MODEL} with transformers on {device}", flush=True)
        tokenizer = AutoTokenizer.from_pretrained(LABSE_MODEL)
        model = AutoModel.from_pretrained(LABSE_MODEL).to(device)
        model.eval()
        print("LaBSE model loaded", flush=True)
    except BaseException:
        print("LaBSE loading failed:", flush=True)
        traceback.print_exc()
        raise
    return tokenizer, model, device


def add_labse_scores(candidates: list[dict], batch_size: int) -> list[dict]:
    import torch

    tokenizer, model, device = load_labse_backend()

    for start in tqdm(range(0, len(candidates), batch_size), desc="LaBSE scoring", unit="batch"):
        batch = candidates[start:start + batch_size]
        en_texts = [row["en"] for row in batch]
        no_texts = [row["no"] for row in batch]
        with torch.no_grad():
            en_emb = encode_labse_batch(en_texts, tokenizer, model, device)
            no_emb = encode_labse_batch(no_texts, tokenizer, model, device)

        for row, en_vec, no_vec in zip(batch, en_emb, no_emb):
            score = float((en_vec * no_vec).sum())
            row["labse_score"] = round(score, 4)

    return candidates


def encode_labse_batch(texts, tokenizer, model, device):
    import torch.nn.functional as F

    encoded = tokenizer(
        texts,
        padding=True,
        truncation=True,
        max_length=128,
        return_tensors="pt",
    ).to(device)
    output = model(**encoded)
    if hasattr(output, "pooler_output") and output.pooler_output is not None:
        embeddings = output.pooler_output
    else:
        mask = encoded["attention_mask"].unsqueeze(-1)
        embeddings = (output.last_hidden_state * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1)
    return F.normalize(embeddings, p=2, dim=1).cpu()


def semantic_align_doc(
    en_doc: list[dict],
    no_doc: list[dict],
    tokenizer,
    model,
    device: str,
    threshold: float,
    seen_text_pairs: set,
) -> tuple[list[dict], list[dict]]:
    import torch

    accepted = []
    rejected = []
    en_texts = [row["text"] for row in en_doc]
    no_texts = [row["text"] for row in no_doc]

    with torch.no_grad():
        en_emb = encode_labse_batch(en_texts, tokenizer, model, device)
        no_emb = encode_labse_batch(no_texts, tokenizer, model, device)
        scores = en_emb @ no_emb.T

    window = max(SEMANTIC_MIN_WINDOW, int(max(len(en_doc), len(no_doc)) * SEMANTIC_WINDOW_RATIO))

    used_no_indices = set()
    used_en_texts = set()
    used_no_texts = set()

    for en_index, en_row in enumerate(en_doc):
        if en_row["text"] in used_en_texts:
            continue

        projected_no_index = round(en_index * (len(no_doc) - 1) / max(len(en_doc) - 1, 1))
        start = max(0, projected_no_index - window)
        end = min(len(no_doc), projected_no_index + window + 1)
        if start >= end:
            continue

        candidate_indices = [
            i for i in range(start, end)
            if i not in used_no_indices and no_doc[i]["text"] not in used_no_texts
        ]
        if not candidate_indices:
            continue

        best_local_index = max(candidate_indices, key=lambda i: float(scores[en_index, i].item()))
        no_index = best_local_index
        no_row = no_doc[no_index]
        labse_score = float(scores[en_index, no_index].item())

        text_pair = (en_row["text"], no_row["text"])
        if text_pair in seen_text_pairs:
            continue
        seen_text_pairs.add(text_pair)

        row = {
            "source": "equinor",
            "en_doc_id": en_row["doc_id"],
            "no_doc_id": no_row["doc_id"],
            "en": en_row["text"],
            "no": no_row["text"],
            "labse_score": round(labse_score, 4),
            "aligner": "labse_window",
        }

        reason = quality_rejection_reason(en_row["text"], no_row["text"])
        if reason:
            row["quality_label"] = "rejected"
            row["quality_reason"] = reason
            rejected.append(row)
            continue

        if labse_score < threshold:
            row["quality_label"] = "rejected"
            row["quality_reason"] = "labse_similarity"
            rejected.append(row)
            continue

        row["quality_label"] = "passed"
        accepted.append(row)
        used_no_indices.add(no_index)
        used_en_texts.add(en_row["text"])
        used_no_texts.add(no_row["text"])

    return accepted, rejected


def align_pairs(aligner: str, use_labse: bool, labse_threshold: float, labse_batch_size: int) -> None:
    print("reading sentence units...", flush=True)
    sentences = list(read_jsonl(DATA_DIR / "units" / "sentences.jsonl"))
    print(f"loaded {len(sentences)} sentence units", flush=True)

    by_doc = defaultdict(list)
    for row in sentences:
        by_doc[row["doc_id"]].append(row)
    for doc_id in by_doc:
        by_doc[doc_id].sort(key=lambda r: r["position"])

    seen_pairs = set()
    seen_text_pairs = set()
    candidates = []
    aligned = []
    rejected = []
    skipped_doc_pairs = 0
    labse_backend = None

    if aligner == "labse":
        print(f"using LaBSE window aligner at threshold {labse_threshold}", flush=True)
        labse_backend = load_labse_backend()

    print(f"building {aligner} candidate pairs...", flush=True)
    for doc_id, doc_sentences in by_doc.items():
        paired_doc_id = doc_sentences[0]["paired_doc_id"]
        if not paired_doc_id or paired_doc_id not in by_doc:
            continue

        pair_key = frozenset((doc_id, paired_doc_id))
        if pair_key in seen_pairs:
            continue
        seen_pairs.add(pair_key)

        other_sentences = by_doc[paired_doc_id]
        en_doc, no_doc = (
            (doc_sentences, other_sentences)
            if doc_sentences[0]["language"] == "en"
            else (other_sentences, doc_sentences)
        )

        min_doc_ratio = SEMANTIC_MIN_DOC_SENTENCE_RATIO if aligner == "labse" else MIN_DOC_SENTENCE_RATIO
        if sentence_count_ratio(en_doc, no_doc) < min_doc_ratio:
            skipped_doc_pairs += 1
            rejected.append({
                "source": "equinor",
                "en_doc_id": en_doc[0]["doc_id"],
                "no_doc_id": no_doc[0]["doc_id"],
                "en": "",
                "no": "",
                "quality_label": "rejected",
                "quality_reason": "doc_sentence_count_mismatch",
                "en_sentence_count": len(en_doc),
                "no_sentence_count": len(no_doc),
            })
            continue

        if aligner == "labse":
            doc_aligned, doc_rejected = semantic_align_doc(
                en_doc=en_doc,
                no_doc=no_doc,
                tokenizer=labse_backend[0],
                model=labse_backend[1],
                device=labse_backend[2],
                threshold=labse_threshold,
                seen_text_pairs=seen_text_pairs,
            )
            aligned.extend(doc_aligned)
            rejected.extend(doc_rejected)
            continue

        for en_row, no_row in zip(en_doc, no_doc):
            text_pair = (en_row["text"], no_row["text"])
            if text_pair in seen_text_pairs:
                continue
            seen_text_pairs.add(text_pair)

            reason = quality_rejection_reason(en_row["text"], no_row["text"])
            if reason:
                rejected.append({
                    "source": "equinor",
                    "en_doc_id": en_row["doc_id"],
                    "no_doc_id": no_row["doc_id"],
                    "en": en_row["text"],
                    "no": no_row["text"],
                    "quality_label": "rejected",
                    "quality_reason": reason,
                })
                continue

            candidates.append({
                "source": "equinor",
                "en_doc_id": en_row["doc_id"],
                "no_doc_id": no_row["doc_id"],
                "en": en_row["text"],
                "no": no_row["text"],
                "quality_label": "cheap_filters_passed",
                "aligner": "position",
            })

    print(f"cheap-filter candidates: {len(candidates)}", flush=True)
    print(f"directly aligned candidates: {len(aligned)}", flush=True)
    print(f"cheap-filter rejected rows: {len(rejected)}", flush=True)

    if aligner == "position" and use_labse and candidates:
        print(f"running LaBSE semantic filter at threshold {labse_threshold}", flush=True)
        candidates = add_labse_scores(candidates, labse_batch_size)
        for row in candidates:
            if row["labse_score"] < labse_threshold:
                row["quality_label"] = "rejected"
                row["quality_reason"] = "labse_similarity"
                rejected.append(row)
                continue
            row["quality_label"] = "passed"
            aligned.append(row)
    elif aligner == "position":
        for row in candidates:
            row["quality_label"] = "passed"
            aligned.append(row)

    out_path = DATA_DIR / "derived" / "mt" / "aligned_raw.jsonl"
    rejected_path = DATA_DIR / "derived" / "mt" / "aligned_rejected_quality.jsonl"
    write_jsonl(out_path, aligned)
    write_jsonl(rejected_path, rejected)
    print(f"equinor: {len(aligned)} quality-passed raw aligned pairs from {len(seen_pairs)} document pairs")
    print(f"equinor: {len(rejected)} quality-rejected rows; skipped {skipped_doc_pairs} document pairs")
    if use_labse:
        print(f"LaBSE threshold: {labse_threshold}")
    print(f"aligner: {aligner}")
    print(f"written to {out_path}")
    print(f"rejected written to {rejected_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Align Equinor EN-NO sentence pairs.")
    parser.add_argument("--aligner", choices=["labse", "position"], default="labse")
    parser.add_argument("--no-labse", action="store_true", help="Disable LaBSE semantic filtering.")
    parser.add_argument("--labse-threshold", type=float, default=LABSE_THRESHOLD)
    parser.add_argument("--labse-batch-size", type=int, default=LABSE_BATCH_SIZE)
    args = parser.parse_args()

    if args.no_labse and args.aligner == "labse":
        args.aligner = "position"

    align_pairs(
        aligner=args.aligner,
        use_labse=not args.no_labse,
        labse_threshold=args.labse_threshold,
        labse_batch_size=args.labse_batch_size,
    )
