"""Text normalization and evaluation metrics shared across all VLM and OCR models."""

from __future__ import annotations

import re
import unicodedata
from collections import Counter


def clean_text(text: str | None, normalize_case: bool = True) -> str:
    """Normalize Unicode (NFKC), collapse whitespace, and optionally casefold."""
    if text is None:
        return ""
    normalized = unicodedata.normalize("NFKC", str(text))
    collapsed = re.sub(r"\s+", " ", normalized).strip()
    return collapsed.casefold() if normalize_case else collapsed


def bag_of_words_prf(reference: str, prediction: str) -> tuple[float, float, float]:
    """Compute order-insensitive token precision, recall, and F1 using multiset overlap."""
    ref_counts = Counter(reference.split())
    hyp_counts = Counter(prediction.split())
    matched = sum((ref_counts & hyp_counts).values())
    ref_n = sum(ref_counts.values())
    hyp_n = sum(hyp_counts.values())

    precision = matched / hyp_n if hyp_n else (1.0 if ref_n == 0 else 0.0)
    recall = matched / ref_n if ref_n else (1.0 if hyp_n == 0 else 0.0)
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
    return precision, recall, f1


def compute_metrics(
    ground_truth: str,
    prediction: str | None,
    normalize_case: bool = True,
) -> dict[str, float | int]:
    """Compute CER, WER, and bag-of-words token precision/recall/F1 for one document."""
    from jiwer import cer, wer

    ref = clean_text(ground_truth, normalize_case=normalize_case)
    hyp = clean_text(prediction, normalize_case=normalize_case)
    if not ref:
        raise ValueError("Empty GT transcript; cannot compute meaningful CER/WER.")

    precision, recall, f1 = bag_of_words_prf(ref, hyp)
    return {
        "cer": float(cer(ref, hyp)),
        "wer": float(wer(ref, hyp)),
        "token_precision": precision,
        "token_recall": recall,
        "token_f1": f1,
        "gt_words": len(ref.split()),
        "pred_words": len(hyp.split()),
    }
