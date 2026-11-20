"""Core utilities for OPRB test-set evaluation."""

from src.dataset import (
    DEFAULT_DATA_ROOT,
    OPRB_CATEGORIES,
    OPRB_REPO_ID,
    collect_test_pairs,
    download_test_category,
    download_test_split,
    extract_flat,
    parse_occlusion_metadata,
    read_gt_tokens,
    read_gt_transcript,
)
from src.metrics import bag_of_words_prf, clean_text, compute_metrics

__all__ = [
    "DEFAULT_DATA_ROOT",
    "OPRB_CATEGORIES",
    "OPRB_REPO_ID",
    "bag_of_words_prf",
    "clean_text",
    "collect_test_pairs",
    "compute_metrics",
    "download_test_category",
    "download_test_split",
    "extract_flat",
    "parse_occlusion_metadata",
    "read_gt_tokens",
    "read_gt_transcript",
]
