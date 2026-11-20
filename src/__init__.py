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
from src.dataset_stats import (
    collect_sample_records,
    compute_dataset_stats,
    run_dataset_stats,
    save_dataset_stats,
    summarize_numeric,
)
from src.metrics import bag_of_words_prf, clean_text, compute_metrics
from src.runner import (
    EvaluationConfig,
    aggregate_by_group,
    compute_overall_summary,
    evaluate_model,
    load_existing_results,
)

__all__ = [
    "DEFAULT_DATA_ROOT",
    "EvaluationConfig",
    "OPRB_CATEGORIES",
    "OPRB_REPO_ID",
    "aggregate_by_group",
    "bag_of_words_prf",
    "clean_text",
    "collect_sample_records",
    "collect_test_pairs",
    "compute_dataset_stats",
    "compute_metrics",
    "compute_overall_summary",
    "download_test_category",
    "download_test_split",
    "evaluate_model",
    "extract_flat",
    "load_existing_results",
    "parse_occlusion_metadata",
    "read_gt_tokens",
    "read_gt_transcript",
    "run_dataset_stats",
    "save_dataset_stats",
    "summarize_numeric",
]
