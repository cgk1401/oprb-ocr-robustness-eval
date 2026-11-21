"""Unified CLI and library entrypoint to evaluate any VLM or OCR model on OPRB."""

from __future__ import annotations

import argparse
import importlib
import inspect
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path
from typing import Any, Sequence

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from models.base import BaseOCRModel
from src.dataset import (
    DEFAULT_DATA_ROOT,
    OPRB_CATEGORIES,
    collect_test_pairs,
    download_test_split,
)
from src.runner import EvaluationConfig, evaluate_model

DEFAULT_CACHE_DIR = Path(
    os.environ.get("OPRB_CACHE_DIR", Path(tempfile.gettempdir()) / "oprb_cache")
)

MODEL_SPECS: dict[str, tuple[str, str]] = {
    "qwen25_vl_3b": ("models.vlm_qwen25_vl", "Qwen25VLModel"),
    "internvl3_1b": ("models.vlm_internvl", "InternVLModel"),
    "got_ocr2": ("models.vlm_got_ocr2", "GotOCR2Model"),
    "doctr": ("models.ocr_doctr", "DocTRModel"),
    "easyocr": ("models.ocr_easyocr", "EasyOCRModel"),
    "paddleocr": ("models.ocr_paddle", "PaddleOCRModel"),
}


def configure_scratch_caches(cache_dir: str | Path | None) -> None:
    """Point HF/Torch/docTR/Paddle weight caches to scratch space (Molab safe)."""
    if cache_dir is None:
        return
    cache_path = Path(cache_dir)
    cache_path.mkdir(parents=True, exist_ok=True)
    cache_str = str(cache_path)
    os.environ.setdefault("HF_HOME", str(cache_path / "huggingface"))
    os.environ.setdefault("TORCH_HOME", str(cache_path / "torch"))
    os.environ.setdefault("DOCTR_CACHE_DIR", str(cache_path / "doctr"))
    os.environ.setdefault("PADDLE_PDX_CACHE_HOME", str(cache_path / "paddlex"))
    os.environ.setdefault("EASYOCR_MODULE_PATH", str(cache_path / "easyocr"))
    os.environ.setdefault("OPRB_CACHE_DIR", cache_str)


def build_model(model_name: str, **options: Any) -> BaseOCRModel:
    """Instantiate a model wrapper by slug, forwarding only parameters it accepts."""
    if model_name not in MODEL_SPECS:
        valid = ", ".join(sorted(MODEL_SPECS))
        raise ValueError(f"Unknown model '{model_name}'. Available: {valid}")

    module_path, class_name = MODEL_SPECS[model_name]
    module = importlib.import_module(module_path)
    model_cls = getattr(module, class_name)

    sig_params = inspect.signature(model_cls.__init__).parameters
    filtered_kwargs = {
        key: val
        for key, val in options.items()
        if val is not None and key in sig_params
    }
    return model_cls(**filtered_kwargs)


def run_model_evaluation(
    model_name: str,
    data_root: str | Path = DEFAULT_DATA_ROOT,
    output_root: str | Path = Path("results"),
    cache_dir: str | Path | None = DEFAULT_CACHE_DIR,
    categories: Sequence[str] = OPRB_CATEGORIES,
    download: bool = True,
    max_samples_per_category: int | None = None,
    random_seed: int = 42,
    normalize_case: bool = True,
    batch_size: int = 1,
    resume: bool = True,
    retry_errors: bool = True,
    empty_cache_each_step: bool | None = None,
    zip_results: bool = False,
    unload_after: bool = True,
    **model_options: Any,
) -> dict[str, Any]:
    """Download/load OPRB test pairs and run zero-shot evaluation for `model_name`."""
    configure_scratch_caches(cache_dir)
    cat_tuple = tuple(categories)

    if download:
        download_test_split(
            categories=cat_tuple,
            data_root=data_root,
            cache_dir=cache_dir,
        )

    pairs = collect_test_pairs(
        categories=cat_tuple,
        data_root=data_root,
        max_samples_per_category=max_samples_per_category,
        random_seed=random_seed,
    )
    print(f"[{model_name}] Selected {len(pairs):,} test pages across {cat_tuple}.")

    model = build_model(model_name, cache_dir=cache_dir, **model_options)
    clear_cuda = (model.category == "VLM") if empty_cache_each_step is None else empty_cache_each_step
    cfg = EvaluationConfig(
        output_root=Path(output_root),
        categories=cat_tuple,
        max_samples_per_category=max_samples_per_category,
        random_seed=random_seed,
        normalize_case=normalize_case,
        batch_size=batch_size,
        resume=resume,
        retry_errors=retry_errors,
        empty_cache_each_step=clear_cuda,
    )

    try:
        summary = evaluate_model(model, pairs, cfg)
    finally:
        if unload_after:
            model.unload()

    if zip_results:
        model_dir = Path(summary["model_dir"])
        archive_path = shutil.make_archive(str(model_dir), "zip", root_dir=model_dir)
        summary["zip_path"] = archive_path
        print(f"[{model_name}] Results archive: {archive_path}")

    return summary


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate one pretrained VLM or OCR model on the OPRB test set."
    )
    parser.add_argument(
        "--model",
        required=True,
        choices=sorted(MODEL_SPECS.keys()),
        help="Model slug to evaluate.",
    )
    parser.add_argument(
        "--categories",
        nargs="+",
        default=list(OPRB_CATEGORIES),
        choices=list(OPRB_CATEGORIES),
        help="OPRB test categories to evaluate.",
    )
    parser.add_argument(
        "--max-samples",
        type=int,
        default=None,
        help="Smoke-test cap per category (omit to run all 9,000 test images).",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--output-dir", type=Path, default=Path("results"))
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    parser.add_argument("--no-download", action="store_true", help="Skip Hugging Face download.")
    parser.add_argument("--no-resume", action="store_true", help="Overwrite existing results.")
    parser.add_argument(
        "--no-retry-errors",
        action="store_true",
        help="Do not re-run previously errored samples when resuming.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=1,
        help="Pages per batch (for VLMs, docTR, and PaddleOCR v3).",
    )
    parser.add_argument(
        "--reco-batch-size",
        type=int,
        default=None,
        help="Internal text-crop batch size for EasyOCR/PaddleOCR recognition.",
    )
    parser.add_argument("--max-new-tokens", type=int, default=None)
    parser.add_argument(
        "--no-4bit",
        action="store_true",
        help="Disable 4-bit quantization for Qwen2.5-VL-3B (use bfloat16 instead).",
    )
    parser.add_argument(
        "--formatted",
        action="store_true",
        help="Enable Markdown/LaTeX formatted output on GOT-OCR-2.0.",
    )
    parser.add_argument("--min-confidence", type=float, default=None)
    parser.add_argument("--ocr-version", type=str, default=None)
    parser.add_argument("--zip-results", action="store_true")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    model_options: dict[str, Any] = {
        "max_new_tokens": args.max_new_tokens,
        "min_confidence": args.min_confidence,
        "ocr_version": args.ocr_version,
        "reco_batch_size": args.reco_batch_size,
    }
    if args.no_4bit:
        model_options["use_4bit"] = False
    if args.formatted:
        model_options["formatted"] = True

    summary = run_model_evaluation(
        model_name=args.model,
        data_root=args.data_root,
        output_root=args.output_dir,
        cache_dir=args.cache_dir,
        categories=args.categories,
        download=not args.no_download,
        max_samples_per_category=args.max_samples,
        random_seed=args.seed,
        batch_size=args.batch_size,
        resume=not args.no_resume,
        retry_errors=not args.no_retry_errors,
        zip_results=args.zip_results,
        **model_options,
    )
    print(f"[{args.model}] Overall macro-averaged metrics:")
    print(json.dumps(summary["overall"], indent=2))


if __name__ == "__main__":
    main()
