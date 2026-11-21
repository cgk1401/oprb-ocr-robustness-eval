"""Shared zero-shot evaluation loop, GPU timing, O(1) CSV checkpointing, and summaries."""

from __future__ import annotations

import csv
import json
import platform
import sys
import time
from collections import defaultdict
from contextlib import nullcontext
from dataclasses import dataclass
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any, Sequence

from models.base import BaseOCRModel, PredictionResult
from src.dataset import OPRB_CATEGORIES, OPRB_REPO_ID, read_gt_transcript
from src.metrics import compute_metrics

METRIC_COLUMNS = (
    "cer",
    "wer",
    "token_precision",
    "token_recall",
    "token_f1",
    "latency_sec",
)

RESULT_FIELDNAMES = (
    "category",
    "sample_id",
    "image_path",
    "gt_path",
    "occlusion_type",
    "occlusion_density",
    "model_slug",
    "model_id",
    "status",
    "prediction",
    "ground_truth",
    "latency_sec",
    "generated_tokens",
    "possibly_truncated",
    "cer",
    "wer",
    "token_precision",
    "token_recall",
    "token_f1",
    "gt_words",
    "pred_words",
    "error",
)

_FLOAT_FIELDS = {"latency_sec", "cer", "wer", "token_precision", "token_recall", "token_f1"}
_INT_FIELDS = {"generated_tokens", "gt_words", "pred_words"}


@dataclass(slots=True)
class EvaluationConfig:
    """Configuration controlling one model evaluation run."""

    output_root: Path = Path("results")
    categories: tuple[str, ...] = OPRB_CATEGORIES
    max_samples_per_category: int | None = None
    random_seed: int = 42
    normalize_case: bool = True
    batch_size: int = 1
    fallback_on_batch_error: bool = True
    resume: bool = True
    retry_errors: bool = True
    empty_cache_each_step: bool = True
    show_progress: bool = True


class _NoOpProgress:
    def update(self, _n: int = 1) -> None:
        pass


def _open_progress(total: int, desc: str, enabled: bool):
    if not enabled:
        return nullcontext(_NoOpProgress())
    try:
        from tqdm.auto import tqdm

        return tqdm(total=total, desc=desc)
    except ImportError:
        return nullcontext(_NoOpProgress())


def _cuda_sync() -> None:
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.synchronize()
    except ImportError:
        pass


def _cuda_empty_cache() -> None:
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:
        pass


def _safe_pkg_version(name: str) -> str | None:
    try:
        return version(name)
    except PackageNotFoundError:
        return None


def collect_runtime_metadata() -> dict[str, Any]:
    """Collect software and hardware info for `run_config.json` reproducibility."""
    gpu_name = "cpu"
    torch_version = _safe_pkg_version("torch")
    try:
        import torch

        torch_version = torch.__version__
        if torch.cuda.is_available():
            gpu_name = torch.cuda.get_device_name(0)
    except ImportError:
        pass

    return {
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "torch_version": torch_version,
        "transformers_version": _safe_pkg_version("transformers"),
        "gpu_name": gpu_name,
    }


def _coerce_csv_row(raw: dict[str, str]) -> dict[str, Any]:
    """Convert string values loaded from checkpoint CSV back to Python types."""
    row: dict[str, Any] = dict(raw)
    for field in _FLOAT_FIELDS:
        val = row.get(field, "")
        row[field] = float(val) if val not in ("", None) else None
    for field in _INT_FIELDS:
        val = row.get(field, "")
        row[field] = int(float(val)) if val not in ("", None) else None

    trunc_raw = str(row.get("possibly_truncated", "")).strip().lower()
    row["possibly_truncated"] = trunc_raw == "true"
    return row


def _raise_csv_field_limit() -> None:
    """Increase CSV field size limit so multi-megabyte GT transcripts can resume safely."""
    limit = sys.maxsize
    while limit > csv.field_size_limit():
        try:
            csv.field_size_limit(limit)
            return
        except OverflowError:
            limit //= 10


def load_existing_results(
    results_csv: Path,
    valid_keys: set[tuple[str, str]],
    retry_errors: bool = True,
) -> tuple[list[dict[str, Any]], set[tuple[str, str]]]:
    """Load previously saved rows matching `valid_keys` for safe resume."""
    if not results_csv.exists():
        return [], set()

    _raise_csv_field_limit()
    kept_by_key: dict[tuple[str, str], dict[str, Any]] = {}
    with results_csv.open("r", encoding="utf-8", newline="") as handle:
        for raw in csv.DictReader(handle):
            key = (raw.get("category", ""), raw.get("sample_id", ""))
            if key not in valid_keys:
                continue
            row = _coerce_csv_row(raw)
            if retry_errors and row.get("status") != "ok":
                continue
            kept_by_key[key] = row

    kept_rows = list(kept_by_key.values())
    return kept_rows, set(kept_by_key.keys())


def _rewrite_results_csv(results_csv: Path, rows: Sequence[dict[str, Any]]) -> None:
    results_csv.parent.mkdir(parents=True, exist_ok=True)
    with results_csv.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=RESULT_FIELDNAMES, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def _write_csv(path: Path, rows: Sequence[dict[str, Any]], fieldnames: Sequence[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def aggregate_by_group(
    ok_rows: Sequence[dict[str, Any]],
    group_by: Sequence[str],
) -> list[dict[str, Any]]:
    """Compute macro-averaged metrics grouped by one or more metadata columns."""
    grouped: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)
    for row in ok_rows:
        key = tuple(row.get(col, "unknown") for col in group_by)
        grouped[key].append(row)

    summaries: list[dict[str, Any]] = []
    for key in sorted(grouped.keys(), key=lambda vals: tuple(str(v) for v in vals)):
        bucket = grouped[key]
        entry: dict[str, Any] = {col: val for col, val in zip(group_by, key)}
        entry["n"] = len(bucket)
        for col in METRIC_COLUMNS:
            vals = [float(r[col]) for r in bucket if r.get(col) is not None]
            entry[f"mean_{col}"] = (sum(vals) / len(vals)) if vals else None
        entry["truncated"] = sum(1 for r in bucket if r.get("possibly_truncated"))
        summaries.append(entry)

    return summaries


def compute_overall_summary(all_rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Compute overall macro-averaged metrics and status counts across all pages."""
    ok_rows = [r for r in all_rows if r.get("status") == "ok"]
    summary: dict[str, Any] = {}
    for col in METRIC_COLUMNS:
        vals = [float(r[col]) for r in ok_rows if r.get(col) is not None]
        summary[f"mean_{col}"] = (sum(vals) / len(vals)) if vals else None

    summary["n_success"] = len(ok_rows)
    summary["n_errors"] = len(all_rows) - len(ok_rows)
    summary["n_possibly_truncated"] = sum(1 for r in ok_rows if r.get("possibly_truncated"))
    return summary


def _score_prediction(
    sample: dict[str, str],
    model: BaseOCRModel,
    pred: PredictionResult,
    elapsed_sec: float,
    normalize_case: bool,
) -> dict[str, Any]:
    """Compute metrics for one `(sample, pred)` pair, capturing GT/metric failures per row."""
    row: dict[str, Any] = {
        **sample,
        "model_slug": model.slug,
        "model_id": model.model_id,
    }
    try:
        ground_truth = read_gt_transcript(sample["gt_path"])
        metrics = compute_metrics(
            ground_truth,
            pred.text,
            normalize_case=normalize_case,
        )
        row.update(
            {
                "status": "ok",
                "prediction": pred.text,
                "ground_truth": ground_truth,
                "latency_sec": elapsed_sec,
                "generated_tokens": pred.generated_tokens,
                "possibly_truncated": pred.possibly_truncated,
                "error": "",
                **metrics,
            }
        )
    except Exception as exc:
        row.update(
            {
                "status": "error",
                "possibly_truncated": False,
                "error": repr(exc),
            }
        )
        print(f"[{model.slug}] Failure on {sample['category']}/{sample['sample_id']}: {exc!r}")
    return row


def _evaluate_single_sample(
    sample: dict[str, str],
    model: BaseOCRModel,
    normalize_case: bool,
) -> dict[str, Any]:
    """Run single-image inference with CUDA sync timing and return a scored row."""
    try:
        _cuda_sync()
        start = time.perf_counter()
        pred = model.predict(sample["image_path"])
        _cuda_sync()
        elapsed = time.perf_counter() - start
    except Exception as exc:
        print(f"[{model.slug}] Failure on {sample['category']}/{sample['sample_id']}: {exc!r}")
        return {
            **sample,
            "model_slug": model.slug,
            "model_id": model.model_id,
            "status": "error",
            "possibly_truncated": False,
            "error": repr(exc),
        }
    return _score_prediction(sample, model, pred, elapsed, normalize_case)


def _evaluate_batch(
    batch: Sequence[dict[str, str]],
    model: BaseOCRModel,
    cfg: EvaluationConfig,
) -> list[dict[str, Any]]:
    """Run batched inference when `len(batch) > 1`, falling back per-image on failure."""
    if len(batch) == 1:
        return [_evaluate_single_sample(batch[0], model, cfg.normalize_case)]

    try:
        _cuda_sync()
        start = time.perf_counter()
        preds = model.predict_batch([sample["image_path"] for sample in batch])
        _cuda_sync()
        batch_elapsed = time.perf_counter() - start

        if len(preds) != len(batch):
            raise RuntimeError(
                f"Batch prediction length mismatch: expected {len(batch)}, got {len(preds)}"
            )
        per_image_latency = batch_elapsed / len(batch)
        return [
            _score_prediction(sample, model, pred, per_image_latency, cfg.normalize_case)
            for sample, pred in zip(batch, preds)
        ]
    except Exception as exc:
        if not cfg.fallback_on_batch_error:
            raise
        _cuda_empty_cache()
        if len(batch) > 2:
            mid = len(batch) // 2
            print(
                f"[{model.slug}] Batch of {len(batch)} failed ({exc!r}); "
                f"retrying as {mid} + {len(batch) - mid}."
            )
            return _evaluate_batch(batch[:mid], model, cfg) + _evaluate_batch(
                batch[mid:], model, cfg
            )

        print(
            f"[{model.slug}] Batch of {len(batch)} failed ({exc!r}); "
            "falling back to single-image mode."
        )
        return [_evaluate_single_sample(sample, model, cfg.normalize_case) for sample in batch]


def evaluate_model(
    model: BaseOCRModel,
    pairs: Sequence[dict[str, str]],
    config: EvaluationConfig | None = None,
) -> dict[str, Any]:
    """Run zero-shot evaluation on `pairs`, checkpointing each image in O(1) time."""
    cfg = config or EvaluationConfig()
    batch_size = max(1, int(cfg.batch_size))
    model_dir = cfg.output_root / model.slug
    model_dir.mkdir(parents=True, exist_ok=True)
    results_csv = model_dir / "per_image_results.csv"

    valid_keys = {(p["category"], p["sample_id"]) for p in pairs}
    if cfg.resume and results_csv.exists():
        rows, finished = load_existing_results(
            results_csv, valid_keys=valid_keys, retry_errors=cfg.retry_errors
        )
        # Re-normalize the CSV header/rows once before appending new samples.
        _rewrite_results_csv(results_csv, rows)
        print(f"[{model.slug}] Resuming with {len(rows):,} saved rows.")
    else:
        rows = []
        finished = set()
        _rewrite_results_csv(results_csv, rows)

    pending = [p for p in pairs if (p["category"], p["sample_id"]) not in finished]
    if pending:
        model.ensure_loaded()

    with (
        results_csv.open("a", encoding="utf-8", newline="") as handle,
        _open_progress(len(pending), desc=f"Eval {model.slug}", enabled=cfg.show_progress) as pbar,
    ):
        writer = csv.DictWriter(handle, fieldnames=RESULT_FIELDNAMES, extrasaction="ignore")
        for offset in range(0, len(pending), batch_size):
            batch = pending[offset : offset + batch_size]
            batch_rows = _evaluate_batch(batch, model, cfg)
            for row in batch_rows:
                rows.append(row)
                writer.writerow(row)
            handle.flush()
            pbar.update(len(batch))

            if cfg.empty_cache_each_step:
                _cuda_empty_cache()

    ok_rows = [r for r in rows if r.get("status") == "ok"]
    overall = compute_overall_summary(rows)
    by_category = aggregate_by_group(ok_rows, ["category"])
    by_type = aggregate_by_group(ok_rows, ["category", "occlusion_type"])
    by_density = aggregate_by_group(ok_rows, ["category", "occlusion_density"])

    metric_fields = [f"mean_{c}" for c in METRIC_COLUMNS]
    _write_csv(
        model_dir / "summary_by_category.csv",
        by_category,
        ["category", "n", *metric_fields, "truncated"],
    )
    _write_csv(
        model_dir / "summary_by_occlusion_type.csv",
        by_type,
        ["category", "occlusion_type", "n", *metric_fields, "truncated"],
    )
    _write_csv(
        model_dir / "summary_by_density.csv",
        by_density,
        ["category", "occlusion_density", "n", *metric_fields, "truncated"],
    )

    run_config = {
        "dataset": OPRB_REPO_ID,
        "split": "test",
        "categories": list(cfg.categories),
        "no_finetuning": True,
        "max_samples_per_category": cfg.max_samples_per_category,
        "random_seed": cfg.random_seed,
        "normalize_case": cfg.normalize_case,
        "batch_size": batch_size,
        "latency_mode": "single_image" if batch_size == 1 else f"amortized_batch_{batch_size}",
        "metric_definition": "Macro means of per-image CER/WER and bag-of-words overlap",
        "model_info": model.get_model_info(),
        "prompt": getattr(model, "prompt", None),
        "runtime": collect_runtime_metadata(),
        "metrics": overall,
    }
    (model_dir / "run_config.json").write_text(
        json.dumps(run_config, indent=2),
        encoding="utf-8",
    )

    return {
        "model_dir": str(model_dir),
        "results_csv": str(results_csv),
        "overall": overall,
        "by_category": by_category,
    }
