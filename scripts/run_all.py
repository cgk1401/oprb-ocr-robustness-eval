"""Sequential multi-model benchmark runner for Environment 1 (excludes PaddleOCR)."""

from __future__ import annotations

import argparse
import csv
import gc
import json
import sys
import time
from pathlib import Path
from typing import Any, Sequence

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from scripts.run_eval import DEFAULT_CACHE_DIR, MODEL_SPECS, run_model_evaluation
from src.dataset import DEFAULT_DATA_ROOT, OPRB_CATEGORIES, download_test_split

# Ordered fastest -> slowest; PaddleOCR is omitted so it stays in its isolated env.
DEFAULT_MAIN_MODELS: tuple[str, ...] = (
    "doctr",
    "easyocr",
    "internvl3_1b",
    "got_ocr2",
    "qwen25_vl_3b",
)

# Tuned for 96 GB VRAM (RTX PRO 6000 Blackwell); runner auto-halves batches on OOM.
DEFAULT_BATCH_SIZES: dict[str, int] = {
    "doctr": 32,
    "easyocr": 1,
    "internvl3_1b": 24,
    "got_ocr2": 24,
    "qwen25_vl_3b": 16,
    "paddleocr": 16,
}


def parse_batch_overrides(items: Sequence[str] | None) -> dict[str, int]:
    """Parse `slug=N` CLI overrides into `{slug: batch_size}`."""
    overrides: dict[str, int] = {}
    for item in items or ():
        if "=" not in item:
            raise ValueError(f"Invalid --batch-override '{item}'. Expected format: model=N")
        slug, raw_val = item.split("=", 1)
        slug = slug.strip()
        if slug not in MODEL_SPECS:
            raise ValueError(f"Unknown model in --batch-override: '{slug}'")
        val = int(raw_val.strip())
        if val < 1:
            raise ValueError(f"Batch size for '{slug}' must be >= 1, got {val}")
        overrides[slug] = val
    return overrides


def _clear_cuda_between_models() -> None:
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:
        pass


def _write_queue_summary(output_root: Path, records: Sequence[dict[str, Any]]) -> None:
    output_root.mkdir(parents=True, exist_ok=True)
    (output_root / "run_all_summary.json").write_text(
        json.dumps(list(records), indent=2),
        encoding="utf-8",
    )
    if not records:
        return
    fieldnames = list(records[0].keys())
    with (output_root / "run_all_summary.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(records)


def run_sequential_benchmark(
    models: Sequence[str] = DEFAULT_MAIN_MODELS,
    data_root: str | Path = DEFAULT_DATA_ROOT,
    output_root: str | Path = Path("results"),
    cache_dir: str | Path | None = DEFAULT_CACHE_DIR,
    categories: Sequence[str] = OPRB_CATEGORIES,
    download: bool = True,
    max_samples_per_category: int | None = None,
    random_seed: int = 42,
    resume: bool = True,
    retry_errors: bool = True,
    batch_overrides: dict[str, int] | None = None,
    reco_batch_size: int = 64,
    use_4bit_qwen: bool = False,
    zip_results: bool = True,
    continue_on_error: bool = True,
) -> list[dict[str, Any]]:
    """Run multiple models one after another, isolating failures and freeing VRAM in between."""
    batch_map = {**DEFAULT_BATCH_SIZES, **(batch_overrides or {})}
    out_dir = Path(output_root)

    if download:
        download_test_split(
            categories=tuple(categories),
            data_root=data_root,
            cache_dir=cache_dir,
        )

    queue_records: list[dict[str, Any]] = []
    total = len(models)

    for idx, model_name in enumerate(models, start=1):
        batch_size = batch_map.get(model_name, 1)
        model_options: dict[str, Any] = {"reco_batch_size": reco_batch_size}
        if model_name == "qwen25_vl_3b":
            model_options["use_4bit"] = use_4bit_qwen

        print("=" * 72)
        print(
            f"[{idx}/{total}] Running '{model_name}' "
            f"(batch_size={batch_size}, resume={resume}, max_samples={max_samples_per_category})"
        )
        print("=" * 72)

        t0 = time.perf_counter()
        record: dict[str, Any] = {
            "model": model_name,
            "batch_size": batch_size,
            "status": "ok",
            "wall_time_sec": 0.0,
            "mean_cer": None,
            "mean_wer": None,
            "mean_token_f1": None,
            "mean_latency_sec": None,
            "n_success": 0,
            "n_errors": 0,
            "n_possibly_truncated": 0,
            "error": "",
        }
        try:
            summary = run_model_evaluation(
                model_name=model_name,
                data_root=data_root,
                output_root=out_dir,
                cache_dir=cache_dir,
                categories=categories,
                download=False,
                max_samples_per_category=max_samples_per_category,
                random_seed=random_seed,
                batch_size=batch_size,
                resume=resume,
                retry_errors=retry_errors,
                zip_results=zip_results,
                unload_after=True,
                **model_options,
            )
            overall = summary.get("overall", {})
            record.update(
                {
                    "wall_time_sec": round(time.perf_counter() - t0, 2),
                    "mean_cer": overall.get("mean_cer"),
                    "mean_wer": overall.get("mean_wer"),
                    "mean_token_f1": overall.get("mean_token_f1"),
                    "mean_latency_sec": overall.get("mean_latency_sec"),
                    "n_success": overall.get("n_success", 0),
                    "n_errors": overall.get("n_errors", 0),
                    "n_possibly_truncated": overall.get("n_possibly_truncated", 0),
                }
            )
            print(f"[{idx}/{total}] Finished '{model_name}' in {record['wall_time_sec']}s.")
        except Exception as exc:
            record.update(
                {
                    "status": "error",
                    "wall_time_sec": round(time.perf_counter() - t0, 2),
                    "error": repr(exc),
                }
            )
            print(f"[{idx}/{total}] ERROR on '{model_name}': {exc!r}")
            if not continue_on_error:
                queue_records.append(record)
                _write_queue_summary(out_dir, queue_records)
                raise
        finally:
            _clear_cuda_between_models()

        queue_records.append(record)
        _write_queue_summary(out_dir, queue_records)

    return queue_records


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run multiple OPRB evaluation models sequentially with high-VRAM defaults."
    )
    parser.add_argument(
        "--models",
        nargs="+",
        default=list(DEFAULT_MAIN_MODELS),
        choices=sorted(MODEL_SPECS.keys()),
        help="Models to run sequentially (default excludes paddleocr).",
    )
    parser.add_argument(
        "--categories",
        nargs="+",
        default=list(OPRB_CATEGORIES),
        choices=list(OPRB_CATEGORIES),
    )
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--output-dir", type=Path, default=Path("results"))
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    parser.add_argument("--no-download", action="store_true")
    parser.add_argument("--no-resume", action="store_true")
    parser.add_argument("--no-retry-errors", action="store_true")
    parser.add_argument(
        "--batch-override",
        nargs="*",
        default=[],
        help="Override per-model batch size, e.g. qwen25_vl_3b=12 internvl3_1b=32",
    )
    parser.add_argument("--reco-batch-size", type=int, default=64)
    parser.add_argument(
        "--use-4bit",
        action="store_true",
        help="Use 4-bit NF4 for qwen25_vl_3b instead of bfloat16.",
    )
    parser.add_argument("--no-zip", action="store_true")
    parser.add_argument("--stop-on-error", action="store_true")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    overrides = parse_batch_overrides(args.batch_override)
    records = run_sequential_benchmark(
        models=args.models,
        data_root=args.data_root,
        output_root=args.output_dir,
        cache_dir=args.cache_dir,
        categories=args.categories,
        download=not args.no_download,
        max_samples_per_category=args.max_samples,
        random_seed=args.seed,
        resume=not args.no_resume,
        retry_errors=not args.no_retry_errors,
        batch_overrides=overrides,
        reco_batch_size=args.reco_batch_size,
        use_4bit_qwen=args.use_4bit,
        zip_results=not args.no_zip,
        continue_on_error=not args.stop_on_error,
    )
    print("\n=== Sequential Benchmark Summary ===")
    print(json.dumps(records, indent=2))


if __name__ == "__main__":
    main()
