"""Aggregate OPRB evaluation results across models into comparison CSVs, JSON, Markdown, and LaTeX."""

from __future__ import annotations

import argparse
import csv
import json
import statistics
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

PREFERRED_MODEL_ORDER: tuple[str, ...] = (
    "qwen25_vl_3b",
    "internvl3_1b",
    "got_ocr2",
    "doctr",
    "easyocr",
    "paddleocr",
)

MODEL_DISPLAY_NAMES: dict[str, str] = {
    "qwen25_vl_3b": "Qwen2.5-VL-3B",
    "internvl3_1b": "InternVL3-1B",
    "got_ocr2": "GOT-OCR-2.0",
    "doctr": "docTR",
    "easyocr": "EasyOCR",
    "paddleocr": "PaddleOCR",
}

OCCLUSION_TYPE_ORDER: tuple[str, ...] = (
    "Black_Ink",
    "Sim",
    "Through_Dust",
    "Through_Stamp",
    "White_Burnt",
    "White_Whitener",
)

OCCLUSION_DENSITY_ORDER: tuple[str, ...] = (
    "0p5pct",
    "1p0pct",
    "2p0pct",
    "unknown",
)

METRIC_KEYS: tuple[str, ...] = (
    "mean_cer",
    "mean_wer",
    "mean_token_precision",
    "mean_token_recall",
    "mean_token_f1",
    "mean_latency_sec",
)

RUN_ALL_SUMMARY_FIELDS: tuple[str, ...] = (
    "model",
    "batch_size",
    "status",
    "wall_time_sec",
    "mean_cer",
    "mean_wer",
    "mean_token_f1",
    "mean_latency_sec",
    "n_success",
    "n_errors",
    "n_possibly_truncated",
    "error",
)


def _raise_csv_field_limit() -> None:
    """Increase CSV field size limit so multi-megabyte GT/prediction cells stream safely."""
    limit = sys.maxsize
    while limit > csv.field_size_limit():
        try:
            csv.field_size_limit(limit)
            return
        except OverflowError:
            limit //= 10


def _model_sort_key(slug: str) -> tuple[int, str]:
    try:
        return (PREFERRED_MODEL_ORDER.index(slug), slug)
    except ValueError:
        return (len(PREFERRED_MODEL_ORDER), slug)


def _group_value_sort_key(value: str, preferred_order: Sequence[str]) -> tuple[int, str]:
    try:
        return (list(preferred_order).index(value), value)
    except ValueError:
        return (len(preferred_order), value)


def _to_float(val: Any) -> float | None:
    if val is None or val == "":
        return None
    return float(val)


def _to_int(val: Any) -> int | None:
    if val is None or val == "":
        return None
    return int(float(val))


def _safe_mean(values: Sequence[float]) -> float | None:
    return (sum(values) / len(values)) if values else None


def _safe_median(values: Sequence[float]) -> float | None:
    return statistics.median(values) if values else None


def discover_model_dirs(
    results_dir: Path,
    models: Sequence[str] | None = None,
) -> list[tuple[str, Path]]:
    """Locate evaluated model directories containing `run_config.json` in canonical order."""
    if not results_dir.exists():
        raise FileNotFoundError(f"Results directory does not exist: {results_dir}")

    if models:
        discovered: list[tuple[str, Path]] = []
        for slug in models:
            model_dir = results_dir / slug
            cfg_path = model_dir / "run_config.json"
            if not cfg_path.is_file():
                raise FileNotFoundError(
                    f"Missing run_config.json for requested model '{slug}': {cfg_path}"
                )
            discovered.append((slug, model_dir))
        return discovered

    found = [
        (entry.name, entry)
        for entry in results_dir.iterdir()
        if entry.is_dir()
        and entry.name != "comparison"
        and (entry / "run_config.json").is_file()
    ]
    if not found:
        raise FileNotFoundError(
            f"No model directories with run_config.json found in {results_dir}"
        )
    found.sort(key=lambda item: _model_sort_key(item[0]))
    return found


def compute_per_image_diagnostics(per_image_csv: Path) -> dict[str, Any]:
    """Stream `per_image_results.csv` to compute medians, truncation splits, and outlier counts."""
    _raise_csv_field_limit()

    cers: list[float] = []
    wers: list[float] = []
    f1s: list[float] = []
    lats: list[float] = []

    nt_cers: list[float] = []
    nt_wers: list[float] = []
    nt_f1s: list[float] = []

    tr_cers: list[float] = []
    tr_wers: list[float] = []
    tr_f1s: list[float] = []

    n_empty_pred = 0
    n_cer_gt_1 = 0
    n_wer_gt_1 = 0
    n_f1_ge_07 = 0

    with per_image_csv.open("r", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            if row.get("status") != "ok":
                continue

            cer_val = _to_float(row.get("cer"))
            wer_val = _to_float(row.get("wer"))
            f1_val = _to_float(row.get("token_f1"))
            lat_val = _to_float(row.get("latency_sec"))
            is_trunc = str(row.get("possibly_truncated", "")).strip().lower() == "true"

            if not (row.get("prediction") or "").strip():
                n_empty_pred += 1

            if cer_val is not None:
                cers.append(cer_val)
                if cer_val > 1.0:
                    n_cer_gt_1 += 1
            if wer_val is not None:
                wers.append(wer_val)
                if wer_val > 1.0:
                    n_wer_gt_1 += 1
            if f1_val is not None:
                f1s.append(f1_val)
                if f1_val >= 0.7:
                    n_f1_ge_07 += 1
            if lat_val is not None:
                lats.append(lat_val)

            if is_trunc:
                if cer_val is not None:
                    tr_cers.append(cer_val)
                if wer_val is not None:
                    tr_wers.append(wer_val)
                if f1_val is not None:
                    tr_f1s.append(f1_val)
            else:
                if cer_val is not None:
                    nt_cers.append(cer_val)
                if wer_val is not None:
                    nt_wers.append(wer_val)
                if f1_val is not None:
                    nt_f1s.append(f1_val)

    return {
        "median_cer": _safe_median(cers),
        "median_wer": _safe_median(wers),
        "median_token_f1": _safe_median(f1s),
        "median_latency_sec": _safe_median(lats),
        "non_trunc_n": len(nt_f1s),
        "non_trunc_mean_cer": _safe_mean(nt_cers),
        "non_trunc_mean_wer": _safe_mean(nt_wers),
        "non_trunc_mean_token_f1": _safe_mean(nt_f1s),
        "trunc_n": len(tr_f1s),
        "trunc_mean_cer": _safe_mean(tr_cers),
        "trunc_mean_wer": _safe_mean(tr_wers),
        "trunc_mean_token_f1": _safe_mean(tr_f1s),
        "n_empty_pred": n_empty_pred,
        "n_cer_gt_1": n_cer_gt_1,
        "n_wer_gt_1": n_wer_gt_1,
        "n_f1_ge_07": n_f1_ge_07,
    }


def _read_summary_csv(path: Path, group_cols: Sequence[str]) -> list[dict[str, Any]]:
    if not path.is_file():
        raise FileNotFoundError(f"Missing summary CSV: {path}")
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8", newline="") as handle:
        for raw in csv.DictReader(handle):
            row: dict[str, Any] = {col: raw.get(col, "") for col in group_cols}
            row["n"] = _to_int(raw.get("n")) or 0
            for key in METRIC_KEYS:
                row[key] = _to_float(raw.get(key))
            row["truncated"] = _to_int(raw.get("truncated")) or 0
            rows.append(row)
    return rows


def load_model_bundle(
    slug: str,
    model_dir: Path,
    include_per_image: bool = True,
) -> dict[str, Any]:
    """Load `run_config.json`, summary CSVs, and optional per-image diagnostics for one model."""
    cfg = json.loads((model_dir / "run_config.json").read_text(encoding="utf-8"))
    by_category = _read_summary_csv(model_dir / "summary_by_category.csv", ["category"])
    by_type = _read_summary_csv(
        model_dir / "summary_by_occlusion_type.csv", ["category", "occlusion_type"]
    )
    by_density = _read_summary_csv(
        model_dir / "summary_by_density.csv", ["category", "occlusion_density"]
    )

    per_image_csv = model_dir / "per_image_results.csv"
    if include_per_image and per_image_csv.is_file():
        diagnostics = compute_per_image_diagnostics(per_image_csv)
    else:
        diagnostics = {
            "median_cer": None,
            "median_wer": None,
            "median_token_f1": None,
            "median_latency_sec": None,
            "non_trunc_n": None,
            "non_trunc_mean_cer": None,
            "non_trunc_mean_wer": None,
            "non_trunc_mean_token_f1": None,
            "trunc_n": None,
            "trunc_mean_cer": None,
            "trunc_mean_wer": None,
            "trunc_mean_token_f1": None,
            "n_empty_pred": None,
            "n_cer_gt_1": None,
            "n_wer_gt_1": None,
            "n_f1_ge_07": None,
        }

    return {
        "slug": slug,
        "display_name": MODEL_DISPLAY_NAMES.get(slug, slug),
        "model_dir": str(model_dir),
        "run_config": cfg,
        "by_category": by_category,
        "by_type": by_type,
        "by_density": by_density,
        "diagnostics": diagnostics,
    }


def build_overall_rows(bundles: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """Build one overall comparison row per evaluated model."""
    rows: list[dict[str, Any]] = []
    for bundle in bundles:
        slug = bundle["slug"]
        cfg = bundle["run_config"]
        model_info = cfg.get("model_info", {})
        runtime = cfg.get("runtime", {})
        metrics = cfg.get("metrics", {})
        diag = bundle["diagnostics"]

        num_params = _to_int(model_info.get("num_parameters"))
        params_millions = round(num_params / 1_000_000, 2) if num_params is not None else None
        n_success = _to_int(metrics.get("n_success")) or 0
        n_errors = _to_int(metrics.get("n_errors")) or 0
        n_trunc = _to_int(metrics.get("n_possibly_truncated")) or 0
        pct_truncated = (100.0 * n_trunc / n_success) if n_success else 0.0

        rows.append(
            {
                "model_slug": slug,
                "display_name": bundle["display_name"],
                "model_group": model_info.get("category", "unknown"),
                "model_id": model_info.get("model_id", "unknown"),
                "num_parameters": num_params,
                "params_millions": params_millions,
                "precision": model_info.get("precision", "unknown"),
                "max_new_tokens": _to_int(model_info.get("max_new_tokens")),
                "batch_size": _to_int(cfg.get("batch_size")),
                "latency_mode": cfg.get("latency_mode", "unknown"),
                "gpu_name": runtime.get("gpu_name", "unknown"),
                "n_success": n_success,
                "n_errors": n_errors,
                "n_possibly_truncated": n_trunc,
                "pct_truncated": pct_truncated,
                "mean_cer": _to_float(metrics.get("mean_cer")),
                "median_cer": diag["median_cer"],
                "mean_wer": _to_float(metrics.get("mean_wer")),
                "median_wer": diag["median_wer"],
                "mean_token_precision": _to_float(metrics.get("mean_token_precision")),
                "mean_token_recall": _to_float(metrics.get("mean_token_recall")),
                "mean_token_f1": _to_float(metrics.get("mean_token_f1")),
                "median_token_f1": diag["median_token_f1"],
                "mean_latency_sec": _to_float(metrics.get("mean_latency_sec")),
                "median_latency_sec": diag["median_latency_sec"],
                "non_trunc_n": diag["non_trunc_n"],
                "non_trunc_mean_cer": diag["non_trunc_mean_cer"],
                "non_trunc_mean_wer": diag["non_trunc_mean_wer"],
                "non_trunc_mean_token_f1": diag["non_trunc_mean_token_f1"],
                "trunc_n": diag["trunc_n"],
                "trunc_mean_cer": diag["trunc_mean_cer"],
                "trunc_mean_wer": diag["trunc_mean_wer"],
                "trunc_mean_token_f1": diag["trunc_mean_token_f1"],
                "n_empty_pred": diag["n_empty_pred"],
                "n_cer_gt_1": diag["n_cer_gt_1"],
                "n_wer_gt_1": diag["n_wer_gt_1"],
                "n_f1_ge_07": diag["n_f1_ge_07"],
            }
        )
    return rows


def build_text_vs_nontext_rows(bundles: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """Build wide `text` vs. `nontext` comparison rows with deltas (`text - nontext`)."""
    rows: list[dict[str, Any]] = []
    for bundle in bundles:
        by_cat = {entry["category"]: entry for entry in bundle["by_category"]}
        model_info = bundle["run_config"].get("model_info", {})
        row: dict[str, Any] = {
            "model_slug": bundle["slug"],
            "display_name": bundle["display_name"],
            "model_group": model_info.get("category", "unknown"),
        }

        for cat in ("text", "nontext"):
            entry = by_cat.get(cat, {})
            n_val = _to_int(entry.get("n")) or 0
            trunc_val = _to_int(entry.get("truncated")) or 0
            row[f"{cat}_n"] = n_val
            for key in METRIC_KEYS:
                row[f"{cat}_{key}"] = _to_float(entry.get(key))
            row[f"{cat}_truncated"] = trunc_val
            row[f"{cat}_pct_truncated"] = (100.0 * trunc_val / n_val) if n_val else None

        def _delta(field: str) -> float | None:
            tv = row.get(f"text_{field}")
            nv = row.get(f"nontext_{field}")
            return (tv - nv) if (tv is not None and nv is not None) else None

        row["delta_cer_text_minus_nontext"] = _delta("mean_cer")
        row["delta_wer_text_minus_nontext"] = _delta("mean_wer")
        row["delta_f1_text_minus_nontext"] = _delta("mean_token_f1")
        rows.append(row)
    return rows


def build_grouped_comparison_rows(
    bundles: Sequence[dict[str, Any]],
    source_key: str,
    group_col: str,
    value_order: Sequence[str],
) -> list[dict[str, Any]]:
    """Build tidy comparison rows across `overall`, `text`, and `nontext` for a metadata column."""
    category_order = {"overall": 0, "text": 1, "nontext": 2}
    rows: list[dict[str, Any]] = []

    for bundle in bundles:
        slug = bundle["slug"]
        display_name = bundle["display_name"]
        model_group = bundle["run_config"].get("model_info", {}).get("category", "unknown")
        entries = bundle[source_key]

        by_group_val: dict[str, list[dict[str, Any]]] = defaultdict(list)
        model_rows: list[dict[str, Any]] = []

        for entry in entries:
            gval = str(entry.get(group_col, "unknown"))
            cat = str(entry.get("category", "unknown"))
            n_val = int(entry.get("n") or 0)
            trunc_val = int(entry.get("truncated") or 0)
            by_group_val[gval].append(entry)
            model_rows.append(
                {
                    "model_slug": slug,
                    "display_name": display_name,
                    "model_group": model_group,
                    "category": cat,
                    group_col: gval,
                    "n": n_val,
                    **{k: entry.get(k) for k in METRIC_KEYS},
                    "truncated": trunc_val,
                    "pct_truncated": (100.0 * trunc_val / n_val) if n_val else 0.0,
                }
            )

        for gval, bucket in by_group_val.items():
            total_n = sum(int(item.get("n") or 0) for item in bucket)
            total_trunc = sum(int(item.get("truncated") or 0) for item in bucket)
            overall_entry: dict[str, Any] = {
                "model_slug": slug,
                "display_name": display_name,
                "model_group": model_group,
                "category": "overall",
                group_col: gval,
                "n": total_n,
            }
            for key in METRIC_KEYS:
                weighted_pairs = [
                    (int(item["n"]), float(item[key]))
                    for item in bucket
                    if item.get("n") and item.get(key) is not None
                ]
                denom = sum(w for w, _ in weighted_pairs)
                overall_entry[key] = (
                    sum(w * v for w, v in weighted_pairs) / denom if denom else None
                )
            overall_entry["truncated"] = total_trunc
            overall_entry["pct_truncated"] = (
                (100.0 * total_trunc / total_n) if total_n else 0.0
            )
            model_rows.append(overall_entry)

        model_rows.sort(
            key=lambda r: (
                category_order.get(r["category"], 99),
                _group_value_sort_key(str(r[group_col]), value_order),
            )
        )
        rows.extend(model_rows)

    return rows


def _fmt_num(val: float | None, decimals: int = 4) -> str:
    if val is None:
        return "-"
    return f"{val:.{decimals}f}"


def _fmt_signed(val: float | None, decimals: int = 4) -> str:
    if val is None:
        return "-"
    return f"{val:+.{decimals}f}"


def _fmt_params(num_params: int | None) -> str:
    if num_params is None:
        return "-"
    if num_params >= 1_000_000_000:
        return f"{num_params / 1_000_000_000:.2f}B"
    return f"{num_params / 1_000_000:.1f}M"


def _best_value_set(
    rows: Sequence[dict[str, Any]],
    key: str,
    lower_is_better: bool,
) -> set[str]:
    vals = [
        (r["model_slug"], float(r[key]))
        for r in rows
        if r.get(key) is not None
    ]
    if not vals:
        return set()
    target = min(v for _, v in vals) if lower_is_better else max(v for _, v in vals)
    return {slug for slug, v in vals if abs(v - target) <= 1e-12}


def _bold_md(text: str, is_best: bool) -> str:
    return f"**{text}**" if is_best else text


def _latex_escape(text: str) -> str:
    return (
        text.replace("\\", "\\textbackslash{}")
        .replace("_", "\\_")
        .replace("%", "\\%")
        .replace("&", "\\&")
    )


def _bold_tex(text: str, is_best: bool) -> str:
    return f"\\textbf{{{text}}}" if is_best else text


def _build_md_table(headers: Sequence[str], alignments: Sequence[str], body: Sequence[Sequence[str]]) -> str:
    align_map = {"l": ":---", "r": "---:", "c": ":---:"}
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(align_map[a] for a in alignments) + " |",
    ]
    for row in body:
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines)


def _distinct_group_values(
    rows: Sequence[dict[str, Any]],
    col: str,
    preferred: Sequence[str],
) -> list[str]:
    seen = {str(r[col]) for r in rows}
    return sorted(seen, key=lambda v: _group_value_sort_key(v, preferred))


def render_markdown_tables(
    overall_rows: Sequence[dict[str, Any]],
    tvn_rows: Sequence[dict[str, Any]],
    type_rows: Sequence[dict[str, Any]],
    density_rows: Sequence[dict[str, Any]],
) -> str:
    """Render report-ready GFM Markdown comparison tables."""
    sections: list[str] = ["# OPRB Test Benchmark Comparison (5 Models, 9,000 Pages)", ""]

    # 1. Model Configurations
    cfg_rows = []
    for r in overall_rows:
        max_tok = str(r["max_new_tokens"]) if r["max_new_tokens"] is not None else "N/A"
        cfg_rows.append(
            [
                r["display_name"],
                r["model_group"],
                f"`{r['model_id']}`",
                _fmt_params(r["num_parameters"]),
                f"`{r['precision']}`",
                str(r["batch_size"] or "-"),
                max_tok,
                r["gpu_name"],
            ]
        )
    sections.append("## 1. Model Configurations")
    sections.append(
        _build_md_table(
            ["Model", "Category", "Model ID", "Params", "Precision", "Batch", "Max Tokens", "GPU"],
            ["l", "c", "l", "r", "c", "r", "r", "l"],
            cfg_rows,
        )
    )
    sections.append("")

    # 2. Overall Quantitative Results
    best_cer = _best_value_set(overall_rows, "mean_cer", lower_is_better=True)
    best_wer = _best_value_set(overall_rows, "mean_wer", lower_is_better=True)
    best_p = _best_value_set(overall_rows, "mean_token_precision", lower_is_better=False)
    best_r = _best_value_set(overall_rows, "mean_token_recall", lower_is_better=False)
    best_f1 = _best_value_set(overall_rows, "mean_token_f1", lower_is_better=False)
    best_lat = _best_value_set(overall_rows, "mean_latency_sec", lower_is_better=True)

    quant_rows = []
    for r in overall_rows:
        slug = r["model_slug"]
        trunc_str = f"{r['n_possibly_truncated']:,} ({r['pct_truncated']:.1f}%)"
        quant_rows.append(
            [
                r["display_name"],
                r["model_group"],
                _bold_md(_fmt_num(r["mean_cer"]), slug in best_cer),
                _bold_md(_fmt_num(r["mean_wer"]), slug in best_wer),
                _bold_md(_fmt_num(r["mean_token_precision"]), slug in best_p),
                _bold_md(_fmt_num(r["mean_token_recall"]), slug in best_r),
                _bold_md(_fmt_num(r["mean_token_f1"]), slug in best_f1),
                _bold_md(_fmt_num(r["mean_latency_sec"], 3), slug in best_lat),
                trunc_str,
            ]
        )
    sections.append("## 2. Overall Quantitative Results (9,000 Pages)")
    sections.append(
        _build_md_table(
            ["Model", "Group", "CER ↓", "WER ↓", "Precision ↑", "Recall ↑", "Token F1 ↑", "Latency (s/img) ↓", "Truncated"],
            ["l", "c", "r", "r", "r", "r", "r", "r", "r"],
            quant_rows,
        )
    )
    sections.append("")

    # 3. Text vs. Non-Text Occlusion Comparison
    best_t_cer = _best_value_set(tvn_rows, "text_mean_cer", lower_is_better=True)
    best_t_wer = _best_value_set(tvn_rows, "text_mean_wer", lower_is_better=True)
    best_t_f1 = _best_value_set(tvn_rows, "text_mean_token_f1", lower_is_better=False)
    best_n_cer = _best_value_set(tvn_rows, "nontext_mean_cer", lower_is_better=True)
    best_n_wer = _best_value_set(tvn_rows, "nontext_mean_wer", lower_is_better=True)
    best_n_f1 = _best_value_set(tvn_rows, "nontext_mean_token_f1", lower_is_better=False)

    tvn_table_rows = []
    for r in tvn_rows:
        slug = r["model_slug"]
        tvn_table_rows.append(
            [
                r["display_name"],
                _bold_md(_fmt_num(r["text_mean_cer"]), slug in best_t_cer),
                _bold_md(_fmt_num(r["text_mean_wer"]), slug in best_t_wer),
                _bold_md(_fmt_num(r["text_mean_token_f1"]), slug in best_t_f1),
                _bold_md(_fmt_num(r["nontext_mean_cer"]), slug in best_n_cer),
                _bold_md(_fmt_num(r["nontext_mean_wer"]), slug in best_n_wer),
                _bold_md(_fmt_num(r["nontext_mean_token_f1"]), slug in best_n_f1),
                _fmt_signed(r["delta_wer_text_minus_nontext"]),
                _fmt_signed(r["delta_f1_text_minus_nontext"]),
            ]
        )
    sections.append("## 3. Text vs. Non-Text Occlusion Comparison")
    sections.append(
        _build_md_table(
            [
                "Model",
                "Text CER ↓",
                "Text WER ↓",
                "Text F1 ↑",
                "Non-Text CER ↓",
                "Non-Text WER ↓",
                "Non-Text F1 ↑",
                "Δ WER (T-NT)",
                "Δ F1 (T-NT)",
            ],
            ["l", "r", "r", "r", "r", "r", "r", "r", "r"],
            tvn_table_rows,
        )
    )
    sections.append("")

    # 4. Robustness by Occlusion Type (Overall F1 & WER pivots)
    occ_types = _distinct_group_values(type_rows, "occlusion_type", OCCLUSION_TYPE_ORDER)
    type_lookup = {
        (r["model_slug"], r["category"], r["occlusion_type"]): r for r in type_rows
    }

    sections.append("## 4. Robustness by Occlusion Type (Overall 9,000 Pages)")
    for metric_title, metric_key, lower_is_better in (
        ("Token F1 ↑", "mean_token_f1", False),
        ("WER ↓", "mean_wer", True),
    ):
        col_best: dict[str, set[str]] = {}
        for ot in occ_types:
            col_rows = [
                type_lookup[(r["model_slug"], "overall", ot)]
                for r in overall_rows
                if (r["model_slug"], "overall", ot) in type_lookup
            ]
            col_best[ot] = _best_value_set(col_rows, metric_key, lower_is_better)

        pivot_rows = []
        for r in overall_rows:
            slug = r["model_slug"]
            cells = [r["display_name"]]
            for ot in occ_types:
                entry = type_lookup.get((slug, "overall", ot))
                val_str = _fmt_num(entry[metric_key]) if entry else "-"
                cells.append(_bold_md(val_str, slug in col_best[ot]))
            pivot_rows.append(cells)

        sections.append(f"### 4.{1 if metric_key == 'mean_token_f1' else 2} Overall {metric_title} by Occlusion Type")
        sections.append(
            _build_md_table(
                ["Model", *occ_types],
                ["l", *(["r"] * len(occ_types))],
                pivot_rows,
            )
        )
        sections.append("")

    # 5. Robustness by Occlusion Density (Text & Non-Text Token F1)
    densities = _distinct_group_values(density_rows, "occlusion_density", OCCLUSION_DENSITY_ORDER)
    dens_lookup = {
        (r["model_slug"], r["category"], r["occlusion_density"]): r for r in density_rows
    }
    dens_cols = [(cat, d) for cat in ("text", "nontext") for d in densities]
    dens_headers = ["Model"] + [f"{'Text' if cat == 'text' else 'NonText'} {d}" for cat, d in dens_cols]
    dens_best: dict[tuple[str, str], set[str]] = {}
    for cat, d in dens_cols:
        col_rows = [
            dens_lookup[(r["model_slug"], cat, d)]
            for r in overall_rows
            if (r["model_slug"], cat, d) in dens_lookup
        ]
        dens_best[(cat, d)] = _best_value_set(col_rows, "mean_token_f1", lower_is_better=False)

    dens_table_rows = []
    for r in overall_rows:
        slug = r["model_slug"]
        cells = [r["display_name"]]
        for cat, d in dens_cols:
            entry = dens_lookup.get((slug, cat, d))
            val_str = _fmt_num(entry["mean_token_f1"]) if entry else "-"
            cells.append(_bold_md(val_str, slug in dens_best[(cat, d)]))
        dens_table_rows.append(cells)

    sections.append("## 5. Robustness by Occlusion Density (Token F1 ↑)")
    sections.append(
        _build_md_table(
            dens_headers,
            ["l", *(["r"] * len(dens_cols))],
            dens_table_rows,
        )
    )
    sections.append("")

    # 6. Truncation & Degeneration Sensitivity
    sens_rows = []
    for r in overall_rows:
        sens_rows.append(
            [
                r["display_name"],
                _fmt_num(r["mean_cer"]),
                _fmt_num(r["median_cer"]),
                _fmt_num(r["non_trunc_mean_cer"]),
                _fmt_num(r["mean_wer"]),
                _fmt_num(r["median_wer"]),
                _fmt_num(r["non_trunc_mean_wer"]),
                _fmt_num(r["mean_token_f1"]),
                _fmt_num(r["median_token_f1"]),
                _fmt_num(r["non_trunc_mean_token_f1"]),
                str(r["non_trunc_n"] if r["non_trunc_n"] is not None else "-"),
            ]
        )
    sections.append("## 6. Truncation & Degeneration Sensitivity")
    sections.append(
        _build_md_table(
            [
                "Model",
                "Mean CER",
                "Med CER",
                "Non-Trunc CER",
                "Mean WER",
                "Med WER",
                "Non-Trunc WER",
                "Mean F1",
                "Med F1",
                "Non-Trunc F1",
                "Non-Trunc N",
            ],
            ["l", "r", "r", "r", "r", "r", "r", "r", "r", "r", "r"],
            sens_rows,
        )
    )
    sections.append("")

    return "\n".join(sections)


def render_latex_tables(
    overall_rows: Sequence[dict[str, Any]],
    tvn_rows: Sequence[dict[str, Any]],
    type_rows: Sequence[dict[str, Any]],
    density_rows: Sequence[dict[str, Any]],
) -> str:
    """Render compact `booktabs` LaTeX tables ready to include in a 2-column A4 report."""
    blocks: list[str] = [
        "% Auto-generated by scripts/aggregate_results.py (requires \\usepackage{booktabs})",
        "",
    ]

    # Table 1: Overall Quantitative Results
    best_cer = _best_value_set(overall_rows, "mean_cer", True)
    best_wer = _best_value_set(overall_rows, "mean_wer", True)
    best_p = _best_value_set(overall_rows, "mean_token_precision", False)
    best_r = _best_value_set(overall_rows, "mean_token_recall", False)
    best_f1 = _best_value_set(overall_rows, "mean_token_f1", False)
    best_lat = _best_value_set(overall_rows, "mean_latency_sec", True)

    t1 = [
        "\\begin{table*}[t]",
        "\\centering",
        "\\caption{Overall zero-shot evaluation results on the OPRB test set (9,000 pages). Best value per metric is in \\textbf{bold}.}",
        "\\label{tab:overall_results}",
        "\\begin{tabular}{llrrrrrrr}",
        "\\toprule",
        "Model & Group & CER $\\downarrow$ & WER $\\downarrow$ & Prec. $\\uparrow$ & Rec. $\\uparrow$ & F1 $\\uparrow$ & Lat. (s) $\\downarrow$ & Trunc. (\\%) \\\\",
        "\\midrule",
    ]
    for r in overall_rows:
        slug = r["model_slug"]
        t1.append(
            " & ".join(
                [
                    _latex_escape(r["display_name"]),
                    _latex_escape(r["model_group"]),
                    _bold_tex(_fmt_num(r["mean_cer"]), slug in best_cer),
                    _bold_tex(_fmt_num(r["mean_wer"]), slug in best_wer),
                    _bold_tex(_fmt_num(r["mean_token_precision"]), slug in best_p),
                    _bold_tex(_fmt_num(r["mean_token_recall"]), slug in best_r),
                    _bold_tex(_fmt_num(r["mean_token_f1"]), slug in best_f1),
                    _bold_tex(_fmt_num(r["mean_latency_sec"], 3), slug in best_lat),
                    f"{r['pct_truncated']:.1f}\\%",
                ]
            )
            + " \\\\"
        )
    t1.extend(["\\bottomrule", "\\end{tabular}", "\\end{table*}", ""])
    blocks.extend(t1)

    # Table 2: Text vs. Non-Text Comparison
    best_t_cer = _best_value_set(tvn_rows, "text_mean_cer", True)
    best_t_wer = _best_value_set(tvn_rows, "text_mean_wer", True)
    best_t_f1 = _best_value_set(tvn_rows, "text_mean_token_f1", False)
    best_n_cer = _best_value_set(tvn_rows, "nontext_mean_cer", True)
    best_n_wer = _best_value_set(tvn_rows, "nontext_mean_wer", True)
    best_n_f1 = _best_value_set(tvn_rows, "nontext_mean_token_f1", False)

    t2 = [
        "\\begin{table*}[t]",
        "\\centering",
        "\\caption{Performance comparison between text-region (6,000 pages) and non-text-region (3,000 pages) occlusions.}",
        "\\label{tab:text_vs_nontext}",
        "\\begin{tabular}{lrrrrrrrr}",
        "\\toprule",
        " & \\multicolumn{3}{c}{Text-Region} & \\multicolumn{3}{c}{Non-Text-Region} & \\multicolumn{2}{c}{$\\Delta$ (Text $-$ Non-Text)} \\\\",
        "\\cmidrule(lr){2-4} \\cmidrule(lr){5-7} \\cmidrule(lr){8-9}",
        "Model & CER $\\downarrow$ & WER $\\downarrow$ & F1 $\\uparrow$ & CER $\\downarrow$ & WER $\\downarrow$ & F1 $\\uparrow$ & $\\Delta$ WER & $\\Delta$ F1 \\\\",
        "\\midrule",
    ]
    for r in tvn_rows:
        slug = r["model_slug"]
        t2.append(
            " & ".join(
                [
                    _latex_escape(r["display_name"]),
                    _bold_tex(_fmt_num(r["text_mean_cer"]), slug in best_t_cer),
                    _bold_tex(_fmt_num(r["text_mean_wer"]), slug in best_t_wer),
                    _bold_tex(_fmt_num(r["text_mean_token_f1"]), slug in best_t_f1),
                    _bold_tex(_fmt_num(r["nontext_mean_cer"]), slug in best_n_cer),
                    _bold_tex(_fmt_num(r["nontext_mean_wer"]), slug in best_n_wer),
                    _bold_tex(_fmt_num(r["nontext_mean_token_f1"]), slug in best_n_f1),
                    _fmt_signed(r["delta_wer_text_minus_nontext"]),
                    _fmt_signed(r["delta_f1_text_minus_nontext"]),
                ]
            )
            + " \\\\"
        )
    t2.extend(["\\bottomrule", "\\end{tabular}", "\\end{table*}", ""])
    blocks.extend(t2)

    # Table 3: Occlusion Type Token F1
    occ_types = _distinct_group_values(type_rows, "occlusion_type", OCCLUSION_TYPE_ORDER)
    type_lookup = {
        (r["model_slug"], r["category"], r["occlusion_type"]): r for r in type_rows
    }
    type_best: dict[str, set[str]] = {}
    for ot in occ_types:
        col_rows = [
            type_lookup[(r["model_slug"], "overall", ot)]
            for r in overall_rows
            if (r["model_slug"], "overall", ot) in type_lookup
        ]
        type_best[ot] = _best_value_set(col_rows, "mean_token_f1", False)

    t3 = [
        "\\begin{table*}[t]",
        "\\centering",
        "\\caption{Overall Token F1 ($\\uparrow$) across occlusion types on OPRB (9,000 pages).}",
        "\\label{tab:occlusion_type_f1}",
        f"\\begin{{tabular}}{{l{'r' * len(occ_types)}}}",
        "\\toprule",
        "Model & " + " & ".join(_latex_escape(ot) for ot in occ_types) + " \\\\",
        "\\midrule",
    ]
    for r in overall_rows:
        slug = r["model_slug"]
        cells = [_latex_escape(r["display_name"])]
        for ot in occ_types:
            entry = type_lookup.get((slug, "overall", ot))
            val_str = _fmt_num(entry["mean_token_f1"]) if entry else "-"
            cells.append(_bold_tex(val_str, slug in type_best[ot]))
        t3.append(" & ".join(cells) + " \\\\")
    t3.extend(["\\bottomrule", "\\end{tabular}", "\\end{table*}", ""])
    blocks.extend(t3)

    # Table 4: Occlusion Density Token F1
    densities = _distinct_group_values(density_rows, "occlusion_density", OCCLUSION_DENSITY_ORDER)
    dens_lookup = {
        (r["model_slug"], r["category"], r["occlusion_density"]): r for r in density_rows
    }
    dens_cols = [(cat, d) for cat in ("text", "nontext") for d in densities]
    dens_best: dict[tuple[str, str], set[str]] = {}
    for cat, d in dens_cols:
        col_rows = [
            dens_lookup[(r["model_slug"], cat, d)]
            for r in overall_rows
            if (r["model_slug"], cat, d) in dens_lookup
        ]
        dens_best[(cat, d)] = _best_value_set(col_rows, "mean_token_f1", False)

    n_dens = len(densities)
    t4 = [
        "\\begin{table*}[t]",
        "\\centering",
        "\\caption{Token F1 ($\\uparrow$) across occlusion density levels for text and non-text regions.}",
        "\\label{tab:occlusion_density_f1}",
        f"\\begin{{tabular}}{{l{'r' * len(dens_cols)}}}",
        "\\toprule",
        f" & \\multicolumn{{{n_dens}}}{{c}}{{Text-Region}} & \\multicolumn{{{n_dens}}}{{c}}{{Non-Text-Region}} \\\\",
        f"\\cmidrule(lr){{2-{1 + n_dens}}} \\cmidrule(lr){{{2 + n_dens}-{1 + 2 * n_dens}}}",
        "Model & " + " & ".join(_latex_escape(d) for _, d in dens_cols) + " \\\\",
        "\\midrule",
    ]
    for r in overall_rows:
        slug = r["model_slug"]
        cells = [_latex_escape(r["display_name"])]
        for cat, d in dens_cols:
            entry = dens_lookup.get((slug, cat, d))
            val_str = _fmt_num(entry["mean_token_f1"]) if entry else "-"
            cells.append(_bold_tex(val_str, slug in dens_best[(cat, d)]))
        t4.append(" & ".join(cells) + " \\\\")
    t4.extend(["\\bottomrule", "\\end{tabular}", "\\end{table*}", ""])
    blocks.extend(t4)

    return "\n".join(blocks)


def _write_csv(path: Path, rows: Sequence[dict[str, Any]], fieldnames: Sequence[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def update_run_all_summary(
    results_dir: Path,
    overall_rows: Sequence[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Rebuild `run_all_summary.{json,csv}` across all discovered models while keeping wall times."""
    existing_wall_times: dict[str, float] = {}
    summary_json_path = results_dir / "run_all_summary.json"
    if summary_json_path.is_file():
        try:
            existing_records = json.loads(summary_json_path.read_text(encoding="utf-8"))
            if isinstance(existing_records, list):
                for rec in existing_records:
                    if isinstance(rec, dict) and rec.get("model") and rec.get("wall_time_sec") is not None:
                        existing_wall_times[str(rec["model"])] = rec["wall_time_sec"]
        except (OSError, json.JSONDecodeError):
            pass

    records: list[dict[str, Any]] = []
    for r in overall_rows:
        slug = r["model_slug"]
        records.append(
            {
                "model": slug,
                "batch_size": r["batch_size"],
                "status": "ok" if r["n_errors"] == 0 else "partial",
                "wall_time_sec": existing_wall_times.get(slug),
                "mean_cer": r["mean_cer"],
                "mean_wer": r["mean_wer"],
                "mean_token_f1": r["mean_token_f1"],
                "mean_latency_sec": r["mean_latency_sec"],
                "n_success": r["n_success"],
                "n_errors": r["n_errors"],
                "n_possibly_truncated": r["n_possibly_truncated"],
                "error": "",
            }
        )

    summary_json_path.write_text(json.dumps(records, indent=2), encoding="utf-8")
    _write_csv(results_dir / "run_all_summary.csv", records, RUN_ALL_SUMMARY_FIELDS)
    return records


def aggregate_results(
    results_dir: Path = Path("results"),
    output_dir: Path | None = None,
    models: Sequence[str] | None = None,
    include_per_image: bool = True,
    refresh_run_all_summary: bool = True,
) -> dict[str, Any]:
    """Aggregate all evaluated models in `results_dir` and write comparison tables."""
    out_dir = output_dir or (results_dir / "comparison")
    out_dir.mkdir(parents=True, exist_ok=True)

    discovered = discover_model_dirs(results_dir, models=models)
    bundles = [
        load_model_bundle(slug, model_dir, include_per_image=include_per_image)
        for slug, model_dir in discovered
    ]

    overall_rows = build_overall_rows(bundles)
    tvn_rows = build_text_vs_nontext_rows(bundles)
    type_rows = build_grouped_comparison_rows(
        bundles,
        source_key="by_type",
        group_col="occlusion_type",
        value_order=OCCLUSION_TYPE_ORDER,
    )
    density_rows = build_grouped_comparison_rows(
        bundles,
        source_key="by_density",
        group_col="occlusion_density",
        value_order=OCCLUSION_DENSITY_ORDER,
    )

    overall_fields = list(overall_rows[0].keys())
    tvn_fields = list(tvn_rows[0].keys())
    type_fields = list(type_rows[0].keys())
    density_fields = list(density_rows[0].keys())

    _write_csv(out_dir / "overall_comparison.csv", overall_rows, overall_fields)
    _write_csv(out_dir / "text_vs_nontext.csv", tvn_rows, tvn_fields)
    _write_csv(out_dir / "occlusion_type_comparison.csv", type_rows, type_fields)
    _write_csv(out_dir / "occlusion_density_comparison.csv", density_rows, density_fields)

    md_text = render_markdown_tables(overall_rows, tvn_rows, type_rows, density_rows)
    tex_text = render_latex_tables(overall_rows, tvn_rows, type_rows, density_rows)
    (out_dir / "tables.md").write_text(md_text, encoding="utf-8")
    (out_dir / "tables.tex").write_text(tex_text, encoding="utf-8")

    summary_payload = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "results_dir": str(results_dir),
        "models": [r["model_slug"] for r in overall_rows],
        "overall": overall_rows,
        "text_vs_nontext": tvn_rows,
        "by_occlusion_type": type_rows,
        "by_occlusion_density": density_rows,
    }
    (out_dir / "comparison_summary.json").write_text(
        json.dumps(summary_payload, indent=2),
        encoding="utf-8",
    )

    if refresh_run_all_summary:
        update_run_all_summary(results_dir, overall_rows)

    return summary_payload


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Aggregate OPRB evaluation results across models into comparison tables."
    )
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument(
        "--models",
        nargs="*",
        default=None,
        help="Optional explicit list of model slugs to include.",
    )
    parser.add_argument(
        "--skip-per-image",
        action="store_true",
        help="Skip streaming per_image_results.csv (faster, omits median and non-truncated splits).",
    )
    parser.add_argument(
        "--no-update-run-all-summary",
        action="store_true",
        help="Do not rewrite results/run_all_summary.{json,csv}.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    payload = aggregate_results(
        results_dir=args.results_dir,
        output_dir=args.output_dir,
        models=args.models,
        include_per_image=not args.skip_per_image,
        refresh_run_all_summary=not args.no_update_run_all_summary,
    )
    out_dir = args.output_dir or (args.results_dir / "comparison")
    print(f"Aggregated {len(payload['models'])} models -> {out_dir}")
    for row in payload["overall"]:
        print(
            f"  {row['display_name']:14s} | CER={row['mean_cer']:.4f} | "
            f"WER={row['mean_wer']:.4f} | F1={row['mean_token_f1']:.4f} | "
            f"Lat={row['mean_latency_sec']:.3f}s | Trunc={row['pct_truncated']:.1f}%"
        )


if __name__ == "__main__":
    main()
