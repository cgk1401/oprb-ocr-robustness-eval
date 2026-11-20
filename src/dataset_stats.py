"""Compute descriptive statistics for the OPRB test set (Section 2: Dataset Statistics)."""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable, Sequence

from src.dataset import (
    DEFAULT_DATA_ROOT,
    OPRB_CATEGORIES,
    collect_test_pairs,
    download_test_split,
    read_gt_tokens,
)


def _iter_progress(items: Sequence[Any], desc: str, enabled: bool) -> Iterable[Any]:
    if not enabled:
        return items
    try:
        from tqdm.auto import tqdm

        return tqdm(items, desc=desc)
    except ImportError:
        return items


def _percentile(sorted_vals: Sequence[int | float], q: float) -> float:
    """Compute linear-interpolated percentile for `q` in [0, 100] without NumPy."""
    if not sorted_vals:
        raise ValueError("Cannot compute percentile of an empty sequence.")
    if len(sorted_vals) == 1:
        return float(sorted_vals[0])

    pos = (len(sorted_vals) - 1) * (q / 100.0)
    lo = int(pos)
    hi = min(lo + 1, len(sorted_vals) - 1)
    frac = pos - lo
    return float(sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac)


def summarize_numeric(values: Sequence[int | float]) -> dict[str, float | int | None]:
    """Return count, mean, min, quartiles, p95, and max for a numeric sequence."""
    if not values:
        return {
            "count": 0,
            "mean": None,
            "min": None,
            "p25": None,
            "median": None,
            "p95": None,
            "max": None,
        }

    ordered = sorted(values)
    return {
        "count": len(ordered),
        "mean": sum(ordered) / len(ordered),
        "min": ordered[0],
        "p25": _percentile(ordered, 25.0),
        "median": _percentile(ordered, 50.0),
        "p95": _percentile(ordered, 95.0),
        "max": ordered[-1],
    }


def _read_image_size(image_path: str | Path) -> tuple[int, int] | None:
    """Read `(width, height)` from image header without decoding full pixels."""
    try:
        from PIL import Image

        with Image.open(image_path) as im:
            return int(im.width), int(im.height)
    except Exception:
        return None


def collect_sample_records(
    pairs: Sequence[dict[str, str]],
    include_image_sizes: bool = True,
    show_progress: bool = True,
) -> list[dict[str, Any]]:
    """Inspect GT token/char counts (and optional image sizes) for every test sample."""
    has_pillow = False
    if include_image_sizes:
        try:
            import PIL.Image  # noqa: F401

            has_pillow = True
        except ImportError:
            has_pillow = False

    records: list[dict[str, Any]] = []
    for sample in _iter_progress(pairs, desc="Inspecting OPRB stats", enabled=show_progress):
        tokens = read_gt_tokens(sample["gt_path"])
        transcript = " ".join(tokens)
        rec: dict[str, Any] = {
            "category": sample["category"],
            "sample_id": sample["sample_id"],
            "occlusion_type": sample["occlusion_type"],
            "occlusion_density": sample["occlusion_density"],
            "gt_tokens": len(tokens),
            "gt_chars": len(transcript),
        }
        if include_image_sizes and has_pillow:
            dims = _read_image_size(sample["image_path"])
            rec["width"] = dims[0] if dims else None
            rec["height"] = dims[1] if dims else None
        records.append(rec)

    return records


def _group_stats(
    records: Sequence[dict[str, Any]],
    group_by: Sequence[str],
    total_count: int,
) -> list[dict[str, Any]]:
    buckets: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)
    for rec in records:
        key = tuple(rec.get(col, "unknown") for col in group_by)
        buckets[key].append(rec)

    rows: list[dict[str, Any]] = []
    for key in sorted(buckets.keys(), key=lambda vals: tuple(str(v) for v in vals)):
        bucket = buckets[key]
        tok_stats = summarize_numeric([r["gt_tokens"] for r in bucket])
        char_stats = summarize_numeric([r["gt_chars"] for r in bucket])
        row: dict[str, Any] = {col: val for col, val in zip(group_by, key)}
        row.update(
            {
                "n": len(bucket),
                "share_pct": (100.0 * len(bucket) / total_count) if total_count else 0.0,
                "mean_gt_tokens": tok_stats["mean"],
                "median_gt_tokens": tok_stats["median"],
                "p95_gt_tokens": tok_stats["p95"],
                "max_gt_tokens": tok_stats["max"],
                "mean_gt_chars": char_stats["mean"],
            }
        )
        rows.append(row)
    return rows


def compute_dataset_stats(records: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate dataset distributions across categories, occlusion types, and densities."""
    total = len(records)
    token_counts = [r["gt_tokens"] for r in records]
    char_counts = [r["gt_chars"] for r in records]

    stats: dict[str, Any] = {
        "total_samples": total,
        "empty_gt_count": sum(1 for c in token_counts if c == 0),
        "overall_gt_tokens": summarize_numeric(token_counts),
        "overall_gt_chars": summarize_numeric(char_counts),
        "by_category": _group_stats(records, ["category"], total),
        "by_occlusion_type": _group_stats(records, ["category", "occlusion_type"], total),
        "by_density": _group_stats(records, ["category", "occlusion_density"], total),
        "by_type_and_density": _group_stats(
            records, ["category", "occlusion_type", "occlusion_density"], total
        ),
    }

    if any("width" in r for r in records):
        widths = [r["width"] for r in records if r.get("width") is not None]
        heights = [r["height"] for r in records if r.get("height") is not None]
        unreadable = sum(1 for r in records if r.get("width") is None)
        stats["image_sizes"] = {
            "width": summarize_numeric(widths),
            "height": summarize_numeric(heights),
            "unreadable_count": unreadable,
        }

    return stats


def _write_csv(path: Path, rows: Sequence[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return

    fieldnames = list(rows[0].keys())
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def save_dataset_stats(stats: dict[str, Any], output_dir: str | Path) -> Path:
    """Save `dataset_stats.json` and summary CSV tables into `output_dir`."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    json_path = out_dir / "dataset_stats.json"
    json_path.write_text(json.dumps(stats, indent=2), encoding="utf-8")

    _write_csv(out_dir / "dataset_by_category.csv", stats["by_category"])
    _write_csv(out_dir / "dataset_by_occlusion_type.csv", stats["by_occlusion_type"])
    _write_csv(out_dir / "dataset_by_density.csv", stats["by_density"])
    _write_csv(out_dir / "dataset_by_type_and_density.csv", stats["by_type_and_density"])
    return json_path


def run_dataset_stats(
    data_root: str | Path = DEFAULT_DATA_ROOT,
    output_dir: str | Path = Path("results"),
    categories: Sequence[str] = OPRB_CATEGORIES,
    download: bool = False,
    cache_dir: str | Path | None = None,
    include_image_sizes: bool = True,
    show_progress: bool = True,
) -> dict[str, Any]:
    """Optionally download OPRB test archives, compute stats, and write JSON/CSV outputs."""
    if download:
        download_test_split(
            categories=categories,
            data_root=data_root,
            cache_dir=cache_dir,
            show_progress=show_progress,
        )

    pairs = collect_test_pairs(
        categories=categories,
        data_root=data_root,
        max_samples_per_category=None,
    )
    records = collect_sample_records(
        pairs,
        include_image_sizes=include_image_sizes,
        show_progress=show_progress,
    )
    stats = compute_dataset_stats(records)
    save_dataset_stats(stats, output_dir=output_dir)
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description="Compute OPRB test-set statistics.")
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--output-dir", type=Path, default=Path("results"))
    parser.add_argument("--cache-dir", type=Path, default=None)
    parser.add_argument("--download", action="store_true", help="Download OPRB test split first.")
    parser.add_argument("--no-image-sizes", action="store_true", help="Skip reading image headers.")
    args = parser.parse_args()

    stats = run_dataset_stats(
        data_root=args.data_root,
        output_dir=args.output_dir,
        download=args.download,
        cache_dir=args.cache_dir,
        include_image_sizes=not args.no_image_sizes,
    )
    print(f"Total samples: {stats['total_samples']:,} | Empty GT: {stats['empty_gt_count']}")
    print("GT tokens summary:", json.dumps(stats["overall_gt_tokens"], indent=2))
    print(f"Saved stats to {args.output_dir}")


if __name__ == "__main__":
    main()
