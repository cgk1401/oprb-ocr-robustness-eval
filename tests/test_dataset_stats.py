"""Unit tests for OPRB dataset statistics."""

from __future__ import annotations

import csv
import json
import tempfile
import unittest
from pathlib import Path

from src.dataset_stats import (
    compute_dataset_stats,
    run_dataset_stats,
    summarize_numeric,
)


def _write_gt(path: Path, words: list[str]) -> None:
    lines = [
        f"{w}\t0\t0\t1\t1\t0\t0\t1\t1\tTimes\tparagraph"
        for w in words
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


class DatasetStatsTests(unittest.TestCase):
    """Verify percentile calculations, grouped distributions, and JSON/CSV exports."""

    def test_summarize_numeric_empty_and_non_empty(self) -> None:
        empty = summarize_numeric([])
        self.assertEqual(empty["count"], 0)
        self.assertIsNone(empty["mean"])

        summary = summarize_numeric([10, 20, 30, 40, 50])
        self.assertEqual(summary["count"], 5)
        self.assertAlmostEqual(summary["mean"], 30.0)
        self.assertEqual(summary["min"], 10)
        self.assertAlmostEqual(summary["p25"], 20.0)
        self.assertAlmostEqual(summary["median"], 30.0)
        self.assertAlmostEqual(summary["p95"], 48.0)
        self.assertEqual(summary["max"], 50)

    def test_run_dataset_stats_creates_json_and_csvs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            data_dir = tmp_dir / "data"
            out_dir = tmp_dir / "results"

            samples = [
                ("text", "ink__low__1", ["one", "two"]),
                ("text", "ink__high__2", ["a", "b", "c", "d"]),
                ("nontext", "stamp__low__3", ["alpha"]),
            ]
            for cat, stem, words in samples:
                (data_dir / cat / "img").mkdir(parents=True, exist_ok=True)
                (data_dir / cat / "gt").mkdir(parents=True, exist_ok=True)
                (data_dir / cat / "img" / f"{stem}.jpg").write_bytes(b"fake-img")
                _write_gt(data_dir / cat / "gt" / f"{stem}.txt", words)

            stats = run_dataset_stats(
                data_root=data_dir,
                output_dir=out_dir,
                download=False,
                include_image_sizes=False,
                show_progress=False,
            )

            self.assertEqual(stats["total_samples"], 3)
            self.assertEqual(stats["empty_gt_count"], 0)
            self.assertAlmostEqual(stats["overall_gt_tokens"]["mean"], 7 / 3)

            loaded_json = json.loads((out_dir / "dataset_stats.json").read_text(encoding="utf-8"))
            self.assertEqual(loaded_json["total_samples"], 3)

            with (out_dir / "dataset_by_category.csv").open("r", encoding="utf-8") as handle:
                by_cat = {r["category"]: int(r["n"]) for r in csv.DictReader(handle)}
            self.assertEqual(by_cat, {"nontext": 1, "text": 2})

            with (out_dir / "dataset_by_occlusion_type.csv").open("r", encoding="utf-8") as handle:
                by_type = list(csv.DictReader(handle))
            self.assertEqual(len(by_type), 2)

            empty_stats = compute_dataset_stats([])
            self.assertEqual(empty_stats["total_samples"], 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
