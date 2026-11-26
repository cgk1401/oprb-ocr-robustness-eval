"""Unit tests for `scripts/aggregate_results.py`."""

from __future__ import annotations

import csv
import json
import tempfile
import unittest
from pathlib import Path

from scripts.aggregate_results import (
    aggregate_results,
    discover_model_dirs,
)


def _write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _create_fake_model(
    results_dir: Path,
    slug: str,
    group: str,
    params: int,
    batch_size: int,
    per_image_rows: list[dict[str, object]],
) -> None:
    mdir = results_dir / slug
    mdir.mkdir(parents=True, exist_ok=True)

    ok_rows = [r for r in per_image_rows if r["status"] == "ok"]
    n_ok = len(ok_rows)
    mean_cer = sum(float(r["cer"]) for r in ok_rows) / n_ok
    mean_wer = sum(float(r["wer"]) for r in ok_rows) / n_ok
    mean_p = sum(float(r["token_precision"]) for r in ok_rows) / n_ok
    mean_r = sum(float(r["token_recall"]) for r in ok_rows) / n_ok
    mean_f1 = sum(float(r["token_f1"]) for r in ok_rows) / n_ok
    mean_lat = sum(float(r["latency_sec"]) for r in ok_rows) / n_ok
    n_trunc = sum(1 for r in ok_rows if r["possibly_truncated"])

    cfg = {
        "dataset": "kpurkayastha/OPRB",
        "split": "test",
        "batch_size": batch_size,
        "latency_mode": f"amortized_batch_{batch_size}",
        "model_info": {
            "slug": slug,
            "model_id": f"org/{slug}_id",
            "category": group,
            "precision": "bfloat16" if group == "VLM" else "fp32",
            "max_new_tokens": 2048 if group == "VLM" else None,
            "num_parameters": params,
        },
        "runtime": {"gpu_name": "Test GPU"},
        "metrics": {
            "mean_cer": mean_cer,
            "mean_wer": mean_wer,
            "mean_token_precision": mean_p,
            "mean_token_recall": mean_r,
            "mean_token_f1": mean_f1,
            "mean_latency_sec": mean_lat,
            "n_success": n_ok,
            "n_errors": len(per_image_rows) - n_ok,
            "n_possibly_truncated": n_trunc,
        },
    }
    (mdir / "run_config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")

    per_fields = [
        "category",
        "sample_id",
        "occlusion_type",
        "occlusion_density",
        "status",
        "prediction",
        "ground_truth",
        "latency_sec",
        "possibly_truncated",
        "cer",
        "wer",
        "token_precision",
        "token_recall",
        "token_f1",
    ]
    _write_csv(mdir / "per_image_results.csv", per_fields, per_image_rows)

    def _summarize(group_cols: list[str]) -> list[dict[str, object]]:
        buckets: dict[tuple[str, ...], list[dict[str, object]]] = {}
        for row in ok_rows:
            key = tuple(str(row[c]) for c in group_cols)
            buckets.setdefault(key, []).append(row)
        out = []
        for key, items in sorted(buckets.items()):
            entry: dict[str, object] = {c: v for c, v in zip(group_cols, key)}
            entry["n"] = len(items)
            entry["mean_cer"] = sum(float(i["cer"]) for i in items) / len(items)
            entry["mean_wer"] = sum(float(i["wer"]) for i in items) / len(items)
            entry["mean_token_precision"] = sum(float(i["token_precision"]) for i in items) / len(items)
            entry["mean_token_recall"] = sum(float(i["token_recall"]) for i in items) / len(items)
            entry["mean_token_f1"] = sum(float(i["token_f1"]) for i in items) / len(items)
            entry["mean_latency_sec"] = sum(float(i["latency_sec"]) for i in items) / len(items)
            entry["truncated"] = sum(1 for i in items if i["possibly_truncated"])
            out.append(entry)
        return out

    metric_cols = [
        "mean_cer",
        "mean_wer",
        "mean_token_precision",
        "mean_token_recall",
        "mean_token_f1",
        "mean_latency_sec",
    ]
    _write_csv(mdir / "summary_by_category.csv", ["category", "n", *metric_cols, "truncated"], _summarize(["category"]))
    _write_csv(
        mdir / "summary_by_occlusion_type.csv",
        ["category", "occlusion_type", "n", *metric_cols, "truncated"],
        _summarize(["category", "occlusion_type"]),
    )
    _write_csv(
        mdir / "summary_by_density.csv",
        ["category", "occlusion_density", "n", *metric_cols, "truncated"],
        _summarize(["category", "occlusion_density"]),
    )


class AggregateResultsTests(unittest.TestCase):
    """Verify discovery, metrics aggregation, CSV/JSON/MD/LaTeX output, and summary update."""

    def _build_fixture(self, root: Path) -> Path:
        results_dir = root / "results"
        results_dir.mkdir(parents=True, exist_ok=True)
        (results_dir / "comparison").mkdir(exist_ok=True)

        # Pre-existing run_all_summary.json with wall_time_sec for doctr only
        (results_dir / "run_all_summary.json").write_text(
            json.dumps([{"model": "doctr", "wall_time_sec": 1234.5}]),
            encoding="utf-8",
        )

        _create_fake_model(
            results_dir,
            slug="doctr",
            group="OCR",
            params=41_220_609,
            batch_size=64,
            per_image_rows=[
                {
                    "category": "text",
                    "sample_id": "s1",
                    "occlusion_type": "Black_Ink",
                    "occlusion_density": "0p5pct",
                    "status": "ok",
                    "prediction": "hello world",
                    "ground_truth": "hello world",
                    "latency_sec": 0.2,
                    "possibly_truncated": False,
                    "cer": 0.1,
                    "wer": 0.2,
                    "token_precision": 0.9,
                    "token_recall": 0.8,
                    "token_f1": 0.85,
                },
                {
                    "category": "text",
                    "sample_id": "s2",
                    "occlusion_type": "Sim",
                    "occlusion_density": "unknown",
                    "status": "ok",
                    "prediction": "foo",
                    "ground_truth": "foo bar",
                    "latency_sec": 0.4,
                    "possibly_truncated": False,
                    "cer": 0.3,
                    "wer": 0.4,
                    "token_precision": 0.8,
                    "token_recall": 0.6,
                    "token_f1": 0.68,
                },
                {
                    "category": "nontext",
                    "sample_id": "s3",
                    "occlusion_type": "Black_Ink",
                    "occlusion_density": "0p5pct",
                    "status": "ok",
                    "prediction": "",
                    "ground_truth": "fig 1",
                    "latency_sec": 0.3,
                    "possibly_truncated": False,
                    "cer": 1.2,
                    "wer": 1.5,
                    "token_precision": 0.7,
                    "token_recall": 0.5,
                    "token_f1": 0.58,
                },
            ],
        )

        _create_fake_model(
            results_dir,
            slug="qwen25_vl_3b",
            group="VLM",
            params=3_754_622_976,
            batch_size=64,
            per_image_rows=[
                {
                    "category": "text",
                    "sample_id": "s1",
                    "occlusion_type": "Black_Ink",
                    "occlusion_density": "0p5pct",
                    "status": "ok",
                    "prediction": "hello world",
                    "ground_truth": "hello world",
                    "latency_sec": 3.0,
                    "possibly_truncated": False,
                    "cer": 0.05,
                    "wer": 0.1,
                    "token_precision": 0.95,
                    "token_recall": 0.9,
                    "token_f1": 0.92,
                },
                {
                    "category": "text",
                    "sample_id": "s2",
                    "occlusion_type": "Sim",
                    "occlusion_density": "unknown",
                    "status": "ok",
                    "prediction": "repeat",
                    "ground_truth": "foo bar",
                    "latency_sec": 4.0,
                    "possibly_truncated": True,
                    "cer": 1.4,
                    "wer": 1.6,
                    "token_precision": 0.4,
                    "token_recall": 0.3,
                    "token_f1": 0.34,
                },
                {
                    "category": "nontext",
                    "sample_id": "s3",
                    "occlusion_type": "Black_Ink",
                    "occlusion_density": "0p5pct",
                    "status": "ok",
                    "prediction": "fig 1",
                    "ground_truth": "fig 1",
                    "latency_sec": 2.0,
                    "possibly_truncated": False,
                    "cer": 0.2,
                    "wer": 0.3,
                    "token_precision": 0.85,
                    "token_recall": 0.75,
                    "token_f1": 0.8,
                },
            ],
        )
        return results_dir

    def test_discovery_order_and_missing_model_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            results_dir = self._build_fixture(Path(tmp))
            found = discover_model_dirs(results_dir)
            # Preferred order places qwen25_vl_3b before doctr and ignores comparison/.
            self.assertEqual([slug for slug, _ in found], ["qwen25_vl_3b", "doctr"])

            subset = discover_model_dirs(results_dir, models=["doctr"])
            self.assertEqual([slug for slug, _ in subset], ["doctr"])

            with self.assertRaises(FileNotFoundError):
                discover_model_dirs(results_dir, models=["nonexistent"])

    def test_aggregate_outputs_diagnostics_weighted_overall_and_wall_time(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            results_dir = self._build_fixture(Path(tmp))
            payload = aggregate_results(results_dir=results_dir)

            comp_dir = results_dir / "comparison"
            for fname in (
                "overall_comparison.csv",
                "text_vs_nontext.csv",
                "occlusion_type_comparison.csv",
                "occlusion_density_comparison.csv",
                "comparison_summary.json",
                "tables.md",
                "tables.tex",
            ):
                self.assertTrue((comp_dir / fname).is_file(), f"Missing {fname}")

            overall = {r["model_slug"]: r for r in payload["overall"]}
            qwen = overall["qwen25_vl_3b"]
            doctr = overall["doctr"]

            # Diagnostics from per_image_results.csv
            self.assertAlmostEqual(qwen["median_cer"], 0.2)
            self.assertEqual(qwen["non_trunc_n"], 2)
            self.assertAlmostEqual(qwen["non_trunc_mean_token_f1"], (0.92 + 0.8) / 2)
            self.assertEqual(qwen["trunc_n"], 1)
            self.assertAlmostEqual(qwen["trunc_mean_token_f1"], 0.34)
            self.assertEqual(qwen["n_cer_gt_1"], 1)
            self.assertEqual(qwen["n_wer_gt_1"], 1)
            self.assertEqual(qwen["n_f1_ge_07"], 2)

            self.assertEqual(doctr["n_empty_pred"], 1)
            self.assertEqual(doctr["n_cer_gt_1"], 1)

            # Text vs Non-Text deltas
            tvn = {r["model_slug"]: r for r in payload["text_vs_nontext"]}
            doctr_tvn = tvn["doctr"]
            self.assertAlmostEqual(doctr_tvn["text_mean_token_f1"], (0.85 + 0.68) / 2)
            self.assertAlmostEqual(doctr_tvn["nontext_mean_token_f1"], 0.58)
            self.assertAlmostEqual(
                doctr_tvn["delta_f1_text_minus_nontext"],
                ((0.85 + 0.68) / 2) - 0.58,
            )

            # Weighted overall in occlusion_type_comparison.csv (Black_Ink has 1 text + 1 nontext)
            with (comp_dir / "occlusion_type_comparison.csv").open(encoding="utf-8") as handle:
                type_rows = list(csv.DictReader(handle))
            doctr_black_overall = next(
                r
                for r in type_rows
                if r["model_slug"] == "doctr"
                and r["category"] == "overall"
                and r["occlusion_type"] == "Black_Ink"
            )
            self.assertEqual(int(doctr_black_overall["n"]), 2)
            self.assertAlmostEqual(float(doctr_black_overall["mean_token_f1"]), (0.85 + 0.58) / 2)

            # Markdown and LaTeX checks
            md_text = (comp_dir / "tables.md").read_text(encoding="utf-8")
            tex_text = (comp_dir / "tables.tex").read_text(encoding="utf-8")
            self.assertIn("Qwen2.5-VL-3B", md_text)
            self.assertIn("docTR", md_text)
            self.assertIn("\\toprule", tex_text)
            self.assertIn("\\bottomrule", tex_text)
            self.assertIn("Black\\_Ink", tex_text)

            # run_all_summary preserves existing wall_time_sec for doctr
            run_all = json.loads((results_dir / "run_all_summary.json").read_text(encoding="utf-8"))
            self.assertEqual(len(run_all), 2)
            by_model = {r["model"]: r for r in run_all}
            self.assertEqual(by_model["doctr"]["wall_time_sec"], 1234.5)
            self.assertIsNone(by_model["qwen25_vl_3b"]["wall_time_sec"])

    def test_no_update_run_all_summary_flag(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            results_dir = self._build_fixture(Path(tmp))
            before = (results_dir / "run_all_summary.json").read_text(encoding="utf-8")
            aggregate_results(results_dir=results_dir, refresh_run_all_summary=False)
            after = (results_dir / "run_all_summary.json").read_text(encoding="utf-8")
            self.assertEqual(before, after)
            self.assertFalse((results_dir / "run_all_summary.csv").exists())


if __name__ == "__main__":
    unittest.main(verbosity=2)
