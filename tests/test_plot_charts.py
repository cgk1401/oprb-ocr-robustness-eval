"""Unit tests for `scripts/plot_charts.py`."""

from __future__ import annotations

import csv
import tempfile
import unittest
from pathlib import Path

from scripts.plot_charts import generate_all_charts, parse_args


def _write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


class PlotChartsTests(unittest.TestCase):
    """Verify CLI parsing, error handling, and chart file generation."""

    def test_parse_args_defaults_and_custom(self) -> None:
        defaults = parse_args([])
        self.assertEqual(defaults.comparison_dir, Path("results/comparison"))
        self.assertIsNone(defaults.output_dir)
        self.assertEqual(defaults.dpi, 300)
        self.assertEqual(defaults.formats, ["png", "pdf"])

        custom = parse_args(
            ["--comparison-dir", "cmp", "--output-dir", "figs", "--dpi", "150", "--formats", "png"]
        )
        self.assertEqual(custom.comparison_dir, Path("cmp"))
        self.assertEqual(custom.output_dir, Path("figs"))
        self.assertEqual(custom.dpi, 150)
        self.assertEqual(custom.formats, ["png"])

    def test_missing_comparison_csv_raises(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(FileNotFoundError):
                generate_all_charts(comparison_dir=Path(tmp))

    def test_generate_all_charts_creates_png_and_pdf_files(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            comp_dir = Path(tmp) / "comparison"

            _write_csv(
                comp_dir / "overall_comparison.csv",
                ["model_slug", "display_name", "model_group", "params_millions", "mean_token_f1", "mean_wer", "mean_latency_sec"],
                [
                    {
                        "model_slug": "qwen25_vl_3b",
                        "display_name": "Qwen2.5-VL-3B",
                        "model_group": "VLM",
                        "params_millions": 3754.62,
                        "mean_token_f1": 0.6924,
                        "mean_wer": 0.5188,
                        "mean_latency_sec": 3.298,
                    },
                    {
                        "model_slug": "doctr",
                        "display_name": "docTR",
                        "model_group": "OCR",
                        "params_millions": 41.22,
                        "mean_token_f1": 0.7126,
                        "mean_wer": 0.6152,
                        "mean_latency_sec": 0.340,
                    },
                ],
            )
            _write_csv(
                comp_dir / "text_vs_nontext.csv",
                ["model_slug", "display_name", "text_mean_token_f1", "nontext_mean_token_f1", "text_mean_wer", "nontext_mean_wer"],
                [
                    {
                        "model_slug": "qwen25_vl_3b",
                        "display_name": "Qwen2.5-VL-3B",
                        "text_mean_token_f1": 0.7099,
                        "nontext_mean_token_f1": 0.6574,
                        "text_mean_wer": 0.4594,
                        "nontext_mean_wer": 0.6375,
                    },
                    {
                        "model_slug": "doctr",
                        "display_name": "docTR",
                        "text_mean_token_f1": 0.7231,
                        "nontext_mean_token_f1": 0.6916,
                        "text_mean_wer": 0.5818,
                        "nontext_mean_wer": 0.6821,
                    },
                ],
            )
            _write_csv(
                comp_dir / "occlusion_type_comparison.csv",
                ["model_slug", "category", "occlusion_type", "mean_token_f1"],
                [
                    {"model_slug": "qwen25_vl_3b", "category": "overall", "occlusion_type": "Black_Ink", "mean_token_f1": 0.70},
                    {"model_slug": "qwen25_vl_3b", "category": "overall", "occlusion_type": "Sim", "mean_token_f1": 0.69},
                    {"model_slug": "doctr", "category": "overall", "occlusion_type": "Black_Ink", "mean_token_f1": 0.72},
                    {"model_slug": "doctr", "category": "overall", "occlusion_type": "Sim", "mean_token_f1": 0.73},
                ],
            )
            _write_csv(
                comp_dir / "occlusion_density_comparison.csv",
                ["model_slug", "category", "occlusion_density", "mean_token_f1"],
                [
                    {"model_slug": "qwen25_vl_3b", "category": "text", "occlusion_density": "0p5pct", "mean_token_f1": 0.714},
                    {"model_slug": "qwen25_vl_3b", "category": "text", "occlusion_density": "1p0pct", "mean_token_f1": 0.718},
                    {"model_slug": "qwen25_vl_3b", "category": "text", "occlusion_density": "2p0pct", "mean_token_f1": 0.698},
                    {"model_slug": "doctr", "category": "text", "occlusion_density": "0p5pct", "mean_token_f1": 0.735},
                    {"model_slug": "doctr", "category": "text", "occlusion_density": "1p0pct", "mean_token_f1": 0.734},
                    {"model_slug": "doctr", "category": "text", "occlusion_density": "2p0pct", "mean_token_f1": 0.710},
                ],
            )

            saved = generate_all_charts(comparison_dir=comp_dir, dpi=100, formats=("png", "pdf"))
            self.assertEqual(len(saved), 6)
            for path in saved:
                self.assertTrue(path.is_file(), f"Missing generated figure {path}")
                self.assertGreater(path.stat().st_size, 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
