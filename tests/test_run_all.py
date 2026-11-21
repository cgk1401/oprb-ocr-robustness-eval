"""Unit tests for the sequential multi-model runner (`scripts/run_all.py`)."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts.run_all import (
    DEFAULT_BATCH_SIZES,
    DEFAULT_MAIN_MODELS,
    parse_args,
    parse_batch_overrides,
    run_sequential_benchmark,
)


class RunAllTests(unittest.TestCase):
    """Verify sequential ordering, batch overrides, failure isolation, and summary output."""

    def test_defaults_exclude_paddleocr_and_parse_overrides(self) -> None:
        self.assertNotIn("paddleocr", DEFAULT_MAIN_MODELS)
        self.assertEqual(
            parse_batch_overrides(["qwen25_vl_3b=12", "internvl3_1b=32"]),
            {"qwen25_vl_3b": 12, "internvl3_1b": 32},
        )
        with self.assertRaises(ValueError):
            parse_batch_overrides(["bad_format"])
        with self.assertRaises(ValueError):
            parse_batch_overrides(["unknown_model=4"])
        with self.assertRaises(ValueError):
            parse_batch_overrides(["doctr=0"])

        args = parse_args(["--models", "easyocr", "qwen25_vl_3b", "--no-download"])
        self.assertEqual(args.models, ["easyocr", "qwen25_vl_3b"])
        self.assertTrue(args.no_download)

    @patch("scripts.run_all.download_test_split")
    @patch("scripts.run_all.run_model_evaluation")
    def test_sequential_benchmark_continues_after_error_and_saves_summary(
        self,
        mock_eval,
        mock_download,
    ) -> None:
        calls: list[tuple[str, int, dict]] = []

        def _fake_run_eval(**kwargs):
            name = kwargs["model_name"]
            calls.append((name, kwargs["batch_size"], kwargs))
            if name == "internvl3_1b":
                raise RuntimeError("Simulated HF download failure")
            return {
                "overall": {
                    "mean_cer": 0.3,
                    "mean_wer": 0.4,
                    "mean_token_f1": 0.7,
                    "mean_latency_sec": 1.5,
                    "n_success": 10,
                    "n_errors": 0,
                    "n_possibly_truncated": 0,
                }
            }

        mock_eval.side_effect = _fake_run_eval

        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "results"
            records = run_sequential_benchmark(
                models=["easyocr", "internvl3_1b", "qwen25_vl_3b"],
                output_root=out_dir,
                download=True,
                batch_overrides={"qwen25_vl_3b": 20},
                continue_on_error=True,
            )

            mock_download.assert_called_once()
            self.assertEqual(
                [(c[0], c[1]) for c in calls],
                [
                    ("easyocr", DEFAULT_BATCH_SIZES["easyocr"]),
                    ("internvl3_1b", DEFAULT_BATCH_SIZES["internvl3_1b"]),
                    ("qwen25_vl_3b", 20),
                ],
            )
            # Qwen defaults to bfloat16 (use_4bit=False) in run_all.py, and download=False inside loop.
            self.assertFalse(calls[2][2]["use_4bit"])
            self.assertFalse(calls[0][2]["download"])

            self.assertEqual([r["status"] for r in records], ["ok", "error", "ok"])
            summary_json = json.loads((out_dir / "run_all_summary.json").read_text(encoding="utf-8"))
            self.assertEqual(len(summary_json), 3)
            self.assertTrue((out_dir / "run_all_summary.csv").exists())


if __name__ == "__main__":
    unittest.main(verbosity=2)
