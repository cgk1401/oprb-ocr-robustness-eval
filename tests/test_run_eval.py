"""Unit tests for the unified evaluation script and model factory."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from models.base import BaseOCRModel, PredictionResult
from scripts.run_eval import MODEL_SPECS, build_model, parse_args, run_model_evaluation


class _FakeModel(BaseOCRModel):
    slug = "fake"
    model_id = "org/fake"
    category = "OCR"
    precision = "fp32"

    def __init__(self) -> None:
        super().__init__()
        self.unloaded = False

    def load(self) -> None:
        pass

    def predict(self, image_path: str | Path) -> PredictionResult:
        return PredictionResult(text="hello world")

    def unload(self) -> None:
        self.unloaded = True
        super().unload()


class RunEvalTests(unittest.TestCase):
    """Verify model registry factory, option filtering, CLI parsing, and zip output."""

    def test_build_model_instantiates_all_registered_models_with_filtered_options(self) -> None:
        for slug in MODEL_SPECS:
            model = build_model(
                slug,
                cache_dir="/tmp/cache",
                max_new_tokens=1024,
                min_confidence=0.25,
                ocr_version="PP-OCRv4",
                unused_kwarg="ignored",
            )
            self.assertIsInstance(model, BaseOCRModel)
            self.assertFalse(model.is_loaded)

        qwen_bf16 = build_model("qwen25_vl_3b", use_4bit=False)
        self.assertFalse(qwen_bf16.use_4bit)

        with self.assertRaises(ValueError):
            build_model("nonexistent_model")

    def test_parse_args_defaults_and_flags(self) -> None:
        args = parse_args(
            [
                "--model",
                "doctr",
                "--max-samples",
                "10",
                "--batch-size",
                "8",
                "--reco-batch-size",
                "64",
                "--zip-results",
            ]
        )
        self.assertEqual(args.model, "doctr")
        self.assertEqual(args.max_samples, 10)
        self.assertEqual(args.batch_size, 8)
        self.assertEqual(args.reco_batch_size, 64)
        self.assertTrue(args.zip_results)
        self.assertFalse(args.no_download)

    @patch("scripts.run_eval.build_model")
    @patch("scripts.run_eval.evaluate_model")
    @patch("scripts.run_eval.collect_test_pairs")
    @patch("scripts.run_eval.download_test_split")
    def test_run_model_evaluation_unloads_and_zips_results(
        self,
        mock_download,
        mock_collect,
        mock_eval,
        mock_build,
    ) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            model_dir = tmp_dir / "results" / "fake"
            model_dir.mkdir(parents=True)
            (model_dir / "run_config.json").write_text("{}", encoding="utf-8")

            fake_model = _FakeModel()
            mock_build.return_value = fake_model
            mock_collect.return_value = [{"category": "text", "sample_id": "ink__low__1"}]
            mock_eval.return_value = {
                "model_dir": str(model_dir),
                "results_csv": str(model_dir / "per_image_results.csv"),
                "overall": {"n_success": 1},
            }

            summary = run_model_evaluation(
                model_name="doctr",
                data_root=tmp_dir / "data",
                output_root=tmp_dir / "results",
                cache_dir=tmp_dir / "cache",
                download=True,
                max_samples_per_category=1,
                zip_results=True,
            )

            mock_download.assert_called_once()
            mock_collect.assert_called_once()
            mock_eval.assert_called_once()
            self.assertTrue(fake_model.unloaded)
            self.assertTrue(Path(summary["zip_path"]).exists())


if __name__ == "__main__":
    unittest.main(verbosity=2)
