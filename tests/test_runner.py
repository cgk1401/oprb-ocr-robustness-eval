"""Unit tests for evaluation runner, checkpointing, resume, and summary aggregation."""

from __future__ import annotations

import csv
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from models.base import BaseOCRModel, PredictionResult
from src.runner import (
    EvaluationConfig,
    aggregate_by_group,
    compute_overall_summary,
    evaluate_model,
    load_existing_results,
)


class _StubModel(BaseOCRModel):
    slug = "stub_ocr"
    model_id = "local/stub-ocr"
    category = "OCR"
    precision = "fp32"

    def __init__(self, fail_stem: str | None = None) -> None:
        super().__init__()
        self.fail_stem = fail_stem
        self.load_calls = 0
        self.predict_calls: list[str] = []

    def load(self) -> None:
        self.load_calls += 1

    def predict(self, image_path: str | Path) -> PredictionResult:
        stem = Path(image_path).stem
        self.predict_calls.append(stem)
        if stem == self.fail_stem:
            raise RuntimeError("Simulated inference crash")
        return PredictionResult(
            text="hello world",
            generated_tokens=2,
            possibly_truncated=stem.endswith("_trunc"),
        )


def _fake_compute_metrics(ground_truth: str, prediction: str, normalize_case: bool = True):
    return {
        "cer": 0.0 if ground_truth == prediction else 0.5,
        "wer": 0.0 if ground_truth == prediction else 0.5,
        "token_precision": 1.0,
        "token_recall": 1.0,
        "token_f1": 1.0,
        "gt_words": len(ground_truth.split()),
        "pred_words": len((prediction or "").split()),
    }


def _create_mock_pair(root: Path, category: str, stem: str, gt_text: str) -> dict[str, str]:
    img_dir = root / category / "img"
    gt_dir = root / category / "gt"
    img_dir.mkdir(parents=True, exist_ok=True)
    gt_dir.mkdir(parents=True, exist_ok=True)

    img_path = img_dir / f"{stem}.jpg"
    gt_path = gt_dir / f"{stem}.txt"
    img_path.write_bytes(b"fake-jpg")

    lines = [
        f"{tok}\t0\t0\t1\t1\t0\t0\t1\t1\tTimes\tparagraph"
        for tok in gt_text.split()
    ]
    gt_path.write_text("\n".join(lines), encoding="utf-8")

    parts = stem.split("__", 2)
    return {
        "category": category,
        "sample_id": stem,
        "image_path": str(img_path),
        "gt_path": str(gt_path),
        "occlusion_type": parts[0],
        "occlusion_density": parts[1] if len(parts) > 1 else "unknown",
    }


class RunnerTests(unittest.TestCase):
    """Verify evaluation checkpointing, resume, error handling, and summary CSVs."""

    @patch("src.runner.compute_metrics", side_effect=_fake_compute_metrics)
    def test_evaluate_model_checkpoints_resumes_and_retries_errors(self, _mock_metrics) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            data_dir = tmp_dir / "data"
            out_dir = tmp_dir / "results"

            pairs = [
                _create_mock_pair(data_dir, "text", "ink__low__1", "hello world"),
                _create_mock_pair(data_dir, "text", "stamp__high__2_trunc", "hello world"),
                _create_mock_pair(data_dir, "nontext", "dust__low__3", "hello world"),
            ]
            cfg = EvaluationConfig(
                output_root=out_dir,
                max_samples_per_category=None,
                empty_cache_each_step=False,
                show_progress=False,
            )

            # First run fails on one sample and records 2 successes + 1 error.
            first_model = _StubModel(fail_stem="stamp__high__2_trunc")
            first_summary = evaluate_model(first_model, pairs, cfg)
            self.assertEqual(first_model.load_calls, 1)
            self.assertEqual(first_summary["overall"]["n_success"], 2)
            self.assertEqual(first_summary["overall"]["n_errors"], 1)

            # Second run resumes: skips the 2 successful samples and retries the failed one.
            resumed_model = _StubModel(fail_stem=None)
            resumed_summary = evaluate_model(resumed_model, pairs, cfg)
            self.assertEqual(resumed_model.predict_calls, ["stamp__high__2_trunc"])
            self.assertEqual(resumed_summary["overall"]["n_success"], 3)
            self.assertEqual(resumed_summary["overall"]["n_errors"], 0)
            self.assertEqual(resumed_summary["overall"]["n_possibly_truncated"], 1)
            self.assertAlmostEqual(resumed_summary["overall"]["mean_wer"], 0.0)

            model_dir = out_dir / "stub_ocr"
            with (model_dir / "per_image_results.csv").open("r", encoding="utf-8") as handle:
                saved_rows = list(csv.DictReader(handle))
            self.assertEqual(len(saved_rows), 3)

            with (model_dir / "summary_by_category.csv").open("r", encoding="utf-8") as handle:
                cat_rows = list(csv.DictReader(handle))
            self.assertEqual({r["category"]: int(r["n"]) for r in cat_rows}, {"nontext": 1, "text": 2})

            run_cfg = json.loads((model_dir / "run_config.json").read_text(encoding="utf-8"))
            self.assertTrue(run_cfg["no_finetuning"])
            self.assertEqual(run_cfg["model_info"]["slug"], "stub_ocr")
            self.assertEqual(run_cfg["metrics"]["n_success"], 3)

    def test_load_existing_results_and_aggregations(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            csv_path = Path(tmp) / "per_image_results.csv"
            rows = [
                {
                    "category": "text",
                    "sample_id": "ink__low__1",
                    "occlusion_type": "ink",
                    "occlusion_density": "low",
                    "status": "ok",
                    "latency_sec": 0.5,
                    "possibly_truncated": True,
                    "cer": 0.1,
                    "wer": 0.2,
                    "token_precision": 0.9,
                    "token_recall": 0.8,
                    "token_f1": 0.85,
                },
                {
                    "category": "text",
                    "sample_id": "ink__high__2",
                    "occlusion_type": "ink",
                    "occlusion_density": "high",
                    "status": "error",
                    "error": "OOM",
                },
            ]
            with csv_path.open("w", encoding="utf-8", newline="") as handle:
                writer = csv.DictWriter(
                    handle,
                    fieldnames=[
                        "category",
                        "sample_id",
                        "occlusion_type",
                        "occlusion_density",
                        "status",
                        "latency_sec",
                        "possibly_truncated",
                        "cer",
                        "wer",
                        "token_precision",
                        "token_recall",
                        "token_f1",
                        "error",
                    ],
                )
                writer.writeheader()
                writer.writerows(rows)

            valid = {("text", "ink__low__1"), ("text", "ink__high__2")}
            kept, done = load_existing_results(csv_path, valid_keys=valid, retry_errors=True)
            self.assertEqual(done, {("text", "ink__low__1")})
            self.assertEqual(len(kept), 1)
            self.assertTrue(kept[0]["possibly_truncated"])
            self.assertAlmostEqual(kept[0]["cer"], 0.1)

            overall = compute_overall_summary(kept)
            self.assertEqual(overall["n_possibly_truncated"], 1)
            grouped = aggregate_by_group(kept, ["category", "occlusion_type"])
            self.assertEqual(grouped[0]["n"], 1)
            self.assertEqual(grouped[0]["truncated"], 1)

    def test_load_existing_results_handles_large_gt_fields(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            csv_path = Path(tmp) / "per_image_results.csv"
            huge_gt = "word " * 40000  # > 131,072 default csv field limit
            with csv_path.open("w", encoding="utf-8", newline="") as handle:
                writer = csv.DictWriter(
                    handle,
                    fieldnames=["category", "sample_id", "status", "ground_truth"],
                )
                writer.writeheader()
                writer.writerow(
                    {
                        "category": "nontext",
                        "sample_id": "Sim__11.tar_large_doc",
                        "status": "ok",
                        "ground_truth": huge_gt,
                    }
                )

            kept, done = load_existing_results(
                csv_path,
                valid_keys={("nontext", "Sim__11.tar_large_doc")},
            )
            self.assertEqual(done, {("nontext", "Sim__11.tar_large_doc")})
            self.assertEqual(len(kept[0]["ground_truth"]), len(huge_gt))

    @patch("src.runner.compute_metrics", side_effect=_fake_compute_metrics)
    def test_evaluate_model_batch_and_fallback_on_error(self, _mock_metrics) -> None:
        class _BatchModel(BaseOCRModel):
            slug = "batch_stub"
            model_id = "local/batch-stub"
            category = "VLM"
            precision = "bfloat16"

            def __init__(self, fail_batch: bool = False) -> None:
                super().__init__()
                self.fail_batch = fail_batch
                self.batch_calls: list[int] = []
                self.single_calls: list[str] = []

            def load(self) -> None:
                pass

            def predict(self, image_path: str | Path) -> PredictionResult:
                stem = Path(image_path).stem
                self.single_calls.append(stem)
                if stem == "ink__high__2":
                    raise RuntimeError("Corrupted image")
                return PredictionResult(text="hello world", generated_tokens=2)

            def predict_batch(self, image_paths):
                self.batch_calls.append(len(image_paths))
                if self.fail_batch:
                    raise RuntimeError("CUDA out of memory")
                return [
                    PredictionResult(text="hello world", generated_tokens=2)
                    for _ in image_paths
                ]

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            data_dir = tmp_dir / "data"
            pairs = [
                _create_mock_pair(data_dir, "text", "ink__low__1", "hello world"),
                _create_mock_pair(data_dir, "text", "ink__high__2", "hello world"),
                _create_mock_pair(data_dir, "nontext", "dust__low__3", "hello world"),
            ]

            ok_model = _BatchModel(fail_batch=False)
            ok_cfg = EvaluationConfig(
                output_root=tmp_dir / "out_ok",
                batch_size=2,
                empty_cache_each_step=False,
                show_progress=False,
            )
            ok_summary = evaluate_model(ok_model, pairs, ok_cfg)
            self.assertEqual(ok_model.batch_calls, [2])
            self.assertEqual(ok_model.single_calls, ["dust__low__3"])
            self.assertEqual(ok_summary["overall"]["n_success"], 3)
            run_cfg = json.loads(
                (Path(ok_summary["model_dir"]) / "run_config.json").read_text(encoding="utf-8")
            )
            self.assertEqual(run_cfg["batch_size"], 2)
            self.assertEqual(run_cfg["latency_mode"], "amortized_batch_2")

            fb_model = _BatchModel(fail_batch=True)
            fb_cfg = EvaluationConfig(
                output_root=tmp_dir / "out_fb",
                batch_size=2,
                fallback_on_batch_error=True,
                empty_cache_each_step=False,
                show_progress=False,
            )
            fb_summary = evaluate_model(fb_model, pairs, fb_cfg)
            self.assertEqual(fb_model.batch_calls, [2])
            self.assertEqual(fb_model.single_calls, ["ink__low__1", "ink__high__2", "dust__low__3"])
            self.assertEqual(fb_summary["overall"]["n_success"], 2)
            self.assertEqual(fb_summary["overall"]["n_errors"], 1)

    @patch("src.runner.compute_metrics", side_effect=_fake_compute_metrics)
    def test_evaluate_model_halves_large_batch_before_single_fallback(self, _mock_metrics) -> None:
        class _HalvingModel(BaseOCRModel):
            slug = "halve_stub"
            model_id = "local/halve-stub"
            category = "VLM"
            precision = "bfloat16"

            def __init__(self) -> None:
                super().__init__()
                self.batch_calls: list[int] = []
                self.single_calls: list[str] = []

            def load(self) -> None:
                pass

            def predict(self, image_path: str | Path) -> PredictionResult:
                self.single_calls.append(Path(image_path).stem)
                return PredictionResult(text="hello world", generated_tokens=2)

            def predict_batch(self, image_paths):
                self.batch_calls.append(len(image_paths))
                if len(image_paths) >= 4:
                    raise RuntimeError("CUDA out of memory")
                return [
                    PredictionResult(text="hello world", generated_tokens=2)
                    for _ in image_paths
                ]

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            data_dir = tmp_dir / "data"
            pairs = [
                _create_mock_pair(data_dir, "text", f"ink__low__{i}", "hello world")
                for i in range(4)
            ]
            model = _HalvingModel()
            cfg = EvaluationConfig(
                output_root=tmp_dir / "out_halve",
                batch_size=4,
                fallback_on_batch_error=True,
                empty_cache_each_step=False,
                show_progress=False,
            )
            summary = evaluate_model(model, pairs, cfg)
            self.assertEqual(model.batch_calls, [4, 2, 2])
            self.assertEqual(model.single_calls, [])
            self.assertEqual(summary["overall"]["n_success"], 4)


if __name__ == "__main__":
    unittest.main(verbosity=2)
