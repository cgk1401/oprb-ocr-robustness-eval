"""Unit tests for `scripts/find_qualitative_cases.py`."""

from __future__ import annotations

import csv
import json
import tempfile
import unittest
from pathlib import Path

from scripts.find_qualitative_cases import (
    find_qualitative_cases,
    is_repetitive_tail,
    parse_args,
)


def _write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _add_model(
    results_dir: Path,
    slug: str,
    group: str,
    rows: list[dict[str, object]],
) -> None:
    mdir = results_dir / slug
    mdir.mkdir(parents=True, exist_ok=True)
    cfg = {
        "model_info": {"slug": slug, "category": group},
        "metrics": {"n_success": len(rows)},
    }
    (mdir / "run_config.json").write_text(json.dumps(cfg), encoding="utf-8")

    fieldnames = [
        "category",
        "sample_id",
        "occlusion_type",
        "occlusion_density",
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
    ]
    _write_csv(mdir / "per_image_results.csv", fieldnames, rows)


class FindQualitativeCasesTests(unittest.TestCase):
    """Verify repetition detection, CLI flags, and 4-archetype selection."""

    def test_is_repetitive_tail(self) -> None:
        self.assertFalse(is_repetitive_tail(""))
        self.assertFalse(
            is_repetitive_tail(
                "This is a normal academic sentence discussing information theory and convex optimization."
            )
        )
        self.assertTrue(is_repetitive_tail("Header text\n" + ("0" * 50)))
        self.assertTrue(is_repetitive_tail("Body " + ("\nL" * 40)))
        self.assertTrue(is_repetitive_tail("Start " + ("from theirs. Yet " * 20)))

    def test_parse_args_defaults_and_custom(self) -> None:
        defaults = parse_args([])
        self.assertEqual(defaults.results_dir, Path("results"))
        self.assertIsNone(defaults.output_dir)
        self.assertEqual(defaults.top_k, 3)
        self.assertEqual(defaults.excerpt_chars, 320)

        custom = parse_args(
            ["--results-dir", "res", "--output-dir", "out", "--models", "doctr", "--top-k", "2", "--excerpt-chars", "150"]
        )
        self.assertEqual(custom.results_dir, Path("res"))
        self.assertEqual(custom.output_dir, Path("out"))
        self.assertEqual(custom.models, ["doctr"])
        self.assertEqual(custom.top_k, 2)
        self.assertEqual(custom.excerpt_chars, 150)

    def test_find_qualitative_cases_selects_all_four_archetypes(self) -> None:
        normal_gt = " ".join(["word"] * 220)
        figure_gt = "Figure 1: Schematic diagram showing sensor layout. ##LTFigure## ##LTLine##"
        rep_pred = "Beginning of page " + ("\\left| " * 60)
        long_diagram_pred = " ".join(["axis"] * 90)

        models_rows: dict[str, list[dict[str, object]]] = {
            "qwen25_vl_3b": [],
            "internvl3_1b": [],
            "got_ocr2": [],
            "doctr": [],
            "easyocr": [],
        }

        def _row(
            cat: str,
            sid: str,
            occ: str,
            dens: str,
            gt: str,
            gt_w: int,
            pred: str,
            pred_w: int,
            cer: float,
            wer: float,
            f1: float,
            trunc: bool = False,
            gen_tok: int | None = 300,
        ) -> dict[str, object]:
            return {
                "category": cat,
                "sample_id": sid,
                "occlusion_type": occ,
                "occlusion_density": dens,
                "status": "ok",
                "prediction": pred,
                "ground_truth": gt,
                "latency_sec": 0.5,
                "generated_tokens": "" if gen_tok is None else gen_tok,
                "possibly_truncated": trunc,
                "cer": cer,
                "wer": wer,
                "token_precision": f1,
                "token_recall": f1,
                "token_f1": f1,
                "gt_words": gt_w,
                "pred_words": pred_w,
            }

        # Sample A: strong_success
        for slug, f1, wer in (
            ("qwen25_vl_3b", 0.94, 0.08),
            ("doctr", 0.90, 0.16),
            ("internvl3_1b", 0.85, 0.22),
            ("got_ocr2", 0.82, 0.25),
            ("easyocr", 0.55, 0.58),
        ):
            models_rows[slug].append(
                _row("text", "case_success", "Through_Stamp", "unknown", normal_gt, 220, "Clean OCR text", 215, wer * 0.6, wer, f1)
            )

        # Sample B: vlm_vs_ocr_reading_order
        for slug, f1, wer in (
            ("qwen25_vl_3b", 0.91, 0.11),
            ("doctr", 0.88, 0.64),
            ("internvl3_1b", 0.78, 0.30),
            ("got_ocr2", 0.75, 0.35),
            ("easyocr", 0.45, 0.75),
        ):
            models_rows[slug].append(
                _row("text", "case_order", "Black_Ink", "0p5pct", normal_gt, 220, "Reordered columns text", 218, wer * 0.7, wer, f1)
            )

        # Sample C: vlm_repetition_degeneration
        for slug, pred, wer, f1, trunc, gen_tok in (
            ("qwen25_vl_3b", "Clean Qwen output", 0.15, 0.89, False, 410),
            ("doctr", "Clean docTR output", 0.22, 0.86, False, None),
            ("internvl3_1b", rep_pred, 1.95, 0.18, True, 2048),
            ("got_ocr2", rep_pred, 2.30, 0.14, True, 2048),
            ("easyocr", "Noisy EasyOCR output", 0.72, 0.40, False, None),
        ):
            models_rows[slug].append(
                _row("text", "case_loop", "White_Burnt", "1p0pct", normal_gt, 220, pred, 400 if trunc else 210, wer * 0.8, wer, f1, trunc=trunc, gen_tok=gen_tok)
            )

        # Sample D: nontext_docbank_mismatch
        for slug, cer, wer, f1 in (
            ("qwen25_vl_3b", 6.5, 7.2, 0.25),
            ("doctr", 8.1, 8.9, 0.22),
            ("internvl3_1b", 5.2, 6.0, 0.20),
            ("got_ocr2", 4.8, 5.5, 0.18),
            ("easyocr", 2.5, 3.1, 0.12),
        ):
            models_rows[slug].append(
                _row("nontext", "case_nontext", "Through_Dust", "1p0pct", figure_gt, 12, long_diagram_pred, 90, cer, wer, f1)
            )

        with tempfile.TemporaryDirectory() as tmp:
            results_dir = Path(tmp) / "results"
            for slug, rows in models_rows.items():
                group = "OCR" if slug in {"doctr", "easyocr"} else "VLM"
                _add_model(results_dir, slug, group, rows)

            payload = find_qualitative_cases(results_dir=results_dir, top_k=2, excerpt_chars=120)
            by_arch = {g["archetype"]: g for g in payload["cases"]}

            self.assertEqual(by_arch["strong_success"]["candidates"][0]["sample_id"], "case_success")
            self.assertEqual(by_arch["vlm_vs_ocr_reading_order"]["candidates"][0]["sample_id"], "case_order")
            self.assertEqual(by_arch["vlm_repetition_degeneration"]["candidates"][0]["sample_id"], "case_loop")
            self.assertEqual(by_arch["nontext_docbank_mismatch"]["candidates"][0]["sample_id"], "case_nontext")

            comp_dir = results_dir / "comparison"
            self.assertTrue((comp_dir / "qualitative_cases.json").is_file())
            md_text = (comp_dir / "qualitative_cases.md").read_text(encoding="utf-8")
            self.assertIn("case_success", md_text)
            self.assertIn("case_loop", md_text)
            self.assertIn("*Tail:*", md_text)


if __name__ == "__main__":
    unittest.main(verbosity=2)
