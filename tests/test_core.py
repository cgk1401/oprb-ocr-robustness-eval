"""Unit tests for core dataset parsing and evaluation metrics."""

from __future__ import annotations

import importlib.util
import io
import tarfile
import tempfile
import unittest
from pathlib import Path

from src.dataset import (
    collect_test_pairs,
    extract_flat,
    parse_occlusion_metadata,
    read_gt_tokens,
    read_gt_transcript,
)
from src.metrics import bag_of_words_prf, clean_text, compute_metrics

HAS_JIWER = importlib.util.find_spec("jiwer") is not None


class DatasetTests(unittest.TestCase):
    """Verify OPRB filename parsing, flat archive extraction, pairing, and GT loading."""

    def test_parse_occlusion_metadata(self) -> None:
        self.assertEqual(
            parse_occlusion_metadata("scribble__dense__doc_001"),
            {"occlusion_type": "scribble", "occlusion_density": "dense"},
        )
        self.assertEqual(
            parse_occlusion_metadata("Black_Ink__0p5pct__1.tar_1401.0001.gz_paper_0"),
            {"occlusion_type": "Black_Ink", "occlusion_density": "0p5pct"},
        )
        self.assertEqual(
            parse_occlusion_metadata("Sim__11.tar_1701.04874.gz_Cu_NaFeAs_Jan2017_6_ori"),
            {"occlusion_type": "Sim", "occlusion_density": "unknown"},
        )
        self.assertEqual(
            parse_occlusion_metadata("Through_Stamp__110.tar_1705.08515.gz__plateau_arxiv_9_ori"),
            {"occlusion_type": "Through_Stamp", "occlusion_density": "unknown"},
        )
        self.assertEqual(
            parse_occlusion_metadata("stamp_only"),
            {"occlusion_type": "stamp_only", "occlusion_density": "unknown"},
        )

    def test_extract_flat_ignores_nested_paths_and_wrong_suffixes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            archive_path = tmp_dir / "sample.tar.gz"
            dest_dir = tmp_dir / "out"

            with tarfile.open(archive_path, "w:gz") as tar:
                for name, payload in (
                    ("nested/dir/ink__low__001.jpg", b"jpg-bytes"),
                    ("../../evil/path/stamp__high__002.jpg", b"jpg-bytes-2"),
                    ("nested/dir/ignored.png", b"png-bytes"),
                ):
                    info = tarfile.TarInfo(name=name)
                    info.size = len(payload)
                    tar.addfile(info, io.BytesIO(payload))

            count = extract_flat(archive_path, dest_dir, ".jpg", show_progress=False)
            self.assertEqual(count, 2)
            self.assertEqual(
                sorted(p.name for p in dest_dir.iterdir()),
                ["ink__low__001.jpg", "stamp__high__002.jpg"],
            )

    def test_read_gt_and_collect_pairs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for cat, stems in (
                ("text", ["ink__low__1", "dust__high__2", "stamp__med__3"]),
                ("nontext", ["blob__low__4"]),
            ):
                (root / cat / "img").mkdir(parents=True)
                (root / cat / "gt").mkdir(parents=True)
                for stem in stems:
                    (root / cat / "img" / f"{stem}.jpg").write_bytes(b"img")
                    gt_lines = [
                        "Hello\t233\t164\t248\t180\t0\t0\t0\tNimbusRomNo9L-Regu\tparagraph",
                        "world!\t252\t164\t274\t180\t0\t0\t0\tNimbusRomNo9L-Regu\tparagraph",
                        "malformed_line_with_too_few_cols",
                        "   \t0\t0\t1\t1\t0\t0\t0\tTimes\tparagraph",
                    ]
                    (root / cat / "gt" / f"{stem}.txt").write_text(
                        "\n".join(gt_lines), encoding="utf-8"
                    )

            gt_sample = root / "text" / "gt" / "ink__low__1.txt"
            self.assertEqual(read_gt_tokens(gt_sample), ["Hello", "world!"])
            self.assertEqual(read_gt_transcript(gt_sample), "Hello world!")

            pairs = collect_test_pairs(
                categories=("text", "nontext"),
                data_root=root,
                max_samples_per_category=2,
                random_seed=42,
            )
            self.assertEqual(len(pairs), 3)
            self.assertEqual(sum(p["category"] == "text" for p in pairs), 2)
            self.assertEqual(sum(p["category"] == "nontext" for p in pairs), 1)


class MetricsTests(unittest.TestCase):
    """Verify text normalization and token overlap calculations."""

    def test_clean_text_nfkc_whitespace_and_case(self) -> None:
        self.assertEqual(clean_text("  ﬁle\t\nName  123 "), "file name 123")
        self.assertEqual(clean_text("  Hello   World ", normalize_case=False), "Hello World")
        self.assertEqual(clean_text(None), "")

    def test_bag_of_words_prf(self) -> None:
        p, r, f1 = bag_of_words_prf("the cat sat on the mat", "the cat sat")
        self.assertAlmostEqual(p, 1.0)
        self.assertAlmostEqual(r, 0.5)
        self.assertAlmostEqual(f1, 2 / 3)

        self.assertEqual(bag_of_words_prf("the cat", ""), (0.0, 0.0, 0.0))

    @unittest.skipUnless(HAS_JIWER, "jiwer not installed in local environment")
    def test_compute_metrics_matches_reference(self) -> None:
        res = compute_metrics("The cat sat", "The cat")
        self.assertAlmostEqual(res["wer"], 1 / 3)
        self.assertEqual(res["gt_words"], 3)
        self.assertEqual(res["pred_words"], 2)

        empty_pred = compute_metrics("The cat sat", "")
        self.assertAlmostEqual(empty_pred["wer"], 1.0)
        self.assertAlmostEqual(empty_pred["token_f1"], 0.0)

        with self.assertRaises(ValueError):
            compute_metrics("   ", "anything")


if __name__ == "__main__":
    unittest.main(verbosity=2)
