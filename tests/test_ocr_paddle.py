"""Unit tests for PaddleOCRModel covering both 3.x and 2.x output formats."""

from __future__ import annotations

import sys
import types
import unittest
from pathlib import Path

from models.ocr_paddle import PaddleOCRModel


class _FakePaddleV3:
    def __init__(self, payload) -> None:
        self._payload = payload
        self.last_input = None

    def predict(self, image_path: str):
        self.last_input = image_path
        return self._payload


class _FakePaddleV2:
    def __init__(self, payload) -> None:
        self._payload = payload
        self.last_call = None

    def ocr(self, image_path: str, cls: bool = False):
        self.last_call = (image_path, cls)
        return self._payload


class PaddleOCRTests(unittest.TestCase):
    """Verify PaddleOCR v3/v2 loading, result parsing, confidence filtering, and reading order."""

    def test_v3_predict_parses_rec_polys_and_sorts_boxes(self) -> None:
        payload = [
            {
                "res": {
                    "dt_polys": [
                        [[120, 42], [180, 42], [180, 62], [120, 62]],
                        [[90, 8], [160, 8], [160, 28], [90, 28]],
                        [[200, 40], [260, 40], [260, 60], [200, 60]],
                        [[10, 10], [80, 10], [80, 30], [10, 30]],
                        [[15, 40], [95, 40], [95, 60], [15, 60]],
                    ],
                    "rec_texts": ["line", "world", "low_conf", "Hello", "Next"],
                    "rec_scores": [0.95, 0.90, 0.20, 0.99, 0.92],
                }
            }
        ]
        wrapper = PaddleOCRModel(ocr_version="PP-OCRv5", min_confidence=0.3)
        wrapper._ocr = _FakePaddleV3(payload)
        wrapper._api_version = "3.x"
        wrapper._is_loaded = True

        pred = wrapper.predict(Path("doc.jpg"))
        self.assertEqual(pred.text, "Hello world Next line")
        self.assertIsNone(pred.generated_tokens)
        self.assertFalse(pred.possibly_truncated)
        self.assertEqual(pred.extra["num_boxes"], 4)
        self.assertEqual(wrapper._ocr.last_input, "doc.jpg")

        info = wrapper.get_model_info()
        self.assertEqual(info["slug"], "paddleocr")
        self.assertEqual(info["paddleocr_api"], "3.x")

        # Verify v3 predict_batch forwards list of image paths in one call.
        batch_payload = [payload[0], payload[0]]
        wrapper._ocr = _FakePaddleV3(batch_payload)
        batch_preds = wrapper.predict_batch([Path("p1.jpg"), Path("p2.jpg")])
        self.assertEqual(wrapper._ocr.last_input, ["p1.jpg", "p2.jpg"])
        self.assertEqual([p.text for p in batch_preds], ["Hello world Next line", "Hello world Next line"])

    def test_v2_predict_parses_nested_list_format(self) -> None:
        payload = [
            [
                ([[90, 10], [150, 10], [150, 30], [90, 30]], ("world", 0.91)),
                ([[10, 12], [80, 12], [80, 32], [10, 32]], ("Hello", 0.98)),
            ]
        ]
        wrapper = PaddleOCRModel(ocr_version="PP-OCRv4")
        wrapper._ocr = _FakePaddleV2(payload)
        wrapper._api_version = "2.x"
        wrapper._is_loaded = True

        pred = wrapper.predict("page.jpg")
        self.assertEqual(pred.text, "Hello world")
        self.assertEqual(wrapper._ocr.last_call, ("page.jpg", False))

    def test_load_detects_v3_signature(self) -> None:
        captured = {}

        class _FakePaddleOCRClass:
            def __init__(
                self,
                lang="en",
                ocr_version=None,
                use_doc_orientation_classify=False,
                use_doc_unwarping=False,
                use_textline_orientation=False,
            ):
                captured.update(
                    {
                        "lang": lang,
                        "ocr_version": ocr_version,
                        "use_textline_orientation": use_textline_orientation,
                    }
                )

            def predict(self, path):
                return []

        fake_mod = types.ModuleType("paddleocr")
        fake_mod.PaddleOCR = _FakePaddleOCRClass
        orig = sys.modules.get("paddleocr")
        sys.modules["paddleocr"] = fake_mod
        try:
            wrapper = PaddleOCRModel(lang="en")
            wrapper.load()
            self.assertEqual(wrapper._api_version, "3.x")
            self.assertEqual(wrapper.ocr_version, "PP-OCRv5")
            self.assertEqual(captured["ocr_version"], "PP-OCRv5")
            self.assertFalse(captured["use_textline_orientation"])
        finally:
            if orig is None:
                sys.modules.pop("paddleocr", None)
            else:
                sys.modules["paddleocr"] = orig


if __name__ == "__main__":
    unittest.main(verbosity=2)
