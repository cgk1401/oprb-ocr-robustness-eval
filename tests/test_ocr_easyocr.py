"""Unit tests for EasyOCRModel using mocked torch and easyocr Reader objects."""

from __future__ import annotations

import sys
import types
import unittest
from contextlib import nullcontext
from pathlib import Path

from models.ocr_easyocr import EasyOCRModel


class _FakeParam:
    def __init__(self, n: int) -> None:
        self._n = n

    def numel(self) -> int:
        return self._n


class _FakeReader:
    def __init__(self, detections) -> None:
        self._detections = detections
        self.last_call = None
        self.detector = types.SimpleNamespace(parameters=lambda: [_FakeParam(20_000_000)])
        self.recognizer = types.SimpleNamespace(parameters=lambda: [_FakeParam(8_000_000)])

    def readtext(
        self,
        image_path: str,
        detail: int = 1,
        paragraph: bool = False,
        batch_size: int = 1,
    ):
        self.last_call = {
            "image_path": image_path,
            "detail": detail,
            "paragraph": paragraph,
            "batch_size": batch_size,
        }
        return self._detections


class EasyOCRTests(unittest.TestCase):
    """Verify EasyOCR polygon parsing, confidence filtering, reading order, and metadata."""

    def _install_fake_torch(self):
        fake_torch = types.ModuleType("torch")
        fake_torch.no_grad = lambda: nullcontext()
        fake_torch.cuda = types.SimpleNamespace(
            is_available=lambda: False,
            empty_cache=lambda: None,
        )
        self._orig_torch = sys.modules.get("torch")
        sys.modules["torch"] = fake_torch

    def _restore_torch(self):
        if self._orig_torch is None:
            sys.modules.pop("torch", None)
        else:
            sys.modules["torch"] = self._orig_torch

    def test_predict_filters_confidence_sorts_boxes_and_counts_params(self) -> None:
        self._install_fake_torch()
        try:
            detections = [
                ([[120, 42], [180, 42], [180, 62], [120, 62]], "line", 0.91),
                ([[90, 8], [160, 8], [160, 28], [90, 28]], "world", 0.88),
                ([[200, 40], [260, 40], [260, 60], [200, 60]], "junk", 0.15),
                ([[10, 10], [80, 10], [80, 30], [10, 30]], "Hello", 0.99),
                ([[15, 40], [95, 40], [95, 60], [15, 60]], "Next", 0.93),
            ]
            wrapper = EasyOCRModel(min_confidence=0.3)
            wrapper._reader = _FakeReader(detections)
            wrapper._is_loaded = True

            pred = wrapper.predict(Path("sample.jpg"))
            self.assertEqual(pred.text, "Hello world Next line")
            self.assertIsNone(pred.generated_tokens)
            self.assertFalse(pred.possibly_truncated)
            self.assertEqual(pred.extra["num_boxes"], 4)
            self.assertEqual(wrapper._reader.last_call["detail"], 1)
            self.assertFalse(wrapper._reader.last_call["paragraph"])
            self.assertEqual(wrapper._reader.last_call["batch_size"], 64)

            info = wrapper.get_model_info()
            self.assertEqual(info["slug"], "easyocr")
            self.assertEqual(info["languages"], ["en"])
            self.assertEqual(info["num_parameters"], 28_000_000)

            wrapper.unload()
            self.assertFalse(wrapper.is_loaded)
            self.assertIsNone(wrapper._reader)
        finally:
            self._restore_torch()


if __name__ == "__main__":
    unittest.main(verbosity=2)
