"""Unit tests for DocTRModel using mocked torch and doctr modules."""

from __future__ import annotations

import sys
import types
import unittest
from contextlib import nullcontext
from pathlib import Path

from models.ocr_doctr import DocTRModel


class _FakeWord:
    def __init__(self, value: str, geometry, confidence: float = 0.99) -> None:
        self.value = value
        self.geometry = geometry
        self.confidence = confidence


class _FakeLine:
    def __init__(self, words) -> None:
        self.words = words


class _FakeBlock:
    def __init__(self, lines) -> None:
        self.lines = lines


class _FakePage:
    def __init__(self, dimensions: tuple[int, int], blocks) -> None:
        self.dimensions = dimensions
        self.blocks = blocks


class _FakeParam:
    def __init__(self, n: int) -> None:
        self._n = n

    def numel(self) -> int:
        return self._n


class _FakePredictor:
    def __init__(self, result) -> None:
        self._result = result
        self.last_doc = None
        self.det_predictor = types.SimpleNamespace(
            model=types.SimpleNamespace(parameters=lambda: [_FakeParam(25_000_000)])
        )
        self.reco_predictor = types.SimpleNamespace(
            model=types.SimpleNamespace(parameters=lambda: [_FakeParam(15_000_000)])
        )

    def __call__(self, doc):
        self.last_doc = doc
        return self._result


class DocTRTests(unittest.TestCase):
    """Verify docTR normalized-to-pixel scaling, confidence filtering, reading order, and metadata."""

    def _install_fake_deps(self):
        fake_torch = types.ModuleType("torch")
        fake_torch.inference_mode = lambda: nullcontext()
        fake_torch.cuda = types.SimpleNamespace(
            is_available=lambda: False,
            empty_cache=lambda: None,
        )

        fake_doctr = types.ModuleType("doctr")
        fake_doctr_io = types.ModuleType("doctr.io")
        fake_doctr_io.DocumentFile = types.SimpleNamespace(
            from_images=lambda paths: list(paths)
        )
        fake_doctr.io = fake_doctr_io

        self._orig_modules = {
            k: sys.modules.get(k) for k in ("torch", "doctr", "doctr.io")
        }
        sys.modules["torch"] = fake_torch
        sys.modules["doctr"] = fake_doctr
        sys.modules["doctr.io"] = fake_doctr_io

    def _restore_deps(self):
        for k, orig in self._orig_modules.items():
            if orig is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = orig

    def test_predict_scales_coordinates_filters_confidence_and_sorts(self) -> None:
        self._install_fake_deps()
        try:
            # Image height=1000, width=800. Words deliberately out of order.
            # Line 1 around y=0.05..0.08 (50..80 px), Line 2 around y=0.20..0.23 (200..230 px).
            words = [
                _FakeWord("world", ((0.20, 0.052), (0.35, 0.082)), confidence=0.95),
                _FakeWord("Next", ((0.05, 0.200), (0.15, 0.230)), confidence=0.90),
                _FakeWord("noise", ((0.40, 0.200), (0.50, 0.230)), confidence=0.10),
                _FakeWord("Hello", ((0.05, 0.050), (0.18, 0.080)), confidence=0.98),
            ]
            fake_result = types.SimpleNamespace(
                pages=[_FakePage((1000, 800), [_FakeBlock([_FakeLine(words)])])]
            )

            wrapper = DocTRModel(min_confidence=0.3)
            wrapper._predictor = _FakePredictor(fake_result)
            wrapper._is_loaded = True

            pred = wrapper.predict(Path("doc.jpg"))
            self.assertEqual(pred.text, "Hello world Next")
            self.assertIsNone(pred.generated_tokens)
            self.assertFalse(pred.possibly_truncated)
            self.assertEqual(pred.extra["num_boxes"], 3)
            self.assertEqual(wrapper._predictor.last_doc, ["doc.jpg"])

            info = wrapper.get_model_info()
            self.assertEqual(info["slug"], "doctr")
            self.assertEqual(info["model_id"], "doctr:db_resnet50+crnn_vgg16_bn")
            self.assertEqual(info["num_parameters"], 40_000_000)

            wrapper.unload()
            self.assertFalse(wrapper.is_loaded)
            self.assertIsNone(wrapper._predictor)

            # Verify multi-page batch inference uses one DocumentFile.from_images call.
            two_pages_result = types.SimpleNamespace(
                pages=[
                    _FakePage((1000, 800), [_FakeBlock([_FakeLine([words[3]])])]),
                    _FakePage((1000, 800), [_FakeBlock([_FakeLine([words[0]])])]),
                ]
            )
            wrapper._predictor = _FakePredictor(two_pages_result)
            wrapper._is_loaded = True
            batch_preds = wrapper.predict_batch([Path("p1.jpg"), Path("p2.jpg")])
            self.assertEqual(wrapper._predictor.last_doc, ["p1.jpg", "p2.jpg"])
            self.assertEqual([p.text for p in batch_preds], ["Hello", "world"])
        finally:
            self._restore_deps()


if __name__ == "__main__":
    unittest.main(verbosity=2)
