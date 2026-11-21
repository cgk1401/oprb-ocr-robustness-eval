"""Unit tests for BaseOCRModel interface and OCR reading-order sorting helpers."""

from __future__ import annotations

import unittest
from pathlib import Path

from models.base import (
    BaseOCRModel,
    PredictionResult,
    TextBox,
    configure_left_padding,
    extract_vlm_batch_predictions,
    join_ocr_boxes,
    normalize_bbox,
    sort_boxes_reading_order,
)


class _DummyModel(BaseOCRModel):
    slug = "dummy"
    model_id = "org/dummy-ocr"
    category = "OCR"
    precision = "fp32"

    def load(self) -> None:
        self.loaded_flag = True

    def predict(self, image_path: str | Path) -> PredictionResult:
        return PredictionResult(text=Path(image_path).stem)


class BaseModelTests(unittest.TestCase):
    """Verify bbox normalization, line-clustered reading order, and lifecycle methods."""

    def test_normalize_bbox_rect_and_polygon(self) -> None:
        self.assertEqual(normalize_bbox([10, 20, 50, 40]), (10.0, 20.0, 50.0, 40.0))
        self.assertEqual(normalize_bbox([50, 40, 10, 20]), (10.0, 20.0, 50.0, 40.0))
        poly = [[12, 18], [60, 20], [58, 42], [10, 40]]
        self.assertEqual(normalize_bbox(poly), (10.0, 18.0, 60.0, 42.0))
        with self.assertRaises(ValueError):
            normalize_bbox([1, 2])

    def test_reading_order_handles_vertical_jitter_within_same_line(self) -> None:
        # "world" sits slightly higher (y_min=8) than "Hello" (y_min=11) on line 1,
        # while "Next" and "line" sit cleanly below on line 2.
        boxes = [
            TextBox(120, 42, 180, 62, "line"),
            TextBox(90, 8, 160, 28, "world"),
            TextBox(10, 11, 80, 31, "Hello"),
            TextBox(15, 40, 95, 60, "Next"),
            TextBox(0, 0, 10, 10, "   "),
        ]
        ordered = sort_boxes_reading_order(boxes)
        self.assertEqual([b.text for b in ordered], ["Hello", "world", "Next", "line"])
        self.assertEqual(join_ocr_boxes(boxes), "Hello world Next line")

    def test_base_model_lifecycle_and_info(self) -> None:
        model = _DummyModel()
        self.assertFalse(model.is_loaded)
        model.ensure_loaded()
        self.assertTrue(model.is_loaded)
        self.assertTrue(model.loaded_flag)

        pred = model.predict("sample_doc.jpg")
        self.assertEqual(pred.text, "sample_doc")
        self.assertFalse(pred.possibly_truncated)
        self.assertEqual(model.get_model_info()["slug"], "dummy")

        model.unload()
        self.assertFalse(model.is_loaded)

    def test_configure_left_padding_and_batch_eos_trimming(self) -> None:
        import types

        tokenizer = types.SimpleNamespace(
            padding_side="right",
            pad_token=None,
            pad_token_id=None,
            eos_token="<eos>",
            eos_token_id=99,
        )
        processor = types.SimpleNamespace(tokenizer=tokenizer)
        model = types.SimpleNamespace(config=types.SimpleNamespace(pad_token_id=None))

        pad_id = configure_left_padding(processor, model)
        self.assertEqual(pad_id, 99)
        self.assertEqual(tokenizer.padding_side, "left")
        self.assertEqual(tokenizer.pad_token, "<eos>")
        self.assertEqual(model.config.pad_token_id, 99)

        class _BatchRow:
            def __init__(self, data):
                self._data = data

            def __getitem__(self, s):
                return _BatchRow(self._data[s])

            def tolist(self):
                return list(self._data)

        class _BatchTensor:
            def __init__(self, rows):
                self._rows = rows
                self.shape = (len(rows), len(rows[0]))

            def __getitem__(self, idx):
                row_idx, col_slice = idx
                return _BatchRow(self._rows[row_idx][col_slice])

        class _Decoder:
            def __init__(self):
                self.decoded_slices = None

            def batch_decode(self, slices, skip_special_tokens=True, clean_up_tokenization_spaces=False):
                self.decoded_slices = [s.tolist() for s in slices]
                return ["short page", "truncated page"]

        # Prompt length = 2. Row 0 finishes at EOS=99 (3 new tokens), padded to 5.
        # Row 1 hits max_new_tokens=5 with no EOS.
        out = _BatchTensor([
            [1, 2, 10, 11, 99, 99, 99],
            [1, 2, 20, 21, 22, 23, 24],
        ])
        dec = _Decoder()
        preds = extract_vlm_batch_predictions(
            dec,
            out,
            prompt_len=2,
            max_new_tokens=5,
            eos_token_ids={99},
            pad_token_id=99,
        )
        self.assertEqual(dec.decoded_slices, [[10, 11, 99], [20, 21, 22, 23, 24]])
        self.assertEqual(preds[0].generated_tokens, 3)
        self.assertFalse(preds[0].possibly_truncated)
        self.assertEqual(preds[1].generated_tokens, 5)
        self.assertTrue(preds[1].possibly_truncated)


if __name__ == "__main__":
    unittest.main(verbosity=2)
