"""Unit tests for GotOCR2Model using mocked torch/PIL/processor dependencies."""

from __future__ import annotations

import sys
import types
import unittest
from contextlib import nullcontext
from pathlib import Path

from models.vlm_got_ocr2 import GotOCR2Model


class _FakeFlatTensor:
    def __init__(self, data: list[int]) -> None:
        self._data = data

    def numel(self) -> int:
        return len(self._data)


class _FakeTensor:
    def __init__(self, data: list[list[int]]) -> None:
        self._data = data
        self.shape = (len(data), len(data[0]) if data else 0)

    def __getitem__(self, item):
        row_idx, col_slice = item
        return _FakeFlatTensor(self._data[row_idx][col_slice])


class _FakeInputs(dict):
    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.moved_to = None

    def to(self, device, dtype=None):
        self.moved_to = (device, dtype)
        return self


class _FakeProcessor:
    def __init__(self) -> None:
        self.tokenizer = types.SimpleNamespace(
            padding_side="right",
            pad_token=None,
            pad_token_id=None,
            eos_token="<|endoftext|>",
            eos_token_id=151643,
            unk_token_id=0,
            convert_tokens_to_ids=lambda tok: 151645 if tok == "<|im_end|>" else 0,
        )
        self.last_call = None
        self.last_inputs = None

    def __call__(self, images, return_tensors="pt", format=False, padding=False):
        batch = len(images) if isinstance(images, list) else 1
        self.last_call = {
            "images": images,
            "return_tensors": return_tensors,
            "format": format,
            "padding": padding,
        }
        self.last_inputs = _FakeInputs({"input_ids": _FakeTensor([[11, 22]] * batch)})
        return self.last_inputs

    def decode(self, tokens, skip_special_tokens=True, clean_up_tokenization_spaces=False):
        return "  GOT plain OCR text  "

    def batch_decode(self, tokens_list, skip_special_tokens=True, clean_up_tokenization_spaces=False):
        return [f"got_{i}" for i in range(len(tokens_list))]


class _FakeModel:
    device = "cuda:0"

    def __init__(self, generated_len: int, rows: list[list[int]] | None = None) -> None:
        self.generated_len = generated_len
        self.rows = rows
        self.last_kwargs = None

    def generate(self, **kwargs):
        self.last_kwargs = kwargs
        if self.rows is not None:
            return _FakeTensor(self.rows)
        batch = len(kwargs["input_ids"]._data)
        return _FakeTensor([[11, 22] + list(range(self.generated_len)) for _ in range(batch)])

    def parameters(self):
        class _Param:
            def __init__(self, n: int) -> None:
                self._n = n

            def numel(self) -> int:
                return self._n

        return [_Param(580_000_000)]


class GotOCR2Tests(unittest.TestCase):
    """Verify GotOCR2Model plain-text formatting, stop_strings, slicing, and lifecycle."""

    def _install_fake_deps(self):
        fake_torch = types.ModuleType("torch")
        fake_torch.inference_mode = lambda: nullcontext()
        fake_torch.cuda = types.SimpleNamespace(
            is_available=lambda: False,
            empty_cache=lambda: None,
        )

        class _FakeImageObj:
            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def convert(self, mode):
                return f"RGB_IMAGE({mode})"

        fake_pil_image = types.ModuleType("PIL.Image")
        fake_pil_image.open = lambda _path: _FakeImageObj()
        fake_pil = types.ModuleType("PIL")
        fake_pil.Image = fake_pil_image

        self._orig_modules = {k: sys.modules.get(k) for k in ("torch", "PIL", "PIL.Image")}
        sys.modules["torch"] = fake_torch
        sys.modules["PIL"] = fake_pil
        sys.modules["PIL.Image"] = fake_pil_image

    def _restore_deps(self):
        for k, orig in self._orig_modules.items():
            if orig is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = orig

    def test_predict_passes_format_stop_string_and_truncation(self) -> None:
        self._install_fake_deps()
        try:
            wrapper = GotOCR2Model(formatted=False, max_new_tokens=4)
            wrapper._processor = _FakeProcessor()
            wrapper._model = _FakeModel(generated_len=4)
            wrapper._dtype = "bf16"
            wrapper._is_loaded = True

            res = wrapper.predict(Path("page.jpg"))
            self.assertEqual(res.text, "got_0")
            self.assertEqual(res.generated_tokens, 4)
            self.assertTrue(res.possibly_truncated)
            self.assertFalse(wrapper._processor.last_call["format"])
            self.assertEqual(wrapper._processor.last_inputs.moved_to, ("cuda:0", "bf16"))
            self.assertEqual(wrapper._model.last_kwargs["stop_strings"], "<|im_end|>")
            self.assertIs(wrapper._model.last_kwargs["tokenizer"], wrapper._processor.tokenizer)
            self.assertEqual(wrapper._processor.tokenizer.padding_side, "left")
            self.assertFalse(wrapper._model.last_kwargs["do_sample"])

            batch_res = wrapper.predict_batch([Path("p1.jpg"), Path("p2.jpg")])
            self.assertTrue(wrapper._processor.last_call["padding"])
            self.assertEqual([r.text for r in batch_res], ["got_0", "got_1"])
            self.assertEqual(wrapper._model.last_kwargs["eos_token_id"], [151643, 151645])
            self.assertEqual(wrapper._model.last_kwargs["pad_token_id"], 151643)

            # Row 0 terminates early at <|im_end|> (151645) followed by pad 151643; Row 1 hits max_new_tokens=4.
            wrapper._model = _FakeModel(
                generated_len=4,
                rows=[
                    [11, 22, 7, 151645, 151643, 151643],
                    [11, 22, 7, 8, 9, 10],
                ],
            )
            mixed = wrapper.predict_batch([Path("short.jpg"), Path("long.jpg")])
            self.assertEqual(mixed[0].generated_tokens, 2)
            self.assertFalse(mixed[0].possibly_truncated)
            self.assertEqual(mixed[1].generated_tokens, 4)
            self.assertTrue(mixed[1].possibly_truncated)

            info = wrapper.get_model_info()
            self.assertEqual(info["slug"], "got_ocr2")
            self.assertFalse(info["formatted"])
            self.assertEqual(info["num_parameters"], 580_000_000)

            wrapper.unload()
            self.assertFalse(wrapper.is_loaded)
            self.assertIsNone(wrapper._model)
            self.assertIsNone(wrapper._processor)
        finally:
            self._restore_deps()


if __name__ == "__main__":
    unittest.main(verbosity=2)
