"""Unit tests for Qwen25VLModel using mocked torch/transformers/PIL modules."""

from __future__ import annotations

import sys
import types
import unittest
from contextlib import nullcontext
from pathlib import Path

from models.vlm_qwen25_vl import Qwen25VLModel


class _FakeTensor:
    """Minimal tensor stand-in supporting shape, slicing, and `.numel()`."""

    def __init__(self, data: list[list[int]]) -> None:
        self._data = data
        self.shape = (len(data), len(data[0]) if data else 0)

    def __getitem__(self, item):
        row_idx, col_slice = item
        sliced = self._data[row_idx][col_slice]
        return _FakeFlatTensor(sliced)


class _FakeFlatTensor:
    def __init__(self, data: list[int]) -> None:
        self._data = data

    def numel(self) -> int:
        return len(self._data)


class _FakeInputs(dict):
    def to(self, _device):
        return self


class _FakeProcessor:
    def __init__(self) -> None:
        self.last_messages = None
        self.tokenizer = types.SimpleNamespace(
            padding_side="right",
            pad_token=None,
            pad_token_id=None,
            eos_token="<|endoftext|>",
            eos_token_id=99,
        )

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True):
        self.last_messages = messages
        return "<prompt>"

    def __call__(self, text, images, padding=True, return_tensors="pt"):
        return _FakeInputs({"input_ids": _FakeTensor([[10, 20, 30]] * len(images))})

    def decode(self, tokens, skip_special_tokens=True, clean_up_tokenization_spaces=False):
        return "  Transcribed text  "

    def batch_decode(self, tokens_list, skip_special_tokens=True, clean_up_tokenization_spaces=False):
        return [f"text_{i}" for i in range(len(tokens_list))]


class _FakeModel:
    device = "cuda:0"

    def __init__(self, generated_len: int) -> None:
        self.generated_len = generated_len
        self.last_kwargs = None

    def generate(self, **kwargs):
        self.last_kwargs = kwargs
        batch = len(kwargs["input_ids"]._data)
        # Prompt length is 3, followed by `generated_len` new tokens.
        return _FakeTensor([[10, 20, 30] + list(range(self.generated_len)) for _ in range(batch)])

    def parameters(self):
        class _Param:
            def __init__(self, n: int) -> None:
                self._n = n

            def numel(self) -> int:
                return self._n

        return [_Param(1_000_000), _Param(500_000)]


class Qwen25VLTests(unittest.TestCase):
    """Verify Qwen25VLModel prompt formatting, token slicing, truncation flag, and metadata."""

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

        self._orig_modules = {
            k: sys.modules.get(k) for k in ("torch", "PIL", "PIL.Image")
        }
        sys.modules["torch"] = fake_torch
        sys.modules["PIL"] = fake_pil
        sys.modules["PIL.Image"] = fake_pil_image

    def _restore_deps(self):
        for k, orig in self._orig_modules.items():
            if orig is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = orig

    def test_predict_slices_new_tokens_and_detects_truncation(self) -> None:
        self._install_fake_deps()
        try:
            wrapper = Qwen25VLModel(max_new_tokens=5)
            wrapper._processor = _FakeProcessor()
            wrapper._model = _FakeModel(generated_len=5)
            wrapper._is_loaded = True

            result = wrapper.predict(Path("dummy.jpg"))
            self.assertEqual(result.text, "text_0")
            self.assertEqual(result.generated_tokens, 5)
            self.assertTrue(result.possibly_truncated)
            self.assertEqual(wrapper._processor.tokenizer.padding_side, "left")
            self.assertFalse(wrapper._model.last_kwargs["do_sample"])
            self.assertEqual(wrapper._model.last_kwargs["max_new_tokens"], 5)

            batch_res = wrapper.predict_batch([Path("a.jpg"), Path("b.jpg")])
            self.assertEqual([r.text for r in batch_res], ["text_0", "text_1"])

            info = wrapper.get_model_info()
            self.assertEqual(info["slug"], "qwen25_vl_3b")
            self.assertEqual(info["num_parameters"], 1_500_000)

            wrapper._model = _FakeModel(generated_len=3)
            short_result = wrapper.predict("dummy.jpg")
            self.assertEqual(short_result.generated_tokens, 3)
            self.assertFalse(short_result.possibly_truncated)

            wrapper.unload()
            self.assertFalse(wrapper.is_loaded)
            self.assertIsNone(wrapper._model)
            self.assertIsNone(wrapper._processor)
        finally:
            self._restore_deps()


if __name__ == "__main__":
    unittest.main(verbosity=2)
