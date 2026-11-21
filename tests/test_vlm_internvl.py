"""Unit tests for InternVLModel using mocked torch/PIL/processor dependencies."""

from __future__ import annotations

import sys
import types
import unittest
from contextlib import nullcontext
from pathlib import Path

from models.base import select_torch_dtype
from models.vlm_internvl import InternVLModel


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
        self.last_messages = None
        self.last_inputs = None
        self.tokenizer = types.SimpleNamespace(
            padding_side="right",
            pad_token=None,
            pad_token_id=None,
            eos_token="</s>",
            eos_token_id=99,
        )

    def apply_chat_template(
        self,
        messages,
        add_generation_prompt=True,
        tokenize=True,
        return_dict=True,
        return_tensors="pt",
        padding=False,
    ):
        self.last_messages = messages
        batch = len(messages) if padding else 1
        self.last_inputs = _FakeInputs({"input_ids": _FakeTensor([[1, 2, 3, 4]] * batch)})
        return self.last_inputs

    def decode(self, tokens, skip_special_tokens=True, clean_up_tokenization_spaces=False):
        return "  InternVL output  "

    def batch_decode(self, tokens_list, skip_special_tokens=True, clean_up_tokenization_spaces=False):
        return [f"internvl_{i}" for i in range(len(tokens_list))]


class _FakeModel:
    device = "cuda:0"

    def __init__(self, generated_len: int) -> None:
        self.generated_len = generated_len
        self.last_kwargs = None

    def generate(self, **kwargs):
        self.last_kwargs = kwargs
        batch = len(kwargs["input_ids"]._data)
        return _FakeTensor([[1, 2, 3, 4] + list(range(self.generated_len)) for _ in range(batch)])

    def parameters(self):
        class _Param:
            def __init__(self, n: int) -> None:
                self._n = n

            def numel(self) -> int:
                return self._n

        return [_Param(1_100_000_000)]


class InternVLTests(unittest.TestCase):
    """Verify InternVLModel dtype selection, chat formatting, slicing, and lifecycle."""

    def _install_fake_deps(self):
        fake_torch = types.ModuleType("torch")
        fake_torch.float32 = "fp32"
        fake_torch.float16 = "fp16"
        fake_torch.bfloat16 = "bf16"
        fake_torch.inference_mode = lambda: nullcontext()
        fake_torch.cuda = types.SimpleNamespace(
            is_available=lambda: True,
            is_bf16_supported=lambda: True,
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
        return fake_torch

    def _restore_deps(self):
        for k, orig in self._orig_modules.items():
            if orig is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = orig

    def test_select_torch_dtype(self) -> None:
        torch_bf16 = types.SimpleNamespace(
            float32="fp32",
            float16="fp16",
            bfloat16="bf16",
            cuda=types.SimpleNamespace(is_available=lambda: True, is_bf16_supported=lambda: True),
        )
        self.assertEqual(select_torch_dtype(torch_bf16), ("bf16", "bfloat16"))

        torch_fp16 = types.SimpleNamespace(
            float32="fp32",
            float16="fp16",
            bfloat16="bf16",
            cuda=types.SimpleNamespace(is_available=lambda: True, is_bf16_supported=lambda: False),
        )
        self.assertEqual(select_torch_dtype(torch_fp16), ("fp16", "float16"))

    def test_predict_and_unload(self) -> None:
        self._install_fake_deps()
        try:
            wrapper = InternVLModel(max_new_tokens=6)
            wrapper._processor = _FakeProcessor()
            wrapper._model = _FakeModel(generated_len=6)
            wrapper._dtype = "bf16"
            wrapper._is_loaded = True

            res = wrapper.predict(Path("doc.jpg"))
            self.assertEqual(res.text, "internvl_0")
            self.assertEqual(res.generated_tokens, 6)
            self.assertTrue(res.possibly_truncated)
            self.assertEqual(wrapper._processor.tokenizer.padding_side, "left")
            self.assertEqual(wrapper._processor.last_inputs.moved_to, ("cuda:0", "bf16"))
            self.assertFalse(wrapper._model.last_kwargs["do_sample"])
            self.assertEqual(
                wrapper._processor.last_messages[0]["content"][0]["type"],
                "image",
            )
            self.assertEqual(wrapper.get_model_info()["num_parameters"], 1_100_000_000)

            batch_res = wrapper.predict_batch([Path("d1.jpg"), Path("d2.jpg")])
            self.assertEqual([r.text for r in batch_res], ["internvl_0", "internvl_1"])

            wrapper.unload()
            self.assertFalse(wrapper.is_loaded)
            self.assertIsNone(wrapper._model)
            self.assertIsNone(wrapper._processor)
        finally:
            self._restore_deps()


if __name__ == "__main__":
    unittest.main(verbosity=2)
