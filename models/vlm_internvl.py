"""InternVL3-1B-hf zero-shot OCR wrapper using native Hugging Face Transformers."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from models.base import (
    DEFAULT_OCR_PROMPT,
    BaseOCRModel,
    PredictionResult,
    count_torch_parameters,
    extract_vlm_prediction,
)


def _select_torch_dtype(torch_mod: Any) -> tuple[Any, str]:
    """Choose optimal precision supported by the current CUDA or CPU runtime."""
    if not torch_mod.cuda.is_available():
        return torch_mod.float32, "float32"
    is_bf16 = getattr(torch_mod.cuda, "is_bf16_supported", lambda: False)
    if callable(is_bf16) and is_bf16():
        return torch_mod.bfloat16, "bfloat16"
    return torch_mod.float16, "float16"


class InternVLModel(BaseOCRModel):
    """Wrapper for native HF `OpenGVLab/InternVL3-1B-hf` (~1.1B parameters).

    Uses the native `InternVLForConditionalGeneration` integration (`transformers >= 4.52.1`)
    so all VLMs run in one environment without `trust_remote_code=True` conflicts.
    """

    slug = "internvl3_1b"
    category = "VLM"

    def __init__(
        self,
        model_id: str = "OpenGVLab/InternVL3-1B-hf",
        prompt: str = DEFAULT_OCR_PROMPT,
        max_new_tokens: int = 2048,
        cache_dir: str | Path | None = None,
    ) -> None:
        super().__init__()
        self.model_id = model_id
        self.prompt = prompt
        self.max_new_tokens = max_new_tokens
        self.cache_dir = str(cache_dir) if cache_dir is not None else None
        self.precision = "bfloat16"

        self._processor: Any = None
        self._model: Any = None
        self._dtype: Any = None

    def load(self) -> None:
        """Load pretrained InternVL processor and model weights in eval mode."""
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor

        dtype, precision_label = _select_torch_dtype(torch)
        self._dtype = dtype
        self.precision = precision_label

        load_kwargs: dict[str, Any] = {}
        if self.cache_dir is not None:
            load_kwargs["cache_dir"] = self.cache_dir

        self._processor = AutoProcessor.from_pretrained(self.model_id, **load_kwargs)
        self._model = AutoModelForImageTextToText.from_pretrained(
            self.model_id,
            torch_dtype=dtype,
            device_map="auto",
            **load_kwargs,
        )
        self._model.eval()

    def predict(self, image_path: str | Path) -> PredictionResult:
        """Transcribe visible text from `image_path` using InternVL dynamic tiling."""
        self.ensure_loaded()
        import torch
        from PIL import Image

        with Image.open(image_path) as im:
            image = im.convert("RGB")

        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": image},
                    {"type": "text", "text": self.prompt},
                ],
            }
        ]
        inputs = self._processor.apply_chat_template(
            messages,
            add_generation_prompt=True,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
        ).to(self._model.device, dtype=self._dtype)

        try:
            with torch.inference_mode():
                output_ids = self._model.generate(
                    **inputs,
                    max_new_tokens=self.max_new_tokens,
                    do_sample=False,
                )
            prompt_len = inputs["input_ids"].shape[-1]
            result = extract_vlm_prediction(
                decoder=self._processor,
                output_ids=output_ids,
                prompt_len=prompt_len,
                max_new_tokens=self.max_new_tokens,
            )
        finally:
            del inputs

        return result

    def unload(self) -> None:
        self._model = None
        self._processor = None
        self._dtype = None
        super().unload()

    def get_model_info(self) -> dict[str, Any]:
        info = super().get_model_info()
        info["num_parameters"] = count_torch_parameters(self._model)
        return info
