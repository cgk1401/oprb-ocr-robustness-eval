"""GOT-OCR-2.0-hf zero-shot OCR wrapper using Hugging Face Transformers."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from models.base import (
    BaseOCRModel,
    PredictionResult,
    count_torch_parameters,
    extract_vlm_prediction,
    select_torch_dtype,
)


class GotOCR2Model(BaseOCRModel):
    """Wrapper for `stepfun-ai/GOT-OCR-2.0-hf` (~580M–710M parameters).

    Uses `format=False` by default so the model outputs plain OCR text without
    Markdown/LaTeX markup wrappers when scoring against plain-text GT transcripts.
    """

    slug = "got_ocr2"
    category = "VLM"

    def __init__(
        self,
        model_id: str = "stepfun-ai/GOT-OCR-2.0-hf",
        formatted: bool = False,
        max_new_tokens: int = 2048,
        cache_dir: str | Path | None = None,
    ) -> None:
        super().__init__()
        self.model_id = model_id
        self.formatted = formatted
        self.max_new_tokens = max_new_tokens
        self.cache_dir = str(cache_dir) if cache_dir is not None else None
        self.prompt = f"got-ocr2(format={formatted})"
        self.precision = "bfloat16"

        self._processor: Any = None
        self._model: Any = None
        self._dtype: Any = None

    def load(self) -> None:
        """Load pretrained GOT-OCR-2.0 processor and model weights in eval mode."""
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor

        dtype, precision_label = select_torch_dtype(torch)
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
        """Run end-to-end OCR on `image_path` with `<|im_end|>` stop-string control."""
        self.ensure_loaded()
        import torch
        from PIL import Image

        with Image.open(image_path) as im:
            image = im.convert("RGB")

        inputs = self._processor(
            image,
            return_tensors="pt",
            format=self.formatted,
        ).to(self._model.device, dtype=self._dtype)

        try:
            with torch.inference_mode():
                output_ids = self._model.generate(
                    **inputs,
                    do_sample=False,
                    tokenizer=self._processor.tokenizer,
                    stop_strings="<|im_end|>",
                    max_new_tokens=self.max_new_tokens,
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
        info.update(
            {
                "formatted": self.formatted,
                "num_parameters": count_torch_parameters(self._model),
            }
        )
        return info
