"""GOT-OCR-2.0-hf zero-shot OCR wrapper with single and batched inference."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

from models.base import (
    BaseOCRModel,
    PredictionResult,
    collect_stop_token_ids,
    configure_left_padding,
    count_torch_parameters,
    extract_vlm_batch_predictions,
    load_rgb_images,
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
        self._pad_token_id: int | None = None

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
        self._pad_token_id = configure_left_padding(self._processor, self._model)

    def _resolve_stop_token_ids(self) -> tuple[set[int], int | None]:
        """Include `<|im_end|>` (151645) alongside default EOS (151643) so batches stop per row."""
        eos_ids, resolved_pad_id = collect_stop_token_ids(self._processor, self._model)
        tokenizer = getattr(self._processor, "tokenizer", None)
        convert_fn = getattr(tokenizer, "convert_tokens_to_ids", None)
        if callable(convert_fn):
            im_end_id = convert_fn("<|im_end|>")
            unk_id = getattr(tokenizer, "unk_token_id", None)
            if isinstance(im_end_id, int) and im_end_id >= 0 and im_end_id != unk_id:
                eos_ids.add(im_end_id)
        return eos_ids, resolved_pad_id

    def predict_batch(self, image_paths: Sequence[str | Path]) -> list[PredictionResult]:
        """Run end-to-end OCR on a batch of pages with `<|im_end|>` stop-string control."""
        if not image_paths:
            return []
        self.ensure_loaded()
        import torch

        pad_id = (
            self._pad_token_id
            if self._pad_token_id is not None
            else configure_left_padding(self._processor, self._model)
        )
        eos_ids, resolved_pad_id = self._resolve_stop_token_ids()
        if resolved_pad_id is None and pad_id is not None:
            resolved_pad_id = pad_id

        images = load_rgb_images(image_paths)

        if len(images) == 1:
            inputs = self._processor(
                images[0],
                return_tensors="pt",
                format=self.formatted,
            ).to(self._model.device, dtype=self._dtype)
        else:
            inputs = self._processor(
                images=images,
                return_tensors="pt",
                format=self.formatted,
                padding=True,
            ).to(self._model.device, dtype=self._dtype)

        gen_kwargs: dict[str, Any] = {
            "do_sample": False,
            "tokenizer": self._processor.tokenizer,
            "stop_strings": "<|im_end|>",
            "max_new_tokens": self.max_new_tokens,
        }
        if eos_ids:
            gen_kwargs["eos_token_id"] = sorted(eos_ids)
        if resolved_pad_id is not None:
            gen_kwargs["pad_token_id"] = resolved_pad_id

        try:
            with torch.inference_mode():
                output_ids = self._model.generate(**inputs, **gen_kwargs)
            prompt_len = int(inputs["input_ids"].shape[-1])
            results = extract_vlm_batch_predictions(
                decoder=self._processor,
                output_ids=output_ids,
                prompt_len=prompt_len,
                max_new_tokens=self.max_new_tokens,
                eos_token_ids=eos_ids,
                pad_token_id=resolved_pad_id,
            )
        finally:
            del inputs

        return results

    def predict(self, image_path: str | Path) -> PredictionResult:
        """Run end-to-end OCR on `image_path` with `<|im_end|>` stop-string control."""
        return self.predict_batch([image_path])[0]

    def unload(self) -> None:
        self._model = None
        self._processor = None
        self._dtype = None
        self._pad_token_id = None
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
