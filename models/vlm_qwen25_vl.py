"""Qwen2.5-VL-3B-Instruct zero-shot OCR wrapper with single and batched inference."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

from models.base import (
    DEFAULT_OCR_PROMPT,
    BaseOCRModel,
    PredictionResult,
    collect_stop_token_ids,
    configure_left_padding,
    count_torch_parameters,
    extract_vlm_batch_predictions,
    load_rgb_images,
)


class Qwen25VLModel(BaseOCRModel):
    """Wrapper for `Qwen/Qwen2.5-VL-3B-Instruct` using 4-bit NF4 or full-precision bfloat16."""

    slug = "qwen25_vl_3b"
    category = "VLM"

    def __init__(
        self,
        model_id: str = "Qwen/Qwen2.5-VL-3B-Instruct",
        prompt: str = DEFAULT_OCR_PROMPT,
        min_image_pixels: int = 256 * 28 * 28,
        max_image_pixels: int = 1280 * 28 * 28,
        max_new_tokens: int = 2048,
        use_4bit: bool = True,
        attn_implementation: str = "sdpa",
        cache_dir: str | Path | None = None,
    ) -> None:
        super().__init__()
        self.model_id = model_id
        self.prompt = prompt
        self.min_image_pixels = min_image_pixels
        self.max_image_pixels = max_image_pixels
        self.max_new_tokens = max_new_tokens
        self.use_4bit = use_4bit
        self.attn_implementation = attn_implementation
        self.cache_dir = str(cache_dir) if cache_dir is not None else None
        self.precision = (
            "NF4 4-bit; float16 compute" if use_4bit else "bfloat16"
        )

        self._processor: Any = None
        self._model: Any = None
        self._pad_token_id: int | None = None

    def load(self) -> None:
        """Load pretrained Qwen2.5-VL processor and model weights in eval mode."""
        import torch
        from transformers import (
            AutoProcessor,
            BitsAndBytesConfig,
            Qwen2_5_VLForConditionalGeneration,
        )

        processor_kwargs: dict[str, Any] = {
            "min_pixels": self.min_image_pixels,
            "max_pixels": self.max_image_pixels,
        }
        if self.cache_dir is not None:
            processor_kwargs["cache_dir"] = self.cache_dir

        self._processor = AutoProcessor.from_pretrained(
            self.model_id, **processor_kwargs
        )

        model_kwargs: dict[str, Any] = {
            "device_map": "auto",
            "attn_implementation": self.attn_implementation,
        }
        if self.cache_dir is not None:
            model_kwargs["cache_dir"] = self.cache_dir

        if self.use_4bit:
            model_kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=torch.float16,
            )
            model_kwargs["torch_dtype"] = torch.float16
        else:
            model_kwargs["torch_dtype"] = (
                torch.bfloat16 if torch.cuda.is_available() else torch.float32
            )

        self._model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            self.model_id, **model_kwargs
        )
        self._model.eval()
        self._pad_token_id = configure_left_padding(self._processor, self._model)

    def predict_batch(self, image_paths: Sequence[str | Path]) -> list[PredictionResult]:
        """Transcribe a batch of pages in parallel using left-padded generation."""
        if not image_paths:
            return []
        self.ensure_loaded()
        import torch

        pad_id = (
            self._pad_token_id
            if self._pad_token_id is not None
            else configure_left_padding(self._processor, self._model)
        )
        images = load_rgb_images(image_paths)
        messages_template = [
            {
                "role": "user",
                "content": [
                    {"type": "image"},
                    {"type": "text", "text": self.prompt},
                ],
            }
        ]
        prompt_texts = [
            self._processor.apply_chat_template(
                messages_template, tokenize=False, add_generation_prompt=True
            )
            for _ in images
        ]
        inputs = self._processor(
            text=prompt_texts, images=images, padding=True, return_tensors="pt"
        ).to(self._model.device)

        gen_kwargs: dict[str, Any] = {
            "max_new_tokens": self.max_new_tokens,
            "do_sample": False,
        }
        if pad_id is not None:
            gen_kwargs["pad_token_id"] = pad_id

        try:
            with torch.inference_mode():
                output_ids = self._model.generate(**inputs, **gen_kwargs)
            prompt_len = int(inputs["input_ids"].shape[-1])
            eos_ids, resolved_pad_id = collect_stop_token_ids(self._processor, self._model)
            results = extract_vlm_batch_predictions(
                decoder=self._processor,
                output_ids=output_ids,
                prompt_len=prompt_len,
                max_new_tokens=self.max_new_tokens,
                eos_token_ids=eos_ids,
                pad_token_id=resolved_pad_id,
            )
        finally:
            # Drop GPU tensor references immediately so memory returns to the allocator.
            del inputs

        return results

    def predict(self, image_path: str | Path) -> PredictionResult:
        """Transcribe visible text from `image_path` without guessing occluded content."""
        return self.predict_batch([image_path])[0]

    def unload(self) -> None:
        self._model = None
        self._processor = None
        self._pad_token_id = None
        super().unload()

    def get_model_info(self) -> dict[str, Any]:
        info = super().get_model_info()
        info.update(
            {
                "min_image_pixels": self.min_image_pixels,
                "use_4bit": self.use_4bit,
                "attn_implementation": self.attn_implementation,
                "num_parameters": count_torch_parameters(self._model),
            }
        )
        return info
