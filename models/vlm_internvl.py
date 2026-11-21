"""InternVL3-1B-hf zero-shot OCR wrapper with single and batched inference."""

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
    select_torch_dtype,
)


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
        self._pad_token_id: int | None = None

    def load(self) -> None:
        """Load pretrained InternVL processor and model weights in eval mode."""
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

    def predict_batch(self, image_paths: Sequence[str | Path]) -> list[PredictionResult]:
        """Transcribe a batch of pages using InternVL dynamic tiling and left padding."""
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
        conversations = [
            [
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "image": img},
                        {"type": "text", "text": self.prompt},
                    ],
                }
            ]
            for img in images
        ]

        if len(conversations) == 1:
            inputs = self._processor.apply_chat_template(
                conversations[0],
                add_generation_prompt=True,
                tokenize=True,
                return_dict=True,
                return_tensors="pt",
            ).to(self._model.device, dtype=self._dtype)
        else:
            inputs = self._processor.apply_chat_template(
                conversations,
                padding=True,
                add_generation_prompt=True,
                tokenize=True,
                return_dict=True,
                return_tensors="pt",
            ).to(self._model.device, dtype=self._dtype)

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
            del inputs

        return results

    def predict(self, image_path: str | Path) -> PredictionResult:
        """Transcribe visible text from `image_path` using InternVL dynamic tiling."""
        return self.predict_batch([image_path])[0]

    def unload(self) -> None:
        self._model = None
        self._processor = None
        self._dtype = None
        self._pad_token_id = None
        super().unload()

    def get_model_info(self) -> dict[str, Any]:
        info = super().get_model_info()
        info["num_parameters"] = count_torch_parameters(self._model)
        return info
