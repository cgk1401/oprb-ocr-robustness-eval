"""Base interface and shared helpers for all VLM and OCR model wrappers."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from statistics import median
from typing import Any, Sequence

# Identical prompt to the reference Qwen2.5-VL evaluation notebook so all VLMs
# follow the same zero-shot instruction and abstain from guessing occluded text.
DEFAULT_OCR_PROMPT = (
    "Transcribe all text visible on this document page in natural reading order. "
    "Return only the transcription, without introductory text or explanations. "
    "Do not describe the page, and do not invent text that you cannot read."
)


@dataclass(slots=True)
class PredictionResult:
    """Standard inference output returned by every VLM or OCR wrapper."""

    text: str
    generated_tokens: int | None = None
    possibly_truncated: bool = False
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class TextBox:
    """Normalized OCR detection box with recognized text."""

    x_min: float
    y_min: float
    x_max: float
    y_max: float
    text: str
    confidence: float | None = None

    @property
    def y_center(self) -> float:
        return 0.5 * (self.y_min + self.y_max)

    @property
    def height(self) -> float:
        return max(0.0, self.y_max - self.y_min)


def normalize_bbox(box: Sequence[Any]) -> tuple[float, float, float, float]:
    """Convert `[x1, y1, x2, y2]` or polygon `[[x, y], ...]` to `(x_min, y_min, x_max, y_max)`."""
    if len(box) == 4 and all(isinstance(v, (int, float)) for v in box):
        x1, y1, x2, y2 = (float(v) for v in box)
        return min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2)

    if len(box) >= 2 and all(isinstance(pt, (list, tuple)) and len(pt) >= 2 for pt in box):
        xs = [float(pt[0]) for pt in box]
        ys = [float(pt[1]) for pt in box]
        return min(xs), min(ys), max(xs), max(ys)

    raise ValueError(f"Unsupported bbox format: {box!r}")


def sort_boxes_reading_order(
    boxes: Sequence[TextBox],
    line_tolerance_ratio: float = 0.5,
) -> list[TextBox]:
    """Sort OCR boxes top-to-bottom by clustered text lines, then left-to-right.

    Clustering by vertical center avoids flipping words on the same line when
    bounding boxes jitter by a few pixels due to scan skew or character ascenders.
    """
    valid = [b for b in boxes if b.text and b.text.strip()]
    if not valid:
        return []

    positive_heights = [b.height for b in valid if b.height > 0]
    default_height = median(positive_heights) if positive_heights else 10.0

    # Seed lines in top-to-bottom order so each box matches the closest active line.
    by_y = sorted(valid, key=lambda b: (b.y_center, b.x_min))
    lines: list[list[TextBox]] = []
    line_centers: list[float] = []

    for box in by_y:
        box_h = box.height if box.height > 0 else default_height
        tol = max(1.0, line_tolerance_ratio * min(box_h, default_height))

        if lines and abs(box.y_center - line_centers[-1]) <= tol:
            current_line = lines[-1]
            current_line.append(box)
            line_centers[-1] = sum(item.y_center for item in current_line) / len(current_line)
        else:
            lines.append([box])
            line_centers.append(box.y_center)

    ordered: list[TextBox] = []
    for line in lines:
        ordered.extend(sorted(line, key=lambda b: b.x_min))
    return ordered


def join_ocr_boxes(
    boxes: Sequence[TextBox],
    line_tolerance_ratio: float = 0.5,
) -> str:
    """Sort detected OCR boxes into reading order and join non-empty texts with spaces."""
    ordered = sort_boxes_reading_order(boxes, line_tolerance_ratio=line_tolerance_ratio)
    return " ".join(box.text.strip() for box in ordered if box.text.strip())


def count_torch_parameters(*models: Any) -> int | None:
    """Return total parameter count across one or more PyTorch models/submodels."""
    total = 0
    found = False
    for model in models:
        params_fn = getattr(model, "parameters", None)
        if not callable(params_fn):
            continue
        total += sum(int(p.numel()) for p in params_fn())
        found = True
    return total if found else None


def select_torch_dtype(torch_mod: Any) -> tuple[Any, str]:
    """Choose optimal precision supported by the current CUDA or CPU runtime."""
    if not torch_mod.cuda.is_available():
        return torch_mod.float32, "float32"
    is_bf16 = getattr(torch_mod.cuda, "is_bf16_supported", lambda: False)
    if callable(is_bf16) and is_bf16():
        return torch_mod.bfloat16, "bfloat16"
    return torch_mod.float16, "float16"


def extract_vlm_prediction(
    decoder: Any,
    output_ids: Any,
    prompt_len: int,
    max_new_tokens: int,
) -> PredictionResult:
    """Slice newly generated tokens beyond the prompt and decode into a PredictionResult."""
    new_tokens = output_ids[0, prompt_len:]
    text = decoder.decode(
        new_tokens,
        skip_special_tokens=True,
        clean_up_tokenization_spaces=False,
    ).strip()
    generated_tokens = int(new_tokens.numel())
    return PredictionResult(
        text=text,
        generated_tokens=generated_tokens,
        possibly_truncated=generated_tokens >= max_new_tokens,
    )


class BaseOCRModel(ABC):
    """Abstract base class implemented by all VLM and OCR model wrappers."""

    slug: str = "base"
    model_id: str = "unknown"
    category: str = "OCR"  # "VLM" or "OCR"
    precision: str = "unknown"
    max_new_tokens: int | None = None
    max_image_pixels: int | None = None

    def __init__(self) -> None:
        self._is_loaded = False

    @property
    def is_loaded(self) -> bool:
        return self._is_loaded

    @abstractmethod
    def load(self) -> None:
        """Load pretrained weights onto the target device in evaluation mode."""

    @abstractmethod
    def predict(self, image_path: str | Path) -> PredictionResult:
        """Run zero-shot inference on one image without exposing any GT data."""

    def ensure_loaded(self) -> None:
        """Load weights lazily if `load()` has not been called yet."""
        if not self._is_loaded:
            self.load()
            self._is_loaded = True

    def unload(self) -> None:
        """Release model resources and clear CUDA cache when switching models."""
        self._is_loaded = False
        try:
            import gc
            import torch

            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except ImportError:
            pass

    def get_model_info(self) -> dict[str, Any]:
        """Return model configuration metadata for `run_config.json` and report tables."""
        return {
            "slug": self.slug,
            "model_id": self.model_id,
            "category": self.category,
            "precision": self.precision,
            "max_new_tokens": self.max_new_tokens,
            "max_image_pixels": self.max_image_pixels,
        }
