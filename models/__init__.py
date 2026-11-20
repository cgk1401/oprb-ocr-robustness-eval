"""Model wrappers and shared interfaces for VLM and OCR evaluation on OPRB."""

from models.base import (
    DEFAULT_OCR_PROMPT,
    BaseOCRModel,
    PredictionResult,
    TextBox,
    count_torch_parameters,
    extract_vlm_prediction,
    join_ocr_boxes,
    normalize_bbox,
    select_torch_dtype,
    sort_boxes_reading_order,
)

__all__ = [
    "BaseOCRModel",
    "DEFAULT_OCR_PROMPT",
    "PredictionResult",
    "TextBox",
    "count_torch_parameters",
    "extract_vlm_prediction",
    "join_ocr_boxes",
    "normalize_bbox",
    "select_torch_dtype",
    "sort_boxes_reading_order",
]
