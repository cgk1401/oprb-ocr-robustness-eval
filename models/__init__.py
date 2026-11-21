"""Model wrappers and shared interfaces for VLM and OCR evaluation on OPRB."""

from models.base import (
    DEFAULT_OCR_PROMPT,
    BaseOCRModel,
    PredictionResult,
    TextBox,
    collect_stop_token_ids,
    configure_left_padding,
    count_torch_parameters,
    extract_vlm_batch_predictions,
    extract_vlm_prediction,
    join_ocr_boxes,
    load_rgb_images,
    normalize_bbox,
    select_torch_dtype,
    sort_boxes_reading_order,
)

__all__ = [
    "BaseOCRModel",
    "DEFAULT_OCR_PROMPT",
    "PredictionResult",
    "TextBox",
    "collect_stop_token_ids",
    "configure_left_padding",
    "count_torch_parameters",
    "extract_vlm_batch_predictions",
    "extract_vlm_prediction",
    "join_ocr_boxes",
    "load_rgb_images",
    "normalize_bbox",
    "select_torch_dtype",
    "sort_boxes_reading_order",
]
