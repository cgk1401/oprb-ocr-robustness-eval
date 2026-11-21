"""EasyOCR (CRAFT + CRNN/BiLSTM) two-stage PyTorch OCR wrapper."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

from models.base import (
    BaseOCRModel,
    PredictionResult,
    TextBox,
    count_torch_parameters,
    join_ocr_boxes,
    normalize_bbox,
)


class EasyOCRModel(BaseOCRModel):
    """Wrapper for `easyocr.Reader` (CRAFT text detector + CRNN recognizer)."""

    slug = "easyocr"
    category = "OCR"

    def __init__(
        self,
        languages: Sequence[str] = ("en",),
        min_confidence: float = 0.0,
        reco_batch_size: int = 64,
        cache_dir: str | Path | None = None,
    ) -> None:
        super().__init__()
        self.languages = tuple(languages)
        self.min_confidence = min_confidence
        self.reco_batch_size = max(1, int(reco_batch_size))
        self.cache_dir = str(cache_dir) if cache_dir is not None else None
        self.model_id = f"easyocr:craft+crnn({','.join(self.languages)})"
        self.precision = "fp32"

        self._reader: Any = None

    def load(self) -> None:
        """Load pretrained EasyOCR CRAFT detector and CRNN recognizer."""
        import easyocr
        import torch

        reader_kwargs: dict[str, Any] = {
            "lang_list": list(self.languages),
            "gpu": torch.cuda.is_available(),
            "verbose": False,
        }
        if self.cache_dir is not None:
            reader_kwargs["model_storage_directory"] = self.cache_dir

        self._reader = easyocr.Reader(**reader_kwargs)

    def _extract_boxes(self, raw_detections: Sequence[Any]) -> list[TextBox]:
        boxes: list[TextBox] = []
        for entry in raw_detections:
            if len(entry) < 3:
                continue
            bbox, raw_text, confidence = entry[0], entry[1], entry[2]
            conf = float(confidence)
            if conf < self.min_confidence:
                continue
            text = str(raw_text).strip()
            if not text:
                continue
            x1, y1, x2, y2 = normalize_bbox(bbox)
            boxes.append(
                TextBox(
                    x_min=x1,
                    y_min=y1,
                    x_max=x2,
                    y_max=y2,
                    text=text,
                    confidence=conf,
                )
            )
        return boxes

    def predict(self, image_path: str | Path) -> PredictionResult:
        """Run EasyOCR detection + recognition and sort boxes into reading order."""
        self.ensure_loaded()
        import torch

        # Use no_grad() rather than inference_mode() so older PyTorch ops in EasyOCR remain safe.
        with torch.no_grad():
            raw_detections = self._reader.readtext(
                str(image_path),
                detail=1,
                paragraph=False,
                batch_size=self.reco_batch_size,
            )

        boxes = self._extract_boxes(raw_detections)
        text = join_ocr_boxes(boxes)
        return PredictionResult(
            text=text,
            generated_tokens=None,
            possibly_truncated=False,
            extra={"num_boxes": len(boxes)},
        )

    def unload(self) -> None:
        self._reader = None
        super().unload()

    def get_model_info(self) -> dict[str, Any]:
        info = super().get_model_info()
        detector = getattr(self._reader, "detector", None)
        recognizer = getattr(self._reader, "recognizer", None)
        info.update(
            {
                "languages": list(self.languages),
                "min_confidence": self.min_confidence,
                "reco_batch_size": self.reco_batch_size,
                "num_parameters": count_torch_parameters(detector, recognizer),
            }
        )
        return info
