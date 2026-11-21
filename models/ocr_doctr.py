"""docTR (Mindee) two-stage PyTorch OCR wrapper for document pages."""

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


def _count_doctr_parameters(predictor: Any) -> int | None:
    """Count parameters across docTR predictor or its detection + recognition submodels."""
    if predictor is None:
        return None
    direct = count_torch_parameters(predictor)
    if direct is not None:
        return direct

    det_model = getattr(getattr(predictor, "det_predictor", None), "model", None)
    reco_model = getattr(getattr(predictor, "reco_predictor", None), "model", None)
    return count_torch_parameters(det_model, reco_model)


class DocTRModel(BaseOCRModel):
    """Wrapper for Mindee `python-doctr` (`db_resnet50` + `crnn_vgg16_bn` by default)."""

    slug = "doctr"
    category = "OCR"

    def __init__(
        self,
        det_arch: str = "db_resnet50",
        reco_arch: str = "crnn_vgg16_bn",
        assume_straight_pages: bool = True,
        min_confidence: float = 0.0,
    ) -> None:
        super().__init__()
        self.det_arch = det_arch
        self.reco_arch = reco_arch
        self.assume_straight_pages = assume_straight_pages
        self.min_confidence = min_confidence
        self.model_id = f"doctr:{det_arch}+{reco_arch}"
        self.precision = "fp32"

        self._predictor: Any = None
        self._device: Any = None

    def load(self) -> None:
        """Load pretrained docTR detection and recognition models onto CUDA/CPU."""
        import torch
        from doctr.models import ocr_predictor

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        predictor = ocr_predictor(
            det_arch=self.det_arch,
            reco_arch=self.reco_arch,
            pretrained=True,
            assume_straight_pages=self.assume_straight_pages,
        )
        self._predictor = predictor.to(device).eval()
        self._device = device

    def _extract_page_boxes(self, page: Any) -> list[TextBox]:
        """Convert one docTR page's normalized `[0, 1]` word geometries into pixel-space TextBoxes."""
        boxes: list[TextBox] = []
        img_h, img_w = page.dimensions
        for block in page.blocks:
            for line in block.lines:
                for word in line.words:
                    conf = float(getattr(word, "confidence", 1.0))
                    if conf < self.min_confidence:
                        continue
                    text = str(getattr(word, "value", "")).strip()
                    if not text:
                        continue
                    nx1, ny1, nx2, ny2 = normalize_bbox(word.geometry)
                    # Scale normalized coordinates to pixels so line-clustering tolerance holds.
                    boxes.append(
                        TextBox(
                            x_min=nx1 * img_w,
                            y_min=ny1 * img_h,
                            x_max=nx2 * img_w,
                            y_max=ny2 * img_h,
                            text=text,
                            confidence=conf,
                        )
                    )
        return boxes

    def predict_batch(self, image_paths: Sequence[str | Path]) -> list[PredictionResult]:
        """Detect and recognize words across a batch of pages using docTR."""
        if not image_paths:
            return []
        self.ensure_loaded()
        import torch
        from doctr.io import DocumentFile

        doc = DocumentFile.from_images([str(p) for p in image_paths])
        with torch.inference_mode():
            result = self._predictor(doc)

        pages = list(getattr(result, "pages", ()))
        if len(pages) != len(image_paths):
            raise RuntimeError(
                f"docTR batch size mismatch: expected {len(image_paths)} pages, got {len(pages)}"
            )

        outputs: list[PredictionResult] = []
        for page in pages:
            boxes = self._extract_page_boxes(page)
            outputs.append(
                PredictionResult(
                    text=join_ocr_boxes(boxes),
                    generated_tokens=None,
                    possibly_truncated=False,
                    extra={"num_boxes": len(boxes)},
                )
            )
        return outputs

    def predict(self, image_path: str | Path) -> PredictionResult:
        """Detect and recognize words in `image_path`, sorted in reading order."""
        return self.predict_batch([image_path])[0]

    def unload(self) -> None:
        self._predictor = None
        self._device = None
        super().unload()

    def get_model_info(self) -> dict[str, Any]:
        info = super().get_model_info()
        info.update(
            {
                "det_arch": self.det_arch,
                "reco_arch": self.reco_arch,
                "assume_straight_pages": self.assume_straight_pages,
                "min_confidence": self.min_confidence,
                "num_parameters": _count_doctr_parameters(self._predictor),
            }
        )
        return info
