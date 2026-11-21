"""PaddleOCR (PP-OCRv5 / PP-OCRv4) two-stage OCR wrapper supporting v3.x and v2.x APIs."""

from __future__ import annotations

import inspect
import os
from pathlib import Path
from typing import Any, Sequence

from models.base import (
    BaseOCRModel,
    PredictionResult,
    TextBox,
    join_ocr_boxes,
    normalize_bbox,
)


class PaddleOCRModel(BaseOCRModel):
    """Wrapper for `paddleocr.PaddleOCR` supporting both 3.x (`predict`) and 2.x (`ocr`)."""

    slug = "paddleocr"
    category = "OCR"

    def __init__(
        self,
        lang: str = "en",
        ocr_version: str | None = None,
        text_detection_model_name: str | None = None,
        text_recognition_model_name: str | None = None,
        min_confidence: float = 0.0,
        reco_batch_size: int = 32,
        cache_dir: str | Path | None = None,
    ) -> None:
        super().__init__()
        self.lang = lang
        self.ocr_version = ocr_version
        self.text_detection_model_name = text_detection_model_name
        self.text_recognition_model_name = text_recognition_model_name
        self.min_confidence = min_confidence
        self.reco_batch_size = max(1, int(reco_batch_size))
        self.cache_dir = str(cache_dir) if cache_dir is not None else None
        self.precision = "fp32"
        self.model_id = self._build_model_id(ocr_version or "auto")

        self._ocr: Any = None
        self._api_version: str = "unknown"

    def _build_model_id(self, resolved_version: str) -> str:
        if self.text_detection_model_name or self.text_recognition_model_name:
            det = self.text_detection_model_name or "default_det"
            rec = self.text_recognition_model_name or "default_rec"
            return f"paddleocr:{det}+{rec}({self.lang})"
        return f"paddleocr:{resolved_version}({self.lang})"

    def load(self) -> None:
        """Initialize PaddleOCR pipeline using v3.x PaddleX args or legacy v2.x args."""
        if self.cache_dir is not None:
            os.environ.setdefault("PADDLE_PDX_CACHE_HOME", self.cache_dir)

        from paddleocr import PaddleOCR

        sig_params = inspect.signature(PaddleOCR.__init__).parameters
        if "use_textline_orientation" in sig_params:
            self._api_version = "3.x"
            resolved_version = self.ocr_version or "PP-OCRv5"
            kwargs: dict[str, Any] = {
                "lang": self.lang,
                "ocr_version": resolved_version,
                "use_doc_orientation_classify": False,
                "use_doc_unwarping": False,
                "use_textline_orientation": False,
            }
            if self.text_detection_model_name is not None:
                kwargs["text_detection_model_name"] = self.text_detection_model_name
            if self.text_recognition_model_name is not None:
                kwargs["text_recognition_model_name"] = self.text_recognition_model_name
            if "text_recognition_batch_size" in sig_params:
                kwargs["text_recognition_batch_size"] = self.reco_batch_size
        else:
            self._api_version = "2.x"
            resolved_version = self.ocr_version or "PP-OCRv4"
            use_gpu = False
            try:
                import paddle

                use_gpu = bool(paddle.is_compiled_with_cuda())
            except ImportError:
                pass
            kwargs = {
                "lang": self.lang,
                "ocr_version": resolved_version,
                "use_angle_cls": False,
                "use_gpu": use_gpu,
                "show_log": False,
            }
            if "rec_batch_num" in sig_params:
                kwargs["rec_batch_num"] = self.reco_batch_size

        self.ocr_version = resolved_version
        self.model_id = self._build_model_id(resolved_version)
        self._ocr = PaddleOCR(**kwargs)

    def _extract_v3_boxes(self, raw_results: Sequence[Any]) -> list[TextBox]:
        boxes: list[TextBox] = []
        for res in raw_results:
            data = res.get("res", res) if isinstance(res, dict) else res
            if not isinstance(data, dict) and hasattr(data, "json"):
                data = data.json.get("res", data.json)
            if not isinstance(data, dict):
                continue

            polys = data.get("rec_polys")
            if polys is None:
                polys = data.get("dt_polys")
            if polys is None:
                polys = data.get("rec_boxes", [])
            texts = data.get("rec_texts", [])
            scores = data.get("rec_scores", [])

            for idx, (poly, raw_text) in enumerate(zip(polys, texts)):
                conf = float(scores[idx]) if idx < len(scores) else 1.0
                if conf < self.min_confidence:
                    continue
                text = str(raw_text).strip()
                if not text:
                    continue
                x1, y1, x2, y2 = normalize_bbox(poly)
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

    def _extract_v2_boxes(self, raw_results: Sequence[Any]) -> list[TextBox]:
        boxes: list[TextBox] = []
        for page in raw_results or ():
            if not page:
                continue
            for item in page:
                if len(item) < 2:
                    continue
                poly, text_info = item[0], item[1]
                raw_text, conf_raw = text_info[0], text_info[1]
                conf = float(conf_raw)
                if conf < self.min_confidence:
                    continue
                text = str(raw_text).strip()
                if not text:
                    continue
                x1, y1, x2, y2 = normalize_bbox(poly)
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

    def predict_batch(self, image_paths: Sequence[str | Path]) -> list[PredictionResult]:
        """Run PaddleOCR over multiple images (uses native v3 list input when available)."""
        if not image_paths:
            return []
        self.ensure_loaded()

        if hasattr(self._ocr, "predict") and len(image_paths) > 1:
            raw_results = list(self._ocr.predict([str(p) for p in image_paths]))
            if len(raw_results) != len(image_paths):
                raise RuntimeError(
                    f"PaddleOCR batch mismatch: expected {len(image_paths)}, got {len(raw_results)}"
                )
            outputs: list[PredictionResult] = []
            for res in raw_results:
                boxes = self._extract_v3_boxes([res])
                outputs.append(
                    PredictionResult(
                        text=join_ocr_boxes(boxes),
                        generated_tokens=None,
                        possibly_truncated=False,
                        extra={"num_boxes": len(boxes)},
                    )
                )
            return outputs

        return [self.predict(path) for path in image_paths]

    def predict(self, image_path: str | Path) -> PredictionResult:
        """Run PaddleOCR detection + recognition and sort boxes into reading order."""
        self.ensure_loaded()
        img_str = str(image_path)

        if hasattr(self._ocr, "predict"):
            raw_results = list(self._ocr.predict(img_str))
            boxes = self._extract_v3_boxes(raw_results)
        else:
            raw_results = self._ocr.ocr(img_str, cls=False)
            boxes = self._extract_v2_boxes(raw_results)

        text = join_ocr_boxes(boxes)
        return PredictionResult(
            text=text,
            generated_tokens=None,
            possibly_truncated=False,
            extra={"num_boxes": len(boxes)},
        )

    def unload(self) -> None:
        self._ocr = None
        super().unload()

    def get_model_info(self) -> dict[str, Any]:
        info = super().get_model_info()
        info.update(
            {
                "lang": self.lang,
                "ocr_version": self.ocr_version,
                "paddleocr_api": self._api_version,
                "text_detection_model_name": self.text_detection_model_name,
                "text_recognition_model_name": self.text_recognition_model_name,
                "min_confidence": self.min_confidence,
                "reco_batch_size": self.reco_batch_size,
            }
        )
        return info
