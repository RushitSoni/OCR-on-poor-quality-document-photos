from __future__ import annotations

import logging

import cv2
import numpy as np

from .. import config
from .base import OCREngine, token_from_poly

logger = logging.getLogger(__name__)


class PaddleOCREngine(OCREngine):
    """Supports paddleocr 3.x (predict API) and 2.x (ocr API)."""
    name = "paddleocr"

    def load(self) -> None:
        import paddleocr

        self.major = int(paddleocr.__version__.split(".")[0])
        logger.info("PaddleOCR version %s", paddleocr.__version__)
        if self.major >= 3:
            from paddleocr import PaddleOCR, TextRecognition

            self.ocr = PaddleOCR(lang="en", use_doc_orientation_classify=False,
                                 use_doc_unwarping=False, use_textline_orientation=False)
            kw = {"model_name": config.PADDLE_REC_MODEL} if config.PADDLE_REC_MODEL else {}
            self.rec = TextRecognition(**kw)
        else:
            from paddleocr import PaddleOCR

            self.ocr = PaddleOCR(use_angle_cls=False, lang="en", show_log=False,
                                 use_gpu=config.USE_GPU, enable_mkldnn=False)

    def recognize_crop(self, gray_crop):
        img = cv2.cvtColor(gray_crop, cv2.COLOR_GRAY2BGR)
        if self.major >= 3:
            res = self.rec.predict(input=img)
            if not res:
                return "", 0.0
            return str(res[0]["rec_text"]), float(res[0]["rec_score"]) * 100
        out = self.ocr.ocr(img, det=False, cls=False)
        first = out[0] if out else None
        if not first:
            return "", 0.0
        item = first[0]                         # (text, score)
        return str(item[0]), float(item[1]) * 100

    def read_page(self, bgr):
        tokens = []
        if self.major >= 3:
            for res in self.ocr.predict(bgr):
                texts, scores = res["rec_texts"], res["rec_scores"]
                polys = res["rec_polys"] if "rec_polys" in res else res["dt_polys"]
                for poly, t, s in zip(polys, texts, scores):
                    tokens.append(token_from_poly(np.asarray(poly), t, float(s) * 100))
        else:
            out = self.ocr.ocr(bgr, cls=False)
            for poly, (t, s) in (out[0] or []):
                tokens.append(token_from_poly(poly, t, float(s) * 100))
        return tokens