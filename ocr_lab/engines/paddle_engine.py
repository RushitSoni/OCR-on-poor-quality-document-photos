from __future__ import annotations

import logging

import cv2
import numpy as np

from .. import config
from . import languages
from .base import OCREngine, merge_token_sets, token_from_poly

logger = logging.getLogger(__name__)


class PaddleOCREngine(OCREngine):
    """Supports paddleocr 3.x (predict API) and 2.x (ocr API)."""
    name = "paddleocr"

    def _make(self, lang: str):
        if self.major >= 3:
            from paddleocr import PaddleOCR
            return PaddleOCR(lang=lang, use_doc_orientation_classify=False,
                             use_doc_unwarping=False, use_textline_orientation=False)
        from paddleocr import PaddleOCR
        return PaddleOCR(use_angle_cls=False, lang=lang, show_log=False,
                         use_gpu=config.USE_GPU, enable_mkldnn=False)

    def load(self) -> None:
        import paddleocr

        self.major = int(paddleocr.__version__.split(".")[0])
        logger.info("PaddleOCR version %s", paddleocr.__version__)
        # one model per language; the first alternative that loads is used for that language
        self.models = []
        for lang in config.OCR_LANGS:
            for name in languages.alternatives("paddle", lang):
                if any(n == name for n, _ in self.models):
                    break                               # e.g. several Latin languages share "latin"
                try:
                    self.models.append((name, self._make(name)))
                    logger.info("PaddleOCR language model loaded: %s", name)
                    break
                except Exception as exc:  # noqa: BLE001
                    logger.warning("PaddleOCR model '%s' not available (%s)", name, exc)
            else:
                logger.warning("PaddleOCR: no model for language '%s' -> skipped", lang)
        if not self.models:
            raise RuntimeError("no PaddleOCR model could be created")
        self.ocr = self.models[0][1]                     # primary (English) model
        self.script_re = languages.script_regex(config.OCR_LANGS)
        if self.major >= 3:
            from paddleocr import TextRecognition

            kw = {"model_name": config.PADDLE_REC_MODEL} if config.PADDLE_REC_MODEL else {}
            self.rec = TextRecognition(**kw)             # classical mode: English crops only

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

    def _read(self, ocr, bgr):
        tokens = []
        if self.major >= 3:
            for res in ocr.predict(bgr):
                texts, scores = res["rec_texts"], res["rec_scores"]
                polys = res["rec_polys"] if "rec_polys" in res else res["dt_polys"]
                for poly, t, s in zip(polys, texts, scores):
                    tokens.append(token_from_poly(np.asarray(poly), t, float(s) * 100))
        else:
            out = ocr.ocr(bgr, cls=False)
            for poly, (t, s) in (out[0] or []):
                tokens.append(token_from_poly(poly, t, float(s) * 100))
        return tokens

    def read_page(self, bgr):
        sets = [self._read(m, bgr) for _, m in self.models]
        return sets[0] if len(sets) == 1 else merge_token_sets(sets, self.script_re)
