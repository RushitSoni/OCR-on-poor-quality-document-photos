from __future__ import annotations

import logging

from .. import config
from .base import OCREngine, token_from_poly

logger = logging.getLogger(__name__)


class EasyOCREngine(OCREngine):
    name = "easyocr"

    def load(self) -> None:
        import easyocr

        self.reader = easyocr.Reader(["en"], gpu=config.USE_GPU, verbose=False)

    def recognize_crop(self, gray_crop):
        # No detection lists given -> EasyOCR treats the whole crop as one box.
        results = self.reader.recognize(gray_crop, detail=1, paragraph=False)
        if not results:
            return "", 0.0
        texts = [r[1] for r in results]
        confs = [float(r[2]) * 100 for r in results]
        return " ".join(texts), sum(confs) / len(confs)

    def read_page(self, bgr):
        return [token_from_poly(box, text, float(conf) * 100)
                for box, text, conf in self.reader.readtext(bgr)]