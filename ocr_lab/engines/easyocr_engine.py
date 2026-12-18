from __future__ import annotations

import logging

from .. import config
from . import languages
from .base import OCREngine, merge_token_sets, token_from_poly

logger = logging.getLogger(__name__)


class EasyOCREngine(OCREngine):
    name = "easyocr"

    def load(self) -> None:
        import easyocr

        codes = languages.codes("easyocr", config.OCR_LANGS)
        self.readers = []
        try:                                         # one reader for everything, if easyocr allows it
            self.readers = [easyocr.Reader(codes, gpu=config.USE_GPU, verbose=False)]
        except Exception as exc:  # noqa: BLE001      e.g. ch_tra + ch_sim cannot be mixed
            if len(codes) > 1:
                logger.warning("EasyOCR cannot combine %s (%s) -> one reader per language", codes, exc)
            for c in codes:
                try:
                    self.readers.append(easyocr.Reader([c] if c == "en" else [c, "en"],
                                                       gpu=config.USE_GPU, verbose=False))
                except Exception as exc2:  # noqa: BLE001
                    logger.warning("EasyOCR language '%s' not available -> skipped (%s)", c, exc2)
        if not self.readers:
            raise RuntimeError("no EasyOCR reader could be created")
        self.script_re = languages.script_regex(config.OCR_LANGS)

    def recognize_crop(self, gray_crop):
        # No detection lists given -> EasyOCR treats the whole crop as one box.
        best = ("", 0.0)
        for reader in self.readers:                  # the most confident language reading wins
            results = reader.recognize(gray_crop, detail=1, paragraph=False)
            if results:
                text = " ".join(r[1] for r in results)
                conf = sum(float(r[2]) * 100 for r in results) / len(results)
                if conf > best[1]:
                    best = (text, conf)
        return best

    def read_page(self, bgr):
        sets = [[token_from_poly(box, text, float(conf) * 100)
                 for box, text, conf in reader.readtext(bgr)] for reader in self.readers]
        return sets[0] if len(sets) == 1 else merge_token_sets(sets, self.script_re)
