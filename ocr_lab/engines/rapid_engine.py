from __future__ import annotations

import logging

from .. import config
from . import languages
from .base import OCREngine, merge_token_sets, token_from_poly

logger = logging.getLogger(__name__)


class RapidOCREngine(OCREngine):
    """PaddleOCR models exported to ONNX: easy to install on Windows."""
    name = "rapidocr"

    def load(self) -> None:
        try:
            from rapidocr_onnxruntime import RapidOCR   # pip install rapidocr-onnxruntime
            self.new_api = False
        except ImportError:
            from rapidocr import RapidOCR                # pip install rapidocr onnxruntime
            self.new_api = True
        self.engine = RapidOCR()               # default model: Chinese + English
        self.extra = []                        # one more model per extra language
        self.script_re = languages.script_regex(config.OCR_LANGS)
        extra_langs = [l for l in config.OCR_LANGS if l not in ("en",)]
        if extra_langs and not self.new_api:
            logger.warning("rapidocr-onnxruntime (old package) only ships the Chinese/English model. "
                           "For other languages: pip install rapidocr onnxruntime")
        elif extra_langs:
            from rapidocr import LangRec, OCRVersion
            for lang in extra_langs:
                made = None
                for name in languages.alternatives("rapid", lang):
                    if name in ("CH", "EN"):   # already covered by the default model
                        made = "default"
                        break
                    made = self._make_checked(RapidOCR, LangRec, OCRVersion, name)
                    if made is not None:
                        self.extra.append(made)
                        break
                if made is None:
                    logger.warning("RapidOCR: no working model for language '%s' -> skipped", lang)

    # (model generation, size) combinations that exist; e.g. Greek only as PP-OCRv5 "mobile",
    # Traditional Chinese only as PP-OCRv4 "mobile". The first one that really loads is used.
    _TRIES = (("PPOCRV5", "mobile"), ("PPOCRV4", "mobile"), ("PPOCRV6", "small"))

    def _make_checked(self, RapidOCR, LangRec, OCRVersion, name: str):
        """RapidOCR loads its recognition model lazily (on the first image), so a wrong combination
        would only fail in the middle of the run. Force the load now with a tiny test line."""
        import cv2
        import numpy as np

        from rapidocr import ModelType

        lang_type = getattr(LangRec, name, None)
        if lang_type is None:
            logger.warning("RapidOCR has no language type %s", name)
            return None
        probe = np.full((48, 320, 3), 255, np.uint8)
        cv2.putText(probe, "TEST 123", (10, 36), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 0), 2)
        for ver, model_type in self._TRIES:
            version = getattr(OCRVersion, ver, None)
            size = getattr(ModelType, model_type.upper(), None)     # must be the enum, not a string
            if version is None or size is None:
                continue
            try:
                eng = RapidOCR(params={"Rec.lang_type": lang_type, "Rec.ocr_version": version,
                                       "Rec.model_type": size})
                eng(probe, use_det=False, use_cls=False, use_rec=True)     # forces the model to load
                logger.info("RapidOCR language model loaded and checked: %s (%s %s)", name, ver, model_type)
                return eng
            except Exception as exc:  # noqa: BLE001
                logger.info("RapidOCR %s with %s/%s not available (%s)", name, ver, model_type,
                            str(exc).splitlines()[0] if str(exc) else type(exc).__name__)
        return None

    def _items(self, out):
        """-> list of (poly|None, text, conf0-100) for both package versions."""
        if self.new_api:
            if out is None or getattr(out, "txts", None) is None:
                return []
            boxes = out.boxes if out.boxes is not None else [None] * len(out.txts)
            return [(b, t, float(s) * 100) for b, t, s in zip(boxes, out.txts, out.scores)]
        result = out[0] if isinstance(out, tuple) else out
        items = []
        for r in result or []:
            if len(r) == 3:
                items.append((r[0], r[1], float(r[2]) * 100))
            else:                       # rec-only: [text, score]
                items.append((None, r[0], float(r[1]) * 100))
        return items

    def recognize_crop(self, gray_crop):
        out = self.engine(gray_crop, use_det=False, use_cls=False, use_rec=True)
        items = self._items(out)
        if not items:
            return "", 0.0
        return " ".join(i[1] for i in items), sum(i[2] for i in items) / len(items)

    def read_page(self, bgr):
        sets = [[token_from_poly(p, t, c) for p, t, c in self._items(self.engine(bgr)) if p is not None]]
        for e in list(self.extra):
            try:
                sets.append([token_from_poly(p, t, c) for p, t, c in self._items(e(bgr)) if p is not None])
            except Exception as exc:  # noqa: BLE001   one broken extra model must not kill the page
                logger.warning("a RapidOCR language model failed and is switched off (%s)", exc)
                self.extra.remove(e)
        return sets[0] if len(sets) == 1 else merge_token_sets(sets, self.script_re)