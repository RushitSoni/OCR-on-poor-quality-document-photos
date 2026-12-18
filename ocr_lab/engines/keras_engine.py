from __future__ import annotations

import logging

import cv2
import numpy as np

from .. import config
from .base import OCREngine, token_from_poly

logger = logging.getLogger(__name__)


class KerasOCREngine(OCREngine):
    """keras-ocr = CRAFT detector + CRNN recognizer (word level, no confidence)."""
    name = "keras_ocr"

    def load(self) -> None:
        import keras_ocr

        if config.OCR_LANGS != ["en"]:
            logger.warning("keras-ocr is English-only: the requested languages %s are ignored", config.OCR_LANGS)

        self.pipeline = keras_ocr.pipeline.Pipeline()

    def recognize_crop(self, gray_crop):
        rgb = cv2.cvtColor(gray_crop, cv2.COLOR_GRAY2RGB)
        if config.KERAS_CROP_STRATEGY == "recognizer":
            # recogniser only: trained on single WORDS (200x31), weak on full lines
            return str(self.pipeline.recognizer.recognize(rgb)), None
        # default: run keras-ocr's own detector on the crop, then read words L->R
        rgb = cv2.copyMakeBorder(rgb, 15, 15, 15, 15, cv2.BORDER_CONSTANT,
                                 value=(255, 255, 255))
        words = self._recognize_page(rgb)
        words.sort(key=lambda w: np.asarray(w[1])[:, 0].min())
        return " ".join(w[0] for w in words), None

    def read_page(self, bgr):
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        return [token_from_poly(box, word, None) for word, box in self._recognize_page(rgb)]

    # ------------------------------------------------------------------
    def _recognize_page(self, rgb):
        """Fast batch path; on the known warpBox crash fall back to box-by-box
        recognition and skip the degenerate boxes."""
        try:
            return list(self.pipeline.recognize([rgb])[0])
        except ValueError as exc:
            logger.warning("keras-ocr batch recognition failed (%s) -> safe fallback", exc)
        boxes = self.pipeline.detector.detect(images=[rgb])[0]
        h_img, w_img = rgb.shape[:2]
        words = []
        skipped = 0
        for box in boxes:
            box = np.asarray(box, dtype=np.float32)
            w = float(np.ptp(box[:, 0]))
            h = float(np.ptp(box[:, 1]))
            if w < 3 or h < 3 or w > 1.5 * w_img or h > 0.5 * h_img:
                skipped += 1
                continue
            try:
                text = self.pipeline.recognizer.recognize_from_boxes(
                    images=[rgb], box_groups=[box[None]])[0][0]
                words.append((text, box))
            except Exception:  # noqa: BLE001
                skipped += 1
        logger.info("keras-ocr fallback: %d words kept, %d boxes skipped",
                    len(words), skipped)
        return words