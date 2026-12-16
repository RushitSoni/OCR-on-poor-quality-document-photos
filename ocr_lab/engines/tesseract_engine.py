from __future__ import annotations

import logging
import shutil
from pathlib import Path

from .base import OCREngine, Token

logger = logging.getLogger(__name__)


class TesseractEngine(OCREngine):
    name = "tesseract"

    def load(self) -> None:
        import pytesseract

        if shutil.which("tesseract") is None:   # same fallback as your main.py
            default = r"C:\Program Files\Tesseract-OCR\tesseract.exe"
            if Path(default).exists():
                pytesseract.pytesseract.tesseract_cmd = default
            else:
                raise RuntimeError("Tesseract executable not found (install it / add to PATH).")
        self.pt = pytesseract
        logger.info("Tesseract version: %s", pytesseract.get_tesseract_version())

    def _words(self, img, config):
        data = self.pt.image_to_data(img, lang="eng", config=config,
                                     output_type=self.pt.Output.DICT)
        for i, word in enumerate(data["text"]):
            word = word.strip()
            if not word:
                continue
            try:
                conf = float(data["conf"][i])
            except ValueError:
                continue
            if conf >= 0:
                yield i, word, conf, data

    def recognize_crop(self, gray_crop):
        # your original config: OEM 3 + PSM 7 (single text line)
        words, confs = [], []
        for _, word, conf, _ in self._words(gray_crop, "--oem 3 --psm 7"):
            words.append(word)
            confs.append(conf)
        return " ".join(words), (sum(confs) / len(confs) if confs else 0.0)

    def read_page(self, bgr):
        tokens = []
        for i, word, conf, d in self._words(bgr, "--oem 3 --psm 3"):
            x, y, w, h = d["left"][i], d["top"][i], d["width"][i], d["height"][i]
            tokens.append(Token(x, y, x + w, y + h, word, conf))
        return tokens