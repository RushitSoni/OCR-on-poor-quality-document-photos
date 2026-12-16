"""Engine registry. Engines are imported lazily so a missing library only
disables that one engine."""
from __future__ import annotations

import importlib
import logging

from .base import OCREngine, Token, group_into_lines  # noqa: F401

logger = logging.getLogger(__name__)

_REGISTRY = {
    "tesseract": ("tesseract_engine", "TesseractEngine"),
    "easyocr": ("easyocr_engine", "EasyOCREngine"),
    "paddleocr": ("paddle_engine", "PaddleOCREngine"),
    "keras_ocr": ("keras_engine", "KerasOCREngine"),
    "rapidocr": ("rapid_engine", "RapidOCREngine"),
}


def load_engine(name: str) -> OCREngine | None:
    """Return a loaded engine, or None (with the reason logged) if unavailable."""
    module_name, class_name = _REGISTRY[name]
    try:
        module = importlib.import_module(f".{module_name}", __name__)
        engine = getattr(module, class_name)()
        engine.load()
        logger.info("Engine ready: %s", name)
        return engine
    except Exception as exc:  # noqa: BLE001
        logger.error("Engine '%s' unavailable -> skipped (%s: %s)",
                     name, type(exc).__name__, exc)
        return None