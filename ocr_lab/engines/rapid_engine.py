from __future__ import annotations

from .base import OCREngine, token_from_poly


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
        self.engine = RapidOCR()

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
        return [token_from_poly(p, t, c) for p, t, c in self._items(self.engine(bgr))
                if p is not None]