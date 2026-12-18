"""Common interface every OCR engine implements."""
from __future__ import annotations

from dataclasses import dataclass
from statistics import mean, median

import numpy as np


@dataclass
class Token:
    x1: float
    y1: float
    x2: float
    y2: float
    text: str
    conf: float | None  # normalised to 0-100, None if engine gives no confidence

    @property
    def yc(self) -> float:
        return (self.y1 + self.y2) / 2

    @property
    def h(self) -> float:
        return max(1.0, self.y2 - self.y1)


def token_from_poly(poly, text: str, conf: float | None) -> Token:
    pts = np.asarray(poly, dtype=float).reshape(-1, 2)
    return Token(pts[:, 0].min(), pts[:, 1].min(), pts[:, 0].max(), pts[:, 1].max(),
                 text, conf)


def group_into_lines(tokens: list[Token]) -> list[dict]:
    """Group word/segment tokens into reading-order text lines (top->bottom,
    left->right). Used identically for every engine in e2e mode."""
    tokens = [t for t in tokens if t.text and t.text.strip()]
    if not tokens:
        return []
    tol = 0.5 * median(t.h for t in tokens)
    lines: list[list[Token]] = []
    line_yc: list[float] = []
    for t in sorted(tokens, key=lambda t: t.yc):
        if lines and abs(t.yc - line_yc[-1]) <= tol:
            lines[-1].append(t)
            line_yc[-1] = mean(x.yc for x in lines[-1])
        else:
            lines.append([t])
            line_yc.append(t.yc)
    out = []
    for i, line in enumerate(lines, 1):
        line.sort(key=lambda t: t.x1)
        confs = [t.conf for t in line if t.conf is not None]
        out.append({"region": i,
                    "text": " ".join(t.text.strip() for t in line),
                    "confidence": round(mean(confs), 2) if confs else None,
                    "bbox": [int(line[0].x1), int(min(t.y1 for t in line)),
                             int(max(t.x2 for t in line) - line[0].x1),
                             int(max(t.y2 for t in line) - min(t.y1 for t in line))]})
    return out


def _overlap(a: Token, b: Token) -> float:
    """intersection area / area of the SMALLER box (so a word inside a line counts as overlapping)."""
    w = min(a.x2, b.x2) - max(a.x1, b.x1)
    h = min(a.y2, b.y2) - max(a.y1, b.y1)
    if w <= 0 or h <= 0:
        return 0.0
    small = min((a.x2 - a.x1) * (a.y2 - a.y1), (b.x2 - b.x1) * (b.y2 - b.y1))
    return (w * h) / max(small, 1e-6)


def merge_token_sets(token_sets: list[list[Token]], script_re=None, threshold: float = 0.5,
                     script_bonus: float = 8.0) -> list[Token]:
    """Union of what several language models read from the SAME page. Where two models read the
    same spot, the better reading wins (higher confidence; a line really written in a requested
    non-Latin script gets +script_bonus, because an English model reads Greek / Chinese as
    confident Latin-lookalike garbage)."""
    def rank(t: Token) -> float:
        c = 0.0 if t.conf is None else t.conf
        return c + (script_bonus if script_re is not None and script_re.search(t.text) else 0.0)

    kept: list[Token] = []
    for t in sorted((t for ts in token_sets for t in ts if t.text and t.text.strip()),
                    key=rank, reverse=True):
        if all(_overlap(t, k) < threshold for k in kept):
            kept.append(t)
    return kept


class OCREngine:
    name = "base"

    def load(self) -> None:
        """Load models once (slow). Raise ImportError/RuntimeError if unavailable."""
        raise NotImplementedError

    def recognize_crop(self, gray_crop: np.ndarray) -> tuple[str, float | None]:
        """classical mode: ONE text-line crop (already enlarged) -> (text, conf 0-100)."""
        raise NotImplementedError

    def read_page(self, bgr: np.ndarray) -> list[Token]:
        """e2e mode: full page -> tokens using the engine's own detector."""
        raise NotImplementedError