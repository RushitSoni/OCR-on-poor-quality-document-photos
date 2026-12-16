"""
STAGE 11 - evaluation metrics.
CER / WER / exact match exactly as in your main.py (same normalisation core),
plus: token precision/recall/F1 (order-insensitive: important for receipts with
multi-column layouts) and hallucination metrics for negative (no-text) images.
"""
from __future__ import annotations

import re
import unicodedata
from collections import Counter

try:  # fast C implementation; falls back to pure Python
    from rapidfuzz.distance import Levenshtein as _Lev
except ImportError:  # pragma: no cover
    _Lev = None

_DASHES = {ord(c): "-" for c in "–—‒−―"}
_QUOTES = {**{ord(c): "'" for c in "‘’‚‛`´"}, **{ord(c): '"' for c in "“”„‟"}}


def normalize_text(text: str) -> str:
    text = unicodedata.normalize("NFKC", text or "")
    text = text.translate(_DASHES).translate(_QUOTES)
    text = re.sub(r"(?im)^\s*\[Page number:\s*(\d+)\]\s*$", r"\1", text)  # your rule
    text = re.sub(r"(?m)^\s*[•●▪◦·*]\s*", "", text)                      # bullets
    text = re.sub(r"(?m)^\s*-\s+(?=[A-Za-z])", "", text)                 # "- item"
    text = re.sub(r"[*#|`]", "", text)                                   # markdown
    text = text.casefold()
    return re.sub(r"\s+", " ", text).strip()


def edit_distance(ref, pred) -> int:
    if _Lev is not None:
        return _Lev.distance(ref, pred)
    prev = list(range(len(pred) + 1))
    for i in range(1, len(ref) + 1):
        cur = [i] + [0] * len(pred)
        for j in range(1, len(pred) + 1):
            cost = 0 if ref[i - 1] == pred[j - 1] else 1
            cur[j] = min(prev[j - 1] + cost, prev[j] + 1, cur[j - 1] + 1)
        prev = cur
    return prev[-1]


def text_metrics(gold: str, pred: str) -> dict:
    """Metrics for an image that HAS text."""
    ref, hyp = normalize_text(gold), normalize_text(pred)
    ref_words, hyp_words = ref.split(), hyp.split()
    if not ref:
        return {}
    char_err = edit_distance(ref, hyp)
    word_err = edit_distance(ref_words, hyp_words)

    overlap = sum((Counter(ref_words) & Counter(hyp_words)).values())
    precision = overlap / len(hyp_words) if hyp_words else 0.0
    recall = overlap / len(ref_words) if ref_words else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
    return {
        "gold_chars": len(ref), "gold_words": len(ref_words),
        "pred_chars": len(hyp), "pred_words": len(hyp_words),
        "char_edit_distance": char_err, "word_edit_distance": word_err,
        "cer": char_err / len(ref), "wer": word_err / len(ref_words),
        "token_precision": precision, "token_recall": recall, "token_f1": f1,
        "exact_match": ref == hyp,
    }


def negative_metrics(pred: str) -> dict:
    """Metrics for an image WITHOUT text: any output is a hallucination."""
    norm = normalize_text(pred)
    alnum = len(re.findall(r"[A-Za-z0-9]", norm))
    return {"pred_chars": len(norm), "pred_words": len(norm.split()),
            "hallucinated_alnum_chars": alnum, "false_positive": alnum > 0}