"""
STAGE 10 - OCR postprocessing and document reconstruction.
Your original logic, with the book-specific "Chapter/title" hack removed so it
works on any document. Works on a list of region records:
    {"region": int, "text": str, "confidence": float | None}   (confidence 0-100)
"""
from __future__ import annotations

import re


def clean_ocr_text(text: str) -> str:
    text = text.strip()
    # your original bullet repair (kept)
    text = re.sub(r"^[e¢©·]\s*(?=(Supervised|Unsupervised|Reinforcement)\b)",
                  "• ", text, flags=re.IGNORECASE)
    # generic: pure bullet glyphs misread/kept at line start
    text = re.sub(r"^[¢©·•●▪◦]\s*(?=\w)", "• ", text)
    return re.sub(r"\s+", " ", text).strip()


def is_section_heading(text: str) -> bool:
    return bool(re.match(r"^\d+(\.\d+)*\s+", text))


def is_bullet(text: str) -> bool:
    return text.startswith("• ")


def is_page_number(text: str) -> bool:
    return bool(re.fullmatch(r"\d{1,3}", text.strip()))


def postprocess(records: list[dict], confidence_threshold: float):
    """Returns (cleaned_records, rejected_records, document_text)."""
    cleaned, rejected = [], []
    for rec in sorted(records, key=lambda r: r["region"]):
        text = (rec.get("text") or "").strip()
        conf = rec.get("confidence")
        if not text:
            rejected.append(rec)
            continue
        if conf is not None and conf < confidence_threshold:
            rejected.append(rec)
            continue
        text = clean_ocr_text(text)
        if not re.search(r"[A-Za-z0-9]", text):      # symbols-only noise
            rejected.append(rec)
            continue
        cleaned.append({"region": rec["region"], "text": text, "confidence": conf})

    parts, buffer = [], []

    def flush():
        nonlocal buffer
        if buffer:
            parts.append(" ".join(buffer))
            buffer = []

    for rec in cleaned:
        text = rec["text"]
        if is_page_number(text):
            flush()
            parts.append(f"[Page number: {text}]")
        elif is_section_heading(text) or is_bullet(text):
            flush()
            parts.append(text)
        else:
            buffer.append(text)
            if re.search(r"[.!?][\"')\]]?$", text):
                flush()
    flush()
    return cleaned, rejected, "\n\n".join(parts)