"""
Languages for the OCR engines.

One generic code per language ("en", "el", "zh", ...) and, per engine, what to load for it:
  tesseract, easyocr : codes that are COMBINED into one model/reader (all of them are loaded)
  paddle, rapid      : ALTERNATIVES, the first one that loads is used (each language is its own model)

Set the languages with  --langs en el zh  (run_experiment.py)  or the env var  OCR_LANGS="en el zh".
Default is English only = exactly the old behaviour. With more than English the engines write to
their own folders (rapidocr_ml__e2e, ...) so the English results are never overwritten.
A language an engine cannot load is skipped with a warning; the others still run.
"""
from __future__ import annotations

import os
import re

SUPPORTED = {
    "en": dict(tesseract=["eng"], easyocr=["en"], paddle=["en"], rapid=["EN"]),
    "el": dict(tesseract=["ell"], easyocr=["el"], paddle=["el"], rapid=["EL"]),
    "zh": dict(tesseract=["chi_tra", "chi_sim"], easyocr=["ch_tra", "ch_sim"],
               paddle=["chinese_cht", "ch"], rapid=["CHINESE_CHT", "CH"]),
    "ja": dict(tesseract=["jpn"], easyocr=["ja"], paddle=["japan"], rapid=["JAPAN"]),
    "ko": dict(tesseract=["kor"], easyocr=["ko"], paddle=["korean"], rapid=["KOREAN"]),
    "de": dict(tesseract=["deu"], easyocr=["de"], paddle=["latin"], rapid=["LATIN"]),
    "fr": dict(tesseract=["fra"], easyocr=["fr"], paddle=["latin"], rapid=["LATIN"]),
    "es": dict(tesseract=["spa"], easyocr=["es"], paddle=["latin"], rapid=["LATIN"]),
    "it": dict(tesseract=["ita"], easyocr=["it"], paddle=["latin"], rapid=["LATIN"]),
    "pt": dict(tesseract=["por"], easyocr=["pt"], paddle=["latin"], rapid=["LATIN"]),
    "ru": dict(tesseract=["rus"], easyocr=["ru"], paddle=["cyrillic"], rapid=["CYRILLIC"]),
    "ar": dict(tesseract=["ara"], easyocr=["ar"], paddle=["arabic"], rapid=["ARABIC"]),
}

# characters that prove a line really is in that script (used to prefer a script model's reading
# over an English model's confident Latin-lookalike garbage)
SCRIPT_CHARS = {"el": r"\u0370-\u03ff\u1f00-\u1fff", "zh": r"\u4e00-\u9fff", "ja": r"\u3040-\u30ff",
                "ko": r"\uac00-\ud7af", "ru": r"\u0400-\u04ff", "ar": r"\u0600-\u06ff"}


def parse_langs(value) -> list[str]:
    if value is None:
        value = os.getenv("OCR_LANGS", "en")
    if isinstance(value, str):
        value = re.split(r"[\s,+]+", value.strip())
    langs = []
    for v in value:
        v = v.strip().lower()
        if not v:
            continue
        if v not in SUPPORTED:
            raise SystemExit(f"Unknown language '{v}'. Choose from: {', '.join(SUPPORTED)}")
        if v not in langs:
            langs.append(v)
    if "en" not in langs:
        langs.insert(0, "en")          # receipts always contain English / digits
    return langs


def codes(engine_key: str, langs: list[str]) -> list[str]:
    out = []
    for lang in langs:
        for c in SUPPORTED[lang][engine_key]:
            if c not in out:
                out.append(c)
    return out


def alternatives(engine_key: str, lang: str) -> list[str]:
    return SUPPORTED[lang][engine_key]


def script_regex(langs: list[str]):
    chars = "".join(SCRIPT_CHARS[l] for l in langs if l in SCRIPT_CHARS)
    return re.compile(f"[{chars}]") if chars else None
