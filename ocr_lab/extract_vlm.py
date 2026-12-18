"""
Field extraction, approach B: prompt the Groq VLM for JSON.

Same output shape as the rules extractor:
  {"company"|"date"|"address"|"total": {"value", "confidence" 0-1, "needs_review"}}
The confidence is the one the VLM reports for itself (0 when the value is null).

Results are cached on disk, so re-running never spends free-tier quota twice.
"""
from __future__ import annotations

import json
import logging
import os
import re
import time
from pathlib import Path

from . import config
from .gold import DailyLimitReached, _pace, _retry_delay, encode_image

logger = logging.getLogger(__name__)

REVIEW_THRESHOLD = 0.70
FIELDS = ("company", "date", "address", "total")

FIELD_PROMPT = """You extract data from a photo of a receipt.
Return ONLY one JSON object (no markdown, no explanation) with exactly these keys:
{"company": string|null, "date": "YYYY-MM-DD"|null, "address": string|null, "total": number|null,
 "confidence": {"company": 0-1, "date": 0-1, "address": 0-1, "total": 0-1}}

Rules:
- company: merchant / store name as printed at the top.
- address: the merchant's street address (street, postcode, city) on one line.
- date: date of purchase as ISO YYYY-MM-DD. If day/month order is ambiguous, decide from the merchant's country.
- total: final amount paid, including tax, as a number with a dot as decimal separator, no currency symbol.
- Use null for any field that is missing, unreadable or that you are not sure about. Never guess.
- confidence: your honest probability (0-1) that the value is exactly right; 0 for null fields.
"""


def _parse_json(text: str) -> dict | None:
    text = re.sub(r"<think>.*?</think>", "", text or "", flags=re.DOTALL)
    m = re.search(r"\{.*\}", text, flags=re.DOTALL)
    if not m:
        return None
    try:
        return json.loads(m.group(0))
    except json.JSONDecodeError:
        return None


def _fields(d: dict) -> dict:
    conf = d.get("confidence") if isinstance(d.get("confidence"), dict) else {}
    out = {}
    for f in FIELDS:
        v = d.get(f)
        if isinstance(v, str):
            v = v.strip() or None
        if f == "total" and v is not None:
            try:
                v = round(float(str(v).replace(",", ".")), 2)
            except ValueError:
                v = None
        if f == "date" and v is not None and not re.fullmatch(r"\d{4}-\d{2}-\d{2}", str(v)):
            v = None
        try:
            c = max(0.0, min(1.0, float(conf.get(f, 0.5))))
        except (TypeError, ValueError):
            c = 0.5
        c = c if v is not None else 0.0
        out[f] = {"value": v, "confidence": round(c, 3), "needs_review": c < REVIEW_THRESHOLD}
    return out


def _call(client, model: str, data_url: str) -> str:
    from groq import BadRequestError, RateLimitError

    for attempt in range(config.GROQ_MAX_RETRIES):
        _pace()
        kw = dict(model=model, temperature=0, max_completion_tokens=1500,
                  messages=[{"role": "user", "content": [
                      {"type": "text", "text": FIELD_PROMPT},
                      {"type": "image_url", "image_url": {"url": data_url}}]}])
        if model.startswith("qwen/"):
            kw["reasoning_effort"] = "none"
        try:
            return client.chat.completions.create(**kw).choices[0].message.content or ""
        except RateLimitError as exc:
            msg = str(exc).lower()
            if "per day" in msg or "tpd" in msg or "rpd" in msg:
                raise DailyLimitReached(str(exc)) from exc
            time.sleep(_retry_delay(exc, attempt))
        except BadRequestError as exc:
            if "reasoning" in str(exc).lower() and "reasoning_effort" in kw:
                kw.pop("reasoning_effort")
                continue
            raise
    raise RuntimeError("Groq: retries exhausted")


_client = None


def vlm_extract(image_path: Path, image_id: str, cache_path: Path) -> dict | None:
    """Fields for one image (cached). None if the VLM could not answer."""
    global _client
    if cache_path.exists():
        return json.loads(cache_path.read_text(encoding="utf-8"))
    if _client is None:
        if not os.getenv("GROQ_API_KEY"):
            raise ValueError("GROQ_API_KEY not set (env var or .env file).")
        from groq import Groq

        _client = Groq(api_key=os.getenv("GROQ_API_KEY"))
    data_url = encode_image(image_path)
    for model in (config.GROQ_MODEL, config.GROQ_FALLBACK_MODEL):
        try:
            raw = _call(_client, model, data_url)
        except DailyLimitReached:
            raise
        except Exception as exc:  # noqa: BLE001
            logger.warning("VLM %s failed with %s: %s", image_id, model, exc)
            continue
        parsed = _parse_json(raw)
        if parsed is None:
            logger.warning("VLM %s: no JSON in answer from %s", image_id, model)
            continue
        res = {"image_id": image_id, "method": "vlm", "model": model, **_fields(parsed), "raw": raw}
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
        return res
    return None
