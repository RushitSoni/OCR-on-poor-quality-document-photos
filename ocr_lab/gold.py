"""
Gold labels from a Groq VLM (free tier).

* Results are cached on disk -> re-running never re-spends your free quota.
* Free-tier pacing + automatic retry on 429; stops cleanly on DAILY limits.
* Optional manual override: put a fixed transcript in data/gold_override/<id>.txt
* Images named neg_* (study5) are true no-text images: gold is EMPTY by construction;
  the VLM answer is stored only as a sanity check.
* Every other image (including blur / noisy / low_contrast) is scored against its OWN gold.
"""
from __future__ import annotations

import base64
import json
import logging
import os
import re
import time
from pathlib import Path

import cv2
import numpy as np

from . import config
from .data_sources import Item, classify, receipt_test_info

logger = logging.getLogger(__name__)

_last_call = 0.0
_send_reasoning_flag = True      # flipped off if the model rejects the parameter


class DailyLimitReached(RuntimeError):
    pass


# ------------------------------------------------------------------
def encode_image(path: Path, max_side: int = 2000, max_bytes: int = 3_000_000) -> str:
    """Return a data-URL. Groq base64 images are limited to ~4 MB."""
    img = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)
    h, w = img.shape[:2]
    if max(h, w) > max_side:
        f = max_side / max(h, w)
        img = cv2.resize(img, None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".png", img)
    mime = "image/png"
    quality = 92
    while (not ok or len(buf) > max_bytes) and quality >= 50:
        ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, quality])
        mime = "image/jpeg"
        quality -= 10
    return f"data:{mime};base64,{base64.b64encode(buf.tobytes()).decode()}"


def clean_vlm_text(text: str) -> str:
    text = re.sub(r"<think>.*?</think>", "", text or "", flags=re.DOTALL)
    text = re.sub(r"^```[a-zA-Z]*\n?|\n?```$", "", text.strip())
    text = text.strip()
    if config.NO_TEXT_TOKEN in text:
        return ""
    return text


# ------------------------------------------------------------------
def _pace() -> None:
    global _last_call
    wait = config.GROQ_MIN_INTERVAL_S - (time.time() - _last_call)
    if wait > 0:
        time.sleep(wait)
    _last_call = time.time()


def _retry_delay(exc: Exception, attempt: int) -> float:
    msg = str(exc)
    m = re.search(r"try again in (?:(\d+)m)?(?:(\d+(?:\.\d+)?)s)?", msg)
    if m and (m.group(1) or m.group(2)):
        return float(m.group(1) or 0) * 60 + float(m.group(2) or 0) + 1
    return min(60.0, 5.0 * 2 ** attempt)


def call_vlm(client, model: str, data_url: str) -> tuple[str, dict]:
    global _send_reasoning_flag
    from groq import BadRequestError, RateLimitError

    for attempt in range(config.GROQ_MAX_RETRIES):
        _pace()
        kwargs = dict(
            model=model, temperature=0, max_completion_tokens=config.GROQ_MAX_TOKENS,
            messages=[{"role": "user", "content": [
                {"type": "text", "text": config.GOLD_PROMPT},
                {"type": "image_url", "image_url": {"url": data_url}}]}])
        if _send_reasoning_flag and model.startswith("qwen/"):
            kwargs["reasoning_effort"] = "none"     # skip long "thinking" output
        try:
            resp = client.chat.completions.create(**kwargs)
            usage = {"prompt_tokens": getattr(resp.usage, "prompt_tokens", None),
                     "completion_tokens": getattr(resp.usage, "completion_tokens", None)}
            return resp.choices[0].message.content or "", usage
        except RateLimitError as exc:
            msg = str(exc).lower()
            if "per day" in msg or "tpd" in msg or "rpd" in msg:
                raise DailyLimitReached(str(exc)) from exc
            delay = _retry_delay(exc, attempt)
            logger.warning("Groq 429 -> waiting %.0fs (attempt %d)", delay, attempt + 1)
            time.sleep(delay)
        except BadRequestError as exc:
            if "reasoning" in str(exc).lower() and _send_reasoning_flag:
                logger.warning("Model rejects reasoning_effort -> retrying without it")
                _send_reasoning_flag = False
                continue
            raise
    raise RuntimeError("Groq: retries exhausted")


# ------------------------------------------------------------------
def gold_paths(dataset: str, image_id: str) -> tuple[Path, Path]:
    d = config.GOLD_DIR / dataset
    d.mkdir(parents=True, exist_ok=True)
    return d / f"{image_id}.txt", d / f"{image_id}.json"


def load_gold(dataset: str, image_id: str) -> str | None:
    """Gold text for evaluation, or None if no gold exists yet."""
    dataset = config.base_dataset(dataset)
    if dataset == "study5" and classify(image_id)[0] == "negative":
        return ""                       # true no-text image
    if dataset == "receipt_test":
        info = receipt_test_info().get(image_id)
        if info is None:
            return ""                   # not in manifest = no-text image
        image_id = info["source"]       # damaged copy -> its original's text
    override = config.GOLD_OVERRIDE_DIR / f"{image_id}.txt"
    if override.exists():
        return override.read_text(encoding="utf-8")
    txt, _ = gold_paths(dataset, image_id)
    return txt.read_text(encoding="utf-8") if txt.exists() else None


def ensure_gold(dataset: str, items: list[Item], force: bool = False) -> dict:
    """Create (or reuse cached) VLM gold for every item."""
    dataset = config.base_dataset(dataset)
    api_key = os.getenv("GROQ_API_KEY")
    client = None
    stats = {"cached": 0, "created": 0, "failed": 0, "stopped_daily_limit": False}

    if dataset == "receipt_test":
        # Only the originals are transcribed; damaged copies reuse that text.
        info = receipt_test_info()
        items = [i for i in items if i.id in info and info[i.id]["source"] == i.id]

    for item in items:
        txt_path, meta_path = gold_paths(dataset, item.id)
        if txt_path.exists() and not force:
            stats["cached"] += 1
            continue
        if client is None:
            if not api_key:
                raise ValueError("GROQ_API_KEY not set (env var or .env file).")
            from groq import Groq

            client = Groq(api_key=api_key)

        data_url = encode_image(item.path)
        used_model, text, usage, t0 = None, None, {}, time.time()
        for model in (config.GROQ_MODEL, config.GROQ_FALLBACK_MODEL):
            try:
                text, usage = call_vlm(client, model, data_url)
                used_model = model
                break
            except DailyLimitReached as exc:
                logger.error("Groq DAILY limit reached: %s", exc)
                stats["stopped_daily_limit"] = True
                return stats
            except Exception as exc:  # noqa: BLE001
                logger.warning("Gold %s failed with %s: %s", item.id, model, exc)
        if text is None:
            stats["failed"] += 1
            continue

        cleaned = clean_vlm_text(text)
        txt_path.write_text(cleaned, encoding="utf-8")
        meta = {"image_id": item.id, "split": item.split, "model": used_model,
                "usage": usage, "seconds": round(time.time() - t0, 2),
                "vlm_chars": len(cleaned), "raw_response": text}
        if item.split == "negative" and re.search(r"[A-Za-z0-9]", cleaned):
            meta["warning"] = "VLM claims text on a negative image - inspect it!"
            logger.warning("Negative %s: VLM returned text: %r", item.id, cleaned[:80])
        meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
        stats["created"] += 1
        logger.info("Gold %-22s | %s | %d chars", item.id, used_model, len(cleaned))
    return stats