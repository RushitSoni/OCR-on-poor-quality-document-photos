"""
Merge the per-engine rule results of one image into ONE answer per field, by voting.

Input : results/<dataset>/extraction/rules/<engine>/<image_id>.json   (already made by `rules`)
Output: results/<dataset>/extraction/rules/merge/<image_id>.json      (same layout, plus "votes")

Per field:
  1. every engine that found a value is a candidate; candidates that agree (same_value) form a cluster
  2. the cluster backed by MOST engines wins; a tie is broken by  engine prior x confidence
  3. confidence of the merged value
       agreed by k >= 2 engines : mean confidence, pushed up (k=2: 25 %, k=3: 40 % of the way to 1.0)
       one engine, others silent : own confidence x 0.8      (nothing confirms it)
       one engine, others differ  : own confidence x 0.5      (a real disagreement -> flagged)
       any losing cluster present : winner confidence x 0.8
  4. needs_review = confidence < threshold, as everywhere else

ENGINE_PRIOR comes from the field table in REPORT.md (which engine is strongest on which field);
it only breaks ties, the vote itself does not depend on it. Tune it, then re-run `evaluate`.
"""
from __future__ import annotations

import json
import logging
from pathlib import Path

from .extract_eval import same_value
from .extract_rules import FIELDS

logger = logging.getLogger(__name__)

DEFAULT_ENGINES = ("rapidocr", "paddleocr", "tesseract")
ENGINE_PRIOR = {            # field -> engine -> weight (default 0.8)
    "company": {"paddleocr": 1.0, "rapidocr": 0.9, "tesseract": 0.8},
    "date": {"rapidocr": 1.0, "tesseract": 0.9, "paddleocr": 0.8},
    "address": {"paddleocr": 1.0, "rapidocr": 0.9, "tesseract": 0.9},
    "total": {"paddleocr": 1.0, "rapidocr": 0.9, "tesseract": 0.7},
}
AGREE_BOOST = {2: 0.25, 3: 0.40, 4: 0.50, 5: 0.55}


def prior(field: str, engine: str) -> float:
    base = engine.removesuffix("_ml")           # multilingual variants share the prior
    return ENGINE_PRIOR.get(field, {}).get(base, 0.8)


def merge_field(field: str, cands: list[dict], threshold: float) -> dict:
    """cands: [{"engine", "value", "confidence"}]  (every engine, value may be None)."""
    valid = [c for c in cands if c["value"] is not None]
    if not valid:
        return {"value": None, "confidence": 0.0, "needs_review": True,
                "votes": {c["engine"]: None for c in cands}, "notes": ["no engine found a value"]}
    clusters: list[list[dict]] = []
    for c in sorted(valid, key=lambda c: -prior(field, c["engine"]) * c["confidence"]):
        for cl in clusters:
            if same_value(field, c["value"], cl[0]["value"]):
                cl.append(c)
                break
        else:
            clusters.append([c])

    def score(cl):
        return (len(cl), sum(prior(field, c["engine"]) * c["confidence"] for c in cl))

    clusters.sort(key=score, reverse=True)
    win = clusters[0]
    rep = max(win, key=lambda c: c["confidence"])          # the member's wording is kept
    k = len(win)
    notes = []
    if k >= 2:
        mean = sum(c["confidence"] for c in win) / k
        conf = mean + (1 - mean) * AGREE_BOOST.get(k, 0.55)
        notes.append(f"{k} of {len(cands)} engines agree")
    elif len(valid) == 1:
        conf = rep["confidence"] * 0.8
        notes.append(f"only {rep['engine']} found a value (no confirmation)")
    else:
        conf = rep["confidence"] * 0.5
        notes.append("engines disagree, no majority")
    if len(clusters) > 1:
        if k >= 2:
            conf *= 0.8
        notes.append("losing readings: " + "; ".join(
            f"{'/'.join(c['engine'] for c in cl)}={cl[0]['value']!r}" for cl in clusters[1:]))
    conf = round(min(0.99, max(0.0, conf)), 3)
    return {"value": rep["value"], "confidence": conf, "needs_review": conf < threshold,
            "votes": {c["engine"]: c["value"] for c in cands}, "notes": notes}


def merge_images(rules_root: Path, engines: list[str], threshold: float,
                 out_name: str = "merge") -> int:
    """Merge every image that at least one engine has a result for. -> number of images written."""
    per_engine = {}
    for e in engines:
        d = rules_root / e
        if not d.exists():
            logger.warning("no rules results for engine '%s' (%s) -> skipped in the merge", e, d)
            continue
        per_engine[e] = {p.stem: json.loads(p.read_text(encoding="utf-8")) for p in d.glob("*.json")}
    if len(per_engine) < 2:
        raise SystemExit(f"Need rules results of at least 2 engines in {rules_root} (found: "
                         f"{list(per_engine)}). Run `python run_extraction.py rules` first.")
    out = rules_root / out_name
    out.mkdir(parents=True, exist_ok=True)
    ids = sorted({i for r in per_engine.values() for i in r})
    for image_id in ids:
        res = {"image_id": image_id, "method": f"rules/{out_name}", "engines": list(per_engine)}
        for f in FIELDS:
            cands = [{"engine": e, "value": r[image_id][f]["value"], "confidence": r[image_id][f]["confidence"]}
                     for e, r in per_engine.items() if image_id in r]
            res[f] = merge_field(f, cands, threshold)
        (out / f"{image_id}.json").write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    logger.info("merge of %s -> %d images in %s", list(per_engine), len(ids), out)
    return len(ids)
