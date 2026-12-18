"""
Compare every image of a receipt set (1 original "pos_XX" + its 10 damaged copies = 11 images)
to the ORIGINAL pos image of that set.

REFERENCE = the VLM JSON of the pos image of the set (from `run_extraction.py vlm`).
            No separate gold run. Fields the reference left empty (null) are skipped.
Methods   = rules on each OCR engine, and the VLM itself.
            The VLM's own pos image is the reference, so it is not scored against itself.

Columns:
  accuracy           correct / all
  flagged            share of fields flagged needs_review (confidence < threshold)
  accuracy_unflagged accuracy of the fields that were NOT flagged
  silent_errors      wrong AND not flagged
  wrong_flagged      share of the wrong fields that were flagged
Scores = agreement with the VLM reading of the original, not true accuracy.
"""
from __future__ import annotations

import csv
import json
import re
from pathlib import Path

from rapidfuzz import fuzz

FIELDS = ("company", "date", "address", "total")


def _norm(s) -> str:
    return re.sub(r"[^a-z0-9\u00c0-\uffff]+", " ", str(s).lower()).strip()


def same_value(field: str, a, b) -> bool:
    if a is None or b is None:
        return a is None and b is None
    if field == "total":
        return abs(float(a) - float(b)) < 0.01
    if field == "date":
        return str(a) == str(b)
    return fuzz.token_set_ratio(_norm(a), _norm(b)) >= (80 if field == "company" else 75)


def load_json_dir(folder: Path) -> dict:
    return {p.stem: json.loads(p.read_text(encoding="utf-8")) for p in folder.glob("*.json")}


def _cases(name: str, results: dict, refs: dict, info: dict, threshold: float):
    """yields (source_id, field, right, flagged) for every comparable field."""
    for image_id, res in results.items():
        src = info[image_id]["source"]
        ref = refs.get(src)
        if ref is None or (name == "vlm" and image_id == src):
            continue
        for g in FIELDS:
            if ref[g]["value"] is None:
                continue
            p = res[g]
            yield (src, g, same_value(g, p["value"], ref[g]["value"]), p["confidence"] < threshold)


def _row(cases: list) -> dict:
    n = len(cases)
    unfl = [c for c in cases if not c[3]]
    wrong = [c for c in cases if not c[2]]
    return {"n": n, "accuracy": round(sum(c[2] for c in cases) / n, 3),
            "flagged": round(sum(c[3] for c in cases) / n, 3),
            "accuracy_unflagged": round(sum(c[2] for c in unfl) / len(unfl), 3) if unfl else "",
            "silent_errors": sum(not c[3] for c in wrong),
            "wrong_flagged": round(sum(c[3] for c in wrong) / len(wrong), 3) if wrong else ""}


def evaluate(methods: dict, refs: dict, info: dict, threshold: float) -> tuple[list, list]:
    """-> (summary rows per method x field, per-set accuracy rows per method x receipt set)"""
    summary, by_set = [], []
    for name, results in methods.items():
        cases = list(_cases(name, results, refs, info, threshold))
        for f in (*FIELDS, "ALL"):
            sel = [c for c in cases if f == "ALL" or c[1] == f]
            if sel:
                summary.append({"method": name, "field": f, **_row(sel)})
        for src in sorted({c[0] for c in cases}):
            sel = [c for c in cases if c[0] == src]
            by_set.append({"method": name, "set": src, "n": len(sel),
                           "accuracy": round(sum(c[2] for c in sel) / len(sel), 3),
                           "flagged": round(sum(c[3] for c in sel) / len(sel), 3)})
    return summary, by_set


def _write_csv(path: Path, rows: list[dict]) -> None:
    with open(path, "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def _md(rows: list[dict]) -> list[str]:
    keys = list(rows[0])
    return (["| " + " | ".join(keys) + " |", "|" + "---|" * len(keys)]
            + ["| " + " | ".join(str(r[k]) for k in keys) + " |" for r in rows])


def write_report(out_dir: Path, summary: list, by_set: list, threshold: float) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    _write_csv(out_dir / "summary.csv", summary)
    _write_csv(out_dir / "by_set.csv", by_set)
    sets = sorted({r["set"] for r in by_set})
    names = sorted({r["method"] for r in by_set})
    acc = {(r["method"], r["set"]): r["accuracy"] for r in by_set}
    pivot = [{"set": s, **{m: acc.get((m, s), "") for m in names}} for s in sets]
    (out_dir / "REPORT.md").write_text(
        "# Field extraction: rules + layout vs VLM JSON\n\n"
        "Each set = 1 original (pos_XX) + its 10 damaged copies, all compared to the VLM reading "
        "of the original pos image. Scores are agreement with that reading, not true accuracy.\n"
        f"A field is flagged for review when confidence < {threshold}.\n\n"
        "## Per method and field\n\n" + "\n".join(_md(summary)) +
        "\n\n## Accuracy per receipt set\n\n" + "\n".join(_md(pivot)) + "\n", encoding="utf-8")
