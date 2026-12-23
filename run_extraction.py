"""
Field extraction: company, date, address, total  ->  JSON with a confidence per field,
low-confidence fields flagged "needs_review" (never guessed).

Two approaches, kept separate so they can be compared:
  A  rules + layout position on the OCR lines of every engine
  B  prompting the Groq VLM for JSON

  python run_extraction.py rules       # A for every engine (receipt_clean = flattened + cleaned)
  python run_extraction.py merge       # A+ : vote between engines (rapidocr + paddleocr + tesseract)
  python run_extraction.py vlm         # B on the 110 receipt_clean images (Groq, cached, pos_XX first)
  python run_extraction.py evaluate    # every image vs the VLM reading of its set's original pos image
  python run_extraction.py rules merge evaluate     # several commands in one go, in this order
  python run_extraction.py merge --engines rapidocr_ml paddleocr_ml tesseract_ml    # multilingual OCR runs

Output: results/<dataset>/extraction/rules/<engine>/<image_id>.json
        results/<dataset>/extraction/vlm/<image_id>.json
        results/<dataset>/extraction/REPORT.md + summary.csv
"""
from __future__ import annotations

import argparse
import json
import logging

from ocr_lab import config
from ocr_lab.data_sources import receipt_test_info
from ocr_lab.extract_eval import evaluate, load_json_dir, write_report
from ocr_lab.extract_merge import DEFAULT_ENGINES, merge_images
from ocr_lab.extract_rules import FIELDS, Line, extract_fields
from ocr_lab.extract_vlm import REVIEW_THRESHOLD, vlm_extract
from ocr_lab.gold import DailyLimitReached

logger = logging.getLogger("run_extraction")
DATASET = "receipt_combined"          # flattened + cleaned photos only


def image_path(dataset: str, image_id: str, info: dict):
    cfg = config.DATASETS[dataset]
    folder = "cleaned" if cfg.clean else "flattened" if cfg.flatten else None
    if folder:
        hits = sorted((config.RESULTS_DIR / dataset / folder).glob(f"{image_id}.*"))
        if hits:
            return hits[0]
    return config.RECEIPT_TEST_DIR / info[image_id]["file"]


def run_rules(info: dict, threshold: float) -> None:
    for ds in [DATASET]:
        pred_root = config.RESULTS_DIR / ds / "predictions"
        for eng_dir in sorted(pred_root.glob("*__e2e")):
            engine = eng_dir.name.split("__")[0]
            out = config.RESULTS_DIR / ds / "extraction" / "rules" / engine
            out.mkdir(parents=True, exist_ok=True)
            for image_id in info:
                p = eng_dir / image_id / "result.json"
                if not p.exists():
                    continue
                recs = json.loads(p.read_text(encoding="utf-8")).get("regions", [])
                found = extract_fields([Line.from_record(r) for r in recs if (r.get("text") or "").strip()])
                res = {"image_id": image_id, "method": f"rules/{engine}"}
                for f in FIELDS:
                    c = found[f]["confidence"]
                    res[f] = {"value": found[f]["value"], "confidence": c, "needs_review": c < threshold}
                (out / f"{image_id}.json").write_text(
                    json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
            logger.info("rules %s / %s done", ds, engine)


def run_merge(engines: list[str], threshold: float) -> None:
    root = config.RESULTS_DIR / DATASET / "extraction" / "rules"
    ml = all(e.endswith("_ml") for e in engines)         # multilingual runs get their own folder
    merge_images(root, engines, threshold, out_name="merge_ml" if ml else "merge")


def run_vlm(dataset: str, info: dict) -> None:
    out = config.RESULTS_DIR / dataset / "extraction" / "vlm"
    for image_id in info:
        try:
            vlm_extract(image_path(dataset, image_id, info), image_id, out / f"{image_id}.json")
        except DailyLimitReached as exc:
            logger.error("Groq daily limit reached (%s). Re-run later; cache is kept.", exc)
            return


def run_evaluate(dataset: str, info: dict, threshold: float) -> None:
    root = config.RESULTS_DIR / dataset / "extraction"
    vlm = load_json_dir(root / "vlm") if (root / "vlm").exists() else {}
    refs = {src: vlm[src] for src in {v["source"] for v in info.values()} if src in vlm}
    if not refs:
        raise SystemExit("No VLM results yet: run `python run_extraction.py vlm` first.")
    methods = {f"rules/{d.name}": load_json_dir(d) for d in sorted((root / "rules").glob("*")) if d.is_dir()}
    methods["vlm"] = vlm
    summary, by_set = evaluate(methods, refs, info, threshold)
    write_report(root, summary, by_set, threshold)
    logger.info("report -> %s", root / "REPORT.md")


def main() -> None:
    config.setup_logging()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", nargs="+", choices=["rules", "vlm", "merge", "evaluate"])
    ap.add_argument("--threshold", type=float, default=REVIEW_THRESHOLD)
    ap.add_argument("--engines", nargs="+", default=list(DEFAULT_ENGINES),
                    help="engines to vote between in `merge` (folder names under extraction/rules/)")
    a = ap.parse_args()
    info = receipt_test_info()

    for command in a.command:
        if command == "rules":
            run_rules(info, a.threshold)
        elif command == "vlm":
            run_vlm(DATASET, info)
        elif command == "merge":
            run_merge(a.engines, a.threshold)
        else:
            run_evaluate(DATASET, info, a.threshold)


if __name__ == "__main__":
    main()
