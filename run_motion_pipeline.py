"""
Motion-blur add-on: re-run ONLY the blur_motion photos with motion-blur removal, keep every other
result as it is, and build one combined result.

  python run_motion_pipeline.py --engines rapidocr paddleocr tesseract
  python run_motion_pipeline.py --engines rapidocr tesseract --langs en el zh     # multilingual runs
  python run_motion_pipeline.py --engines tesseract --limit 3          # smoke test

Steps
  1. OCR the blur_motion photos with motion-blur removal on      -> results/receipt_motion/
  2. combined = receipt_clean results, but blur_motion photos taken from step 1
                                                                 -> results/receipt_combined/
  3. the normal analysis on the combined results                 -> results/receipt_combined/analysis/REPORT.md
  4. print "before vs after" for blur_motion and for all photos

Needs receipt_clean to be computed first (python run_experiment.py ocr --dataset receipt_clean ...).
"""
from __future__ import annotations

import argparse
import shutil

import pandas as pd

from ocr_lab import config
from ocr_lab.analysis import analyze, build_metrics
from ocr_lab.data_sources import get_items
from ocr_lab.engines.languages import parse_langs
from ocr_lab.runner import run_ocr

SRC, NEW, OUT = "receipt_clean", "receipt_motion", "receipt_combined"


def is_motion(image_id: str) -> bool:
    return "blur_motion" in image_id


def combine(runs: list[str]) -> None:
    """Copy receipt_clean results, but take blur_motion photos from receipt_motion."""
    root = config.RESULTS_DIR
    for run in runs:                                                  # e.g. rapidocr__e2e
        for src_dir in (root / SRC / "predictions" / run).iterdir():
            use = NEW if is_motion(src_dir.name) and (root / NEW / "predictions" / run / src_dir.name).exists() else SRC
            dst = root / OUT / "predictions" / run / src_dir.name
            shutil.rmtree(dst, ignore_errors=True)
            shutil.copytree(root / use / "predictions" / run / src_dir.name, dst)
    for sub in ("cleaned",):                                          # images the OCR saw (for the viewer / extraction)
        for p in (root / SRC / sub).glob("*.jpg"):
            use = NEW if is_motion(p.stem) and (root / NEW / sub / p.name).exists() else SRC
            (root / OUT / sub).mkdir(parents=True, exist_ok=True)
            shutil.copy(root / use / sub / p.name, root / OUT / sub / p.name)


def main() -> None:
    config.setup_logging()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--engines", nargs="+", default=["tesseract"], choices=config.ALL_ENGINES)
    ap.add_argument("--modes", nargs="+", default=["e2e"], choices=config.ALL_MODES)
    ap.add_argument("--langs", nargs="+", default=None, help="e.g. en el zh (multilingual runs, saved as <engine>_ml)")
    ap.add_argument("--limit", type=int, default=None, help="only first N blur_motion photos (smoke test)")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    if args.langs:
        config.OCR_LANGS = parse_langs(args.langs)

    items = [i for i in get_items(NEW) if is_motion(i.id)][: args.limit]
    run_ocr(NEW, items, args.engines, args.modes, force=args.force)

    ml = "_ml" if args.langs and len(config.OCR_LANGS) > 1 else ""
    runs = [f"{e}{ml}__{m}" for e in args.engines for m in args.modes]
    combine(runs)
    analyze(OUT)

    before, _ = build_metrics(SRC)
    after, _ = build_metrics(OUT)
    key = ["engine", "mode"]
    both = lambda d: d[d["eval_type"] == "text"]                      # photos that have a gold text
    for name, pick in (("blur_motion photos", lambda d: both(d)[both(d)["condition"] == "blur_motion"]),
                       ("all photos with gold text", both)):
        a, b = pick(before).groupby(key)["cer"].mean(), pick(after).groupby(key)["cer"].mean()
        print(f"\nCER, {name}  (lower is better)\n" + pd.DataFrame({"before": a, "after": b, "change": b - a}).dropna().round(3).to_string())


if __name__ == "__main__":
    main()
