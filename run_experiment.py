"""
CLI for the multi-engine OCR study.

  python run_experiment.py setup
  python run_experiment.py gold    --dataset study5
  python run_experiment.py ocr     --dataset study5 --engines tesseract rapidocr
  python run_experiment.py analyze --dataset study5
  python run_experiment.py all     --dataset study5            (gold+ocr+analyze)

  # multilingual OCR (English + Greek + Chinese); results go to <engine>_ml__e2e, English results stay
  python run_experiment.py ocr --dataset receipt_clean --engines rapidocr paddleocr tesseract \\
         --modes e2e --langs en el zh

  python run_experiment.py all --dataset receipts --n-receipts 20
"""
from __future__ import annotations

import argparse
import logging

from ocr_lab import config
from ocr_lab.analysis import analyze
from ocr_lab.data_sources import get_items, make_negatives
from ocr_lab.engines.languages import parse_langs
from ocr_lab.gold import ensure_gold
from ocr_lab.runner import run_ocr

logger = logging.getLogger("run_experiment")


def main() -> None:
    config.setup_logging()
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["setup", "gold", "ocr", "analyze", "all"])
    ap.add_argument("--dataset", choices=list(config.DATASETS), default="study5")
    ap.add_argument("--engines", nargs="+", default=config.ALL_ENGINES,
                    choices=config.ALL_ENGINES)
    ap.add_argument("--modes", nargs="+", default=config.ALL_MODES, choices=config.ALL_MODES)
    ap.add_argument("--langs", nargs="+", default=None,
                    help="OCR languages, e.g. en el zh (default: English only; see ocr_lab/engines/languages.py)")
    ap.add_argument("--n-receipts", type=int, default=config.RECEIPT_DEFAULT_N)
    ap.add_argument("--limit", type=int, default=None, help="only first N images (smoke test)")
    ap.add_argument("--force", action="store_true", help="recompute even if cached")
    args = ap.parse_args()
    if args.langs:
        config.OCR_LANGS = parse_langs(args.langs)
        logger.info("OCR languages: %s", config.OCR_LANGS)

    if args.command == "setup":
        make_negatives(force=args.force)
        for d in (config.GOLD_DIR, config.RESULTS_DIR, config.LOG_DIR):
            d.mkdir(parents=True, exist_ok=True)
        logger.info("Setup done. Negatives in %s", config.STUDY_NEGATIVE_DIR)
        return

    if args.command == "analyze":
        analyze(args.dataset)
        return

    items = get_items(args.dataset, args.n_receipts)
    if args.limit:
        items = items[: args.limit]
    logger.info("Dataset '%s': %d images (%d positive, %d negative)", args.dataset,
                len(items), sum(i.split == "positive" for i in items),
                sum(i.split == "negative" for i in items))

    if args.command in ("gold", "all"):
        stats = ensure_gold(args.dataset, items, force=args.force)
        logger.info("Gold stats: %s", stats)
        if stats["stopped_daily_limit"]:
            logger.error("Groq daily limit hit - re-run later; cached gold is kept.")
    if args.command in ("ocr", "all"):
        run_ocr(args.dataset, items, args.engines, args.modes, force=args.force)
    if args.command == "all":
        analyze(args.dataset)


if __name__ == "__main__":
    main()