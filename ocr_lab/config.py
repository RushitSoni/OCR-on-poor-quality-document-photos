"""
Central configuration for the whole project.
Everything tunable lives here: paths, pipeline parameters (copied from your
original main.py), dataset settings, Groq (gold) settings and engine list.
"""
from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
RESULTS_DIR = BASE_DIR / "results"
LOG_DIR = BASE_DIR / "logs"

# Optional .env file (GROQ_API_KEY=...)
try:
    from dotenv import load_dotenv

    load_dotenv(BASE_DIR / ".env")
except ImportError:  # python-dotenv is optional
    pass


# ==========================================
# LOGGING (same format as your original main.py)
# ==========================================
def setup_logging() -> None:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        handlers=[
            logging.FileHandler(LOG_DIR / "ocr_pipeline.log", encoding="utf-8"),
            logging.StreamHandler(),
        ],
        force=True,
    )


# ==========================================
# PIPELINE PARAMETERS (copied from main.py)
# ==========================================
@dataclass(frozen=True)
class PipelineParams:
    reference_width: int = 505            # width your params were tuned on
    # Stage 2
    manual_threshold: int = 180
    # Stage 3
    adaptive_block_size: int = 31
    adaptive_c: int = 10
    # Stage 4
    noise_sigma: float = 20.0
    noise_seed: int = 42
    # Stage 6
    known_tilt: float = -7.0
    # Stage 7
    detection_kernels: tuple = ((20, 2), (25, 2), (30, 2))
    # In your main.py Stage 8 used `filtered_boxes` left over from the LAST
    # loop iteration -> (30, 2). Now it is explicit:
    selected_kernel: tuple = (30, 2)
    # Stage 8
    x_padding: int = 5
    y_padding: int = 3
    # Stage 10
    confidence_threshold: float = 50.0    # 0-100 scale for ALL engines


PARAMS = PipelineParams()


# ==========================================
# DATASETS  (kept strictly separate everywhere)
# ==========================================
@dataclass(frozen=True)
class DatasetConfig:
    name: str
    scale_params: bool     # scale pixel parameters with image width?
    crop_upscale: int      # Stage 9 crop enlargement (your original: 3)
    debug_stages: bool     # save all stage_1..stage_8 diagnostic figures?
    apply_deskew: bool = False  # estimate+correct real skew (original: demo only)
    column_aware: bool = False  # read multi-column pages column by column
    flatten: bool = False       # find the receipt border and flatten first
    base: str = ""              # reuse images + gold of this other dataset
    clean: bool = False         # quality checks + fixes after flattening
    motion_deblur: bool = False  # undo straight motion blur after flattening (ocr_lab/motion_deblur.py)


DATASETS = {
    # Your 5 book pages + 3 negative samples: EXACT original parameters.
    "study5": DatasetConfig("study5", scale_params=False, crop_upscale=3,
                            debug_stages=True),
    # Receipt PDFs rasterised at 200 DPI (~1650 px wide): params scale up.
    "receipts": DatasetConfig("receipts", scale_params=True, crop_upscale=2,
                              debug_stages=False, column_aware=True),
    # Phone-photo test set: 10 originals + 10 defects of each (110 images).
    # column_aware=False: one receipt per photo, so item names and their
    # prices must stay on the same line.
    "receipt_test": DatasetConfig("receipt_test", scale_params=True, crop_upscale=2,
                                  debug_stages=False, column_aware=False),
    # Same 110 photos and gold, but flattened before OCR (compare with receipt_test).
    "receipt_flat": DatasetConfig("receipt_flat", scale_params=True, crop_upscale=2,
                                  debug_stages=False, flatten=True, base="receipt_test"),
    # Flattened AND cleaned (compare with receipt_flat).
    "receipt_clean": DatasetConfig("receipt_clean", scale_params=True, crop_upscale=2,
                                   debug_stages=False, flatten=True, clean=True,
                                   base="receipt_test"),
    # Same as receipt_clean + motion-blur removal. Only used for the blur_motion photos
    # (run_motion_pipeline.py); everything else keeps its receipt_clean result.
    "receipt_motion": DatasetConfig("receipt_motion", scale_params=True, crop_upscale=2,
                                    debug_stages=False, flatten=True, clean=True,
                                    motion_deblur=True, base="receipt_test"),
    # receipt_clean for every photo, receipt_motion for blur_motion photos (built by run_motion_pipeline.py).
    "receipt_combined": DatasetConfig("receipt_combined", scale_params=True, crop_upscale=2,
                                      debug_stages=False, flatten=True, clean=True,
                                      base="receipt_test"),
}


def base_dataset(name: str) -> str:
    """Dataset whose images and gold text `name` uses."""
    return DATASETS[name].base or name

# ---- Receipts dataset (Hugging Face) ----
HF_REPO = "prithivMLmods/Openpdf-MultiReceipt-1K"
RECEIPT_DPI = 200
RECEIPT_SEED = 42
RECEIPT_DEFAULT_N = 20
RECEIPT_DIR = DATA_DIR / "receipts"

# ---- Phone-photo test set (copy of your receipt_testset_hf folder) ----
RECEIPT_TEST_DIR = DATA_DIR / "receipt_test"    # manifest.csv + images/

# ---- Study-5 folders ----
STUDY_INPUT_DIR = DATA_DIR / "input"            # your existing 5 images
STUDY_NEGATIVE_DIR = DATA_DIR / "negatives"     # 3 generated negatives
HUMAN_GT_DIR = DATA_DIR / "ground_truth"        # optional human references
GOLD_DIR = DATA_DIR / "gold"                    # VLM gold (per dataset)
GOLD_OVERRIDE_DIR = DATA_DIR / "gold_override"  # optional manual fixes


# ==========================================
# GROQ VLM (gold labels)
# ==========================================
# Your test_vlm_groq.py used "qwen/qwen3.8-27b"; Groq's docs list
# "qwen/qwen3.8-27b". Override with env var if your ID is different.
GROQ_MODEL = os.getenv("GROQ_MODEL", "qwen/qwen3.8-27b")
GROQ_FALLBACK_MODEL = os.getenv(
    "GROQ_FALLBACK_MODEL", "meta-llama/llama-4-scout-17b-16e-instruct"
)
GROQ_MIN_INTERVAL_S = float(os.getenv("GROQ_MIN_INTERVAL_S", "4"))  # free-tier pacing
GROQ_MAX_RETRIES = 6
GROQ_MAX_TOKENS = 6000
NO_TEXT_TOKEN = "[NO_TEXT]"

GOLD_PROMPT = f"""
You are an OCR system.

Transcribe all visible text from this document image.

Instructions:
1. Preserve the original wording.
2. Preserve headings, paragraph order and line order (top to bottom, left to right).
3. Preserve punctuation and numbers exactly.
4. Do not summarize or explain.
5. Do not invent missing or unclear text.
6. Plain text only: no markdown, no tables, no code fences.
7. If the image contains NO readable text at all, return exactly: {NO_TEXT_TOKEN}
8. Return only the extracted document text.
"""

# ==========================================
# ENGINES
# ==========================================
ALL_ENGINES = ["tesseract", "easyocr", "paddleocr", "keras_ocr", "rapidocr"]
ALL_MODES = ["classical", "e2e"]
# classical = YOUR pipeline stages 1-8 (Otsu+dilate+contours+crops) then the
#             engine only RECOGNISES each crop (stage 9).
# e2e       = the engine's own detector + recognizer on the full page.

USE_GPU = os.getenv("OCR_USE_GPU", "0") == "1"

# OCR languages. ["en"] = old behaviour. More than one (e.g. ["en", "el", "zh"]) = multilingual run;
# the engines then save to their own folders (rapidocr_ml__e2e, ...). Set with
# `run_experiment.py ocr --langs en el zh` or the env var OCR_LANGS="en el zh". See engines/languages.py.
from .engines.languages import parse_langs  # noqa: E402

OCR_LANGS = parse_langs(None)
KERAS_CROP_STRATEGY = "pipeline"   # "pipeline" (detector+recognizer) | "recognizer"
PADDLE_REC_MODEL = None            # e.g. "en_PP-OCRv5_mobile_rec" (paddleocr 3.x)