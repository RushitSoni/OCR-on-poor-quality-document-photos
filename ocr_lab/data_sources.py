"""
Dataset loaders. The two datasets are kept completely separate:

  study5   : your 5 book pages (data/input) + extra images in data/negatives
             (true no-text images named neg_*, and degraded pages: blur, noisy ...)
  receipts : random-but-reproducible subset of the HF Openpdf-MultiReceipt-1K PDFs
"""
from __future__ import annotations

import csv
import json
import logging
import random
import re
import urllib.parse
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from . import config

logger = logging.getLogger(__name__)
IMG_EXT = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def classify(image_id: str) -> tuple[str, str]:
    """-> (split, condition)
    neg_*                          -> ("negative", "no_text")   true no-text image
    other file in data/negatives/  -> ("positive", <its name>)  degraded page: blur, noisy ...
    everything else                -> ("positive", "clean")"""
    if image_id.startswith("neg_"):
        return "negative", "no_text"
    d = config.STUDY_NEGATIVE_DIR
    if d.exists() and any(p.stem == image_id for p in d.iterdir()):
        return "positive", image_id
    return "positive", "clean"


@dataclass
class Item:
    id: str
    path: Path
    split: str      # "positive" (has text) | "negative" (no text)
    dataset: str


# ------------------------------------------------------------------
# STUDY-5  (+ extra images in data/negatives)
# ------------------------------------------------------------------
def make_negatives(force: bool = False) -> list[Path]:
    """3 deterministic images that contain NO text (only used if the folder is empty)."""
    out_dir = config.STUDY_NEGATIVE_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = [out_dir / "neg_01_blank_paper.png",
             out_dir / "neg_02_ruled_lines_shapes.png",
             out_dir / "neg_03_noise_texture.png"]
    if all(p.exists() for p in paths) and not force:
        return paths
    H, W = 556, 505
    rng = np.random.default_rng(7)

    # 1) blank, slightly dirty paper with vignette
    paper = np.full((H, W, 3), (238, 243, 245), np.float32)          # BGR off-white
    yy, xx = np.mgrid[0:H, 0:W]
    vig = 1 - 0.12 * (((xx - W / 2) / (W / 2)) ** 2 + ((yy - H / 2) / (H / 2)) ** 2)
    paper = paper * vig[..., None] + rng.normal(0, 3, (H, W, 1))
    cv2.imwrite(str(paths[0]), np.clip(paper, 0, 255).astype(np.uint8))

    # 2) ruled notebook page + margin line + gray blobs/shapes (no letters)
    page = np.full((H, W, 3), 255, np.uint8)
    for y in range(60, H, 28):
        cv2.line(page, (0, y), (W, y), (230, 180, 120), 1)
    cv2.line(page, (70, 0), (70, H), (90, 90, 230), 2)
    cv2.rectangle(page, (120, 150), (300, 230), (160, 160, 160), -1)
    cv2.circle(page, (380, 330), 45, (110, 110, 110), -1)
    cv2.ellipse(page, (230, 450), (90, 30), 20, 0, 360, (200, 200, 200), -1)
    cv2.imwrite(str(paths[1]), page)

    # 3) speckle / dirty scan texture
    base = rng.normal(200, 25, (H, W)).astype(np.float32)
    base = cv2.GaussianBlur(base, (0, 0), 1.2)
    speck = rng.random((H, W))
    base[speck < 0.01] = 20
    base[speck > 0.995] = 255
    blobs = cv2.GaussianBlur(rng.normal(0, 60, (H, W)).astype(np.float32), (0, 0), 25)
    img = np.clip(base + blobs, 0, 255).astype(np.uint8)
    cv2.imwrite(str(paths[2]), cv2.cvtColor(img, cv2.COLOR_GRAY2BGR))
    logger.info("Generated %d negative images in %s", len(paths), out_dir)
    return paths


def study5_items() -> list[Item]:
    items = []
    for p in sorted(config.STUDY_INPUT_DIR.iterdir()):
        if p.suffix.lower() in IMG_EXT:
            items.append(Item(p.stem, p, "positive", "study5"))
    if not config.STUDY_NEGATIVE_DIR.exists() or not any(config.STUDY_NEGATIVE_DIR.iterdir()):
        make_negatives()                       # only when the folder is empty
    for p in sorted(config.STUDY_NEGATIVE_DIR.iterdir()):
        if p.suffix.lower() in IMG_EXT:
            items.append(Item(p.stem, p, classify(p.stem)[0], "study5"))
    return items


# ------------------------------------------------------------------
# RECEIPTS (Hugging Face)
# ------------------------------------------------------------------
def _list_receipt_pdfs() -> list[str]:
    cache = config.RECEIPT_DIR / "file_list.json"
    if cache.exists():
        return json.loads(cache.read_text())
    try:
        from huggingface_hub import list_repo_files

        files = list_repo_files(config.HF_REPO, repo_type="dataset")
    except Exception as exc:  # noqa: BLE001
        logger.warning("huggingface_hub listing failed (%s) -> trying REST API", exc)
        import requests

        r = requests.get(f"https://huggingface.co/api/datasets/{config.HF_REPO}", timeout=60)
        r.raise_for_status()
        files = [s["rfilename"] for s in r.json().get("siblings", [])]
    pdfs = sorted(f for f in files if f.startswith("datasets/") and f.lower().endswith(".pdf"))
    if not pdfs:
        raise RuntimeError("No PDFs found in the dataset listing.")
    config.RECEIPT_DIR.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps(pdfs))
    logger.info("Receipt dataset lists %d PDFs", len(pdfs))
    return pdfs


def _download(remote_path: str, dest: Path) -> None:
    import requests

    url = (f"https://huggingface.co/datasets/{config.HF_REPO}/resolve/main/"
           f"{urllib.parse.quote(remote_path)}")
    r = requests.get(url, timeout=120)
    r.raise_for_status()
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(r.content)


def _rasterize(pdf: Path, png: Path, dpi: int) -> None:
    import fitz  # PyMuPDF

    with fitz.open(pdf) as doc:
        pix = doc[0].get_pixmap(dpi=dpi, alpha=False)   # first page only
        png.parent.mkdir(parents=True, exist_ok=True)
        pix.save(str(png))


def receipt_items(n: int, seed: int = config.RECEIPT_SEED) -> list[Item]:
    """Reproducible subset. Shuffle-then-take-first-n => raising n later keeps
    all earlier images (so cached gold + OCR results stay valid)."""
    pdfs = _list_receipt_pdfs()
    order = pdfs[:]
    random.Random(seed).shuffle(order)
    chosen = order[:n]

    pdf_dir, img_dir = config.RECEIPT_DIR / "pdf", config.RECEIPT_DIR / "images"
    items = []
    for remote in chosen:
        m = re.search(r"\((\d+)\)", remote)
        rid = f"receipt_{int(m.group(1)):04d}" if m else Path(remote).stem.replace(" ", "_")
        pdf, png = pdf_dir / f"{rid}.pdf", img_dir / f"{rid}.png"
        try:
            if not pdf.exists():
                logger.info("Downloading %s", remote)
                _download(remote, pdf)
            if not png.exists():
                _rasterize(pdf, png, config.RECEIPT_DPI)
        except Exception as exc:  # noqa: BLE001
            logger.error("Skipping %s: %s", remote, exc)
            continue
        items.append(Item(rid, png, "positive", "receipts"))
    return items


# ------------------------------------------------------------------
# RECEIPT TEST SET (phone photos: originals + damaged copies)
# ------------------------------------------------------------------
def receipt_test_info() -> dict[str, dict]:
    """image_id -> {file, condition, source}, read from manifest.csv.

    In the manifest "negative" means a DAMAGED copy of a receipt. It still has
    text, so for this pipeline it is a text image, grouped by defect type."""
    manifest = config.RECEIPT_TEST_DIR / "manifest.csv"
    if not manifest.exists():
        raise FileNotFoundError(f"{manifest} not found - copy your receipt_testset_hf "
                                f"folder contents into {config.RECEIPT_TEST_DIR}")
    with open(manifest, newline="", encoding="utf-8-sig") as f:
        return {r["id"]: {"file": r["file"], "condition": r["category"],
                          "source": r["source_positive"]} for r in csv.DictReader(f)}


def receipt_test_items(dataset: str = "receipt_test") -> list[Item]:
    items = []
    for image_id, info in receipt_test_info().items():
        path = config.RECEIPT_TEST_DIR / info["file"]
        if not path.exists():
            raise FileNotFoundError(f"Listed in manifest.csv but missing: {path}")
        items.append(Item(image_id, path, "positive", dataset))
    return items


def get_items(dataset: str, n_receipts: int = config.RECEIPT_DEFAULT_N) -> list[Item]:
    if dataset == "study5":
        return study5_items()
    if dataset == "receipts":
        return receipt_items(n_receipts)
    if config.base_dataset(dataset) == "receipt_test":
        return receipt_test_items(dataset)
    raise ValueError(f"Unknown dataset: {dataset}")