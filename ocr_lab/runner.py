"""
Orchestration of your pipeline:

  PREPARE (engine independent, done once per image)
      stage 0 load -> 1..6 diagnostics (optional) -> 7 detect -> 8 crop
  RECOGNISE (per engine, per mode)
      classical : stage 9 = engine recognises each crop of stage 8
      e2e       : engine's own detector + recogniser on the full page
  stage 10 postprocess  (same code for every engine/mode)
  stage 11 evaluation   (see analysis.py - computed from saved predictions)

Everything is saved under results/<dataset>/ so datasets never mix.
"""
from __future__ import annotations

import csv
import json
import logging
import re
import time
from pathlib import Path

import cv2

from . import border, clean, config, stages
from .config import DATASETS, PARAMS, RESULTS_DIR
from .data_sources import Item
from .engines import group_into_lines, load_engine
from .motion_deblur import remove_motion_blur
from .layout import assign_columns, reorder_records_by_column
from .postprocess import postprocess

logger = logging.getLogger(__name__)


def natural_key(path: Path):
    return [int(p) if p.isdigit() else p.lower() for p in re.split(r"(\d+)", path.name)]


# ------------------------------------------------------------------
# LOAD (+ flattening and cleaning when the dataset asks)
# ------------------------------------------------------------------
def load_image(item: Item):
    """-> (image, border_info). Without a confident border the photo is kept as is."""
    image = stages.stage0_load(item.path)
    if not DATASETS[item.dataset].flatten:
        return image, None
    t0 = time.time()
    quad, info = border.find_receipt(image)
    if quad is not None:
        image = border.flatten(image, quad)
        info["corners"] = [[round(float(x), 1), round(float(y), 1)] for x, y in quad]
    if DATASETS[item.dataset].motion_deblur:
        image, info["motion"] = remove_motion_blur(image)
    if DATASETS[item.dataset].clean:
        image, info["quality"], info["fixes"] = clean.clean_image(image)
    info["time_s"] = round(time.time() - t0, 3)

    # saved once, so you can open it and SEE what the OCR engine received
    folder = "cleaned" if DATASETS[item.dataset].clean else "flattened"
    out = RESULTS_DIR / item.dataset / folder / f"{item.id}.jpg"
    if not out.exists():
        out.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out), image, [cv2.IMWRITE_JPEG_QUALITY, 95])
    return image, info


# ------------------------------------------------------------------
# PREPARE: stages 0-8
# ------------------------------------------------------------------
def prepare_item(item: Item, force: bool = False) -> dict:
    cfg = DATASETS[item.dataset]
    out = RESULTS_DIR / item.dataset / "prepared" / item.id
    meta_path = out / "prep_meta.json"
    if meta_path.exists() and not force:
        return json.loads(meta_path.read_text())

    out.mkdir(parents=True, exist_ok=True)
    t_start = time.time()
    image, _ = load_image(item)
    gray = stages.stage1_grayscale(image, None)
    s = stages.pixel_scale(gray.shape[1], PARAMS, cfg.scale_params)

    diag, t_diag = {}, 0.0
    if cfg.debug_stages:                       # stages 1-6 (learning experiments)
        t_d = time.time()
        diag = stages.run_diagnostic_stages(image, gray, PARAMS, out)
        t_diag = time.time() - t_d             # NOT counted in the speed benchmark

    skew = 0.0
    if cfg.apply_deskew:                       # optional: really correct the page
        skew = stages.estimate_skew_angle(gray)
        gray = stages.rotate_image(gray, skew)

    boxes, info = stages.stage7_detect(gray, PARAMS, s, out, cfg.debug_stages)
    regions = stages.stage8_crop(gray, boxes, PARAMS, s, out / "text_crops",
                                 out if cfg.debug_stages else None)
    meta = {"image_id": item.id, "image_shape": list(image.shape), "param_scale": round(s, 3),
            "skew_applied": skew, "n_regions": len(regions), "detection": info,
            "diagnostics": diag, "diagnostics_time_s": round(t_diag, 3),
            "prep_time_s": round(time.time() - t_start - t_diag, 3)}
    meta_path.write_text(json.dumps(meta, indent=2))
    return meta


# ------------------------------------------------------------------
# RECOGNISE
# ------------------------------------------------------------------
def _recognise_classical(engine, item: Item) -> tuple[list[dict], float]:
    """Stage 9 on the crops saved by stage 8 (same as your original)."""
    cfg = DATASETS[item.dataset]
    crop_dir = RESULTS_DIR / item.dataset / "prepared" / item.id / "text_crops"
    files = sorted((p for p in crop_dir.iterdir() if p.suffix == ".png"), key=natural_key)
    boxes = {r["region_id"]: r["bbox"] for r in json.loads(
        (crop_dir.parent / "boxes.json").read_text())}
    records = []
    t0 = time.time()
    for index, path in enumerate(files, 1):
        crop = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if crop is None:
            continue
        enlarged = cv2.resize(crop, None, fx=cfg.crop_upscale, fy=cfg.crop_upscale,
                              interpolation=cv2.INTER_CUBIC)
        text, conf = engine.recognize_crop(enlarged)
        region_id = int(re.search(r"(\d+)", path.stem).group(1))
        records.append({"region": index, "filename": path.name, "bbox": boxes.get(region_id),
                        "original_width": crop.shape[1], "original_height": crop.shape[0],
                        "enlarged_width": enlarged.shape[1],
                        "enlarged_height": enlarged.shape[0],
                        "text": text,
                        "confidence": None if conf is None else round(float(conf), 2)})
    return records, time.time() - t0


def _recognise_e2e(engine, item: Item, image) -> tuple[list[dict], float]:
    t0 = time.time()
    tokens = engine.read_page(image)
    if DATASETS[item.dataset].column_aware and tokens:
        cols = assign_columns([(t.x1, t.x2) for t in tokens], image.shape[1])
        lines = []
        for c in sorted(set(cols)):             # read column by column
            lines += group_into_lines([t for t, k in zip(tokens, cols) if k == c])
        for i, line in enumerate(lines, 1):
            line["region"] = i
    else:
        lines = group_into_lines(tokens)
    elapsed = time.time() - t0
    return [{"region": l["region"], "text": l["text"], "confidence": l["confidence"],
             "bbox": l["bbox"]} for l in lines], elapsed


def _page_width(item: Item) -> int:
    return stages.stage0_load(item.path).shape[1]


def run_one(engine, mode: str, item: Item, prep_meta: dict | None, force: bool) -> dict:
    out_dir = RESULTS_DIR / item.dataset / "predictions" / f"{engine.name}__{mode}" / item.id
    result_path = out_dir / "result.json"
    if result_path.exists() and not force:
        return json.loads(result_path.read_text(encoding="utf-8"))
    out_dir.mkdir(parents=True, exist_ok=True)

    result = {"image_id": item.id, "dataset": item.dataset, "split": item.split,
              "engine": engine.name, "mode": mode, "error": None}
    try:
        if mode == "classical":
            records, ocr_time = _recognise_classical(engine, item)
        else:
            image, border_info = load_image(item)
            result["border"] = border_info
            records, ocr_time = _recognise_e2e(engine, item, image)
        if DATASETS[item.dataset].column_aware:
            records = reorder_records_by_column(records, _page_width(item))
        cleaned, rejected, document = postprocess(records, PARAMS.confidence_threshold)
        confs = [r["confidence"] for r in cleaned if r["confidence"] is not None]
        result.update({
            "text": document,
            "text_raw": "\n".join(r["text"] for r in records if r["text"].strip()),
            "n_regions": len(records), "n_accepted": len(cleaned),
            "n_rejected": len(rejected),
            "mean_conf": round(sum(confs) / len(confs), 2) if confs else None,
            "ocr_time_s": round(ocr_time, 3),
            "prep_time_s": ((prep_meta or {}).get("prep_time_s", 0.0) if mode == "classical"
                            else (result.get("border") or {}).get("time_s", 0.0)),
            "regions": records})
        _write_stage_artifacts(out_dir, records, cleaned, document)
    except Exception as exc:  # noqa: BLE001  one bad image must not kill the batch
        logger.exception("FAILED %s | %s/%s", item.id, engine.name, mode)
        result.update({"error": f"{type(exc).__name__}: {exc}", "text": "", "text_raw": "",
                       "n_regions": 0, "n_accepted": 0, "n_rejected": 0, "mean_conf": None,
                       "ocr_time_s": None, "prep_time_s": None, "regions": []})
    result_path.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    return result


def _write_stage_artifacts(out_dir: Path, records, cleaned, document) -> None:
    """Same files your original stages 9-10 produced."""
    (out_dir / "recognized_text.txt").write_text(
        "".join(f"Region {r['region']:02d}\n{r['text']}\n\n" for r in records),
        encoding="utf-8")
    if records:
        fields = [k for k in records[0].keys() if k != "bbox"]
        with open(out_dir / "ocr_details.csv", "w", newline="", encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
            w.writeheader()
            w.writerows(records)
    with open(out_dir / "cleaned_regions.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["region", "recognized_text", "confidence"])
        w.writeheader()
        for r in cleaned:
            w.writerow({"region": r["region"], "recognized_text": r["text"],
                        "confidence": r["confidence"]})
    (out_dir / "reconstructed_document.txt").write_text(document, encoding="utf-8")


# ------------------------------------------------------------------
# PUBLIC ENTRY
# ------------------------------------------------------------------
def run_ocr(dataset: str, items: list[Item], engines: list[str], modes: list[str],
            force: bool = False) -> None:
    preps: dict[str, dict] = {}
    if "classical" in modes:
        for i, item in enumerate(items, 1):
            logger.info("[prepare %d/%d] %s", i, len(items), item.id)
            preps[item.id] = prepare_item(item, force)

    for name in engines:
        engine = load_engine(name)
        if engine is None:
            continue
        for mode in modes:
            logger.info("===== %s | %s | %s =====", dataset, name, mode)
            for i, item in enumerate(items, 1):
                res = run_one(engine, mode, item, preps.get(item.id), force)
                logger.info("[%s/%s %d/%d] %-22s regions=%s time=%ss%s",
                            name, mode, i, len(items), item.id, res.get("n_regions"),
                            res.get("ocr_time_s"),
                            f" ERROR={res['error']}" if res.get("error") else "")