"""
Stage 2 check: how well is the receipt border found? (no OCR engine needed)

  python eval_border.py

Writes to results/border/:
  iou.csv          one row per image
  <image_id>.jpg   GREEN = true border, RED = detected border
"""
import csv
import json
import time

import cv2
import numpy as np
import pandas as pd

from ocr_lab import config
from ocr_lab.border import find_receipt


def iou(a, b) -> float:
    a, b = a.astype(np.float32), b.astype(np.float32)
    inter, _ = cv2.intersectConvexConvex(a, b)
    return inter / (cv2.contourArea(a) + cv2.contourArea(b) - inter + 1e-9)


def main() -> None:
    data, out = config.RECEIPT_TEST_DIR, config.RESULTS_DIR / "border"
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    with open(data / "manifest.csv", newline="", encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            img = cv2.imdecode(np.fromfile(str(data / r["file"]), np.uint8), cv2.IMREAD_COLOR)
            t0 = time.time()
            quad, info = find_receipt(img)
            seconds = time.time() - t0
            truth = np.array(json.loads(r["corners_json"]), np.float32)
            h, w = img.shape[:2]
            full = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
            rows.append({"id": r["id"], "condition": r["category"], "found": quad is not None,
                         "iou": iou(quad if quad is not None else full, truth),
                         "score": info["score"], "method": info["method"], "time_s": seconds})
            cv2.polylines(img, [truth.astype(int)], True, (0, 255, 0), 6)
            if quad is not None:
                cv2.polylines(img, [quad.astype(int)], True, (0, 0, 255), 6)
            cv2.imwrite(str(out / f"{r['id']}.jpg"),
                        cv2.resize(img, None, fx=0.35, fy=0.35))

    df = pd.DataFrame(rows)
    df.to_csv(out / "iou.csv", index=False)
    table = df.groupby("condition").agg(
        images=("iou", "size"), border_found=("found", "sum"),
        iou_mean=("iou", "mean"), iou_min=("iou", "min"))
    print(table.round(3).to_string())
    print(f"\nIoU >= 0.9: {(df.iou >= 0.9).sum()} / {len(df)}  |  mean {df.iou.mean():.3f}")


if __name__ == "__main__":
    main()
