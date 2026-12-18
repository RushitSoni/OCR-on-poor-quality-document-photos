"""
Saves what image cleaning measured on every photo (blur, brightness, shade, skew,
width) and which fixes were applied, as one table:

  python export_quality.py            -> results/receipt_clean/quality.csv
"""
import json

import pandas as pd

from ocr_lab import config

root = config.RESULTS_DIR / "receipt_clean" / "predictions"
rows = {}
for f in sorted(root.glob("*__e2e/*/result.json")):
    border = json.loads(f.read_text(encoding="utf-8")).get("border") or {}
    if "quality" in border:              # same for every engine, keep one
        rows[f.parent.name] = {"image_id": f.parent.name, **border["quality"],
                               "fixes": "+".join(border["fixes"]) or "none"}
out = config.RESULTS_DIR / "receipt_clean" / "quality.csv"
pd.DataFrame(rows.values()).to_csv(out, index=False)
print(f"{len(rows)} images -> {out}")
