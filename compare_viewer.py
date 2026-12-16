"""Builds side-by-side HTML pages: original image | gold | every engine's text.

Usage (from project root):
    python compare_viewer.py receipts      (or: study5)
Then open: results/<dataset>/analysis/viewer/index.html
"""
import html
import os
import sys

from ocr_lab import config
from ocr_lab.gold import load_gold

ds = sys.argv[1] if len(sys.argv) > 1 else "receipts"
res_dir = config.RESULTS_DIR / ds
out_dir = res_dir / "analysis" / "viewer"
out_dir.mkdir(parents=True, exist_ok=True)

# CER per (image, engine__mode), if `analyze` was run
cer = {}
mpath = res_dir / "analysis" / "metrics.csv"
if mpath.exists():
    import pandas as pd

    m = pd.read_csv(mpath)
    for _, r in m[m.eval_type == "text"].iterrows():
        cer[(r.image_id, f"{r.engine}__{r['mode']}")] = r.cer


def image_path(image_id):
    for d in [config.RECEIPT_DIR / "images", config.STUDY_INPUT_DIR, config.STUDY_NEGATIVE_DIR]:
        if d.exists():
            for p in d.iterdir():
                if p.stem == image_id:
                    return p
    return None


def rel(p):
    return os.path.relpath(p, out_dir).replace("\\", "/")


STYLE = """
body{font:13px Consolas,monospace;margin:8px}
.row{display:flex;gap:8px;align-items:flex-start;
     overflow-x:scroll;overflow-y:hidden;height:calc(100vh - 48px)}
.row > *{flex:none}
.imgbox{height:100%;overflow-y:auto}
.imgbox img{height:calc(100vh - 70px);width:auto;border:1px solid #888}
.box{width:380px;max-height:calc(100vh - 70px);overflow-y:auto;
     border:1px solid #bbb;padding:4px}
.box h3{margin:2px 0;font-size:13px;background:#eee;position:sticky;top:0}
pre{white-space:pre-wrap;margin:0}
"""

combos = sorted(d.name for d in (res_dir / "predictions").iterdir() if d.is_dir())
ids = sorted({p.name for c in combos for p in (res_dir / "predictions" / c).iterdir()})
rows = []

for iid in ids:
    img = image_path(iid)
    pdf = config.RECEIPT_DIR / "pdf" / f"{iid}.pdf"

    cols = []
    for c in combos:
        f = res_dir / "predictions" / c / iid / "reconstructed_document.txt"
        if f.exists():
            score = cer.get((iid, c))
            title = c + (f"  (CER {score:.2f})" if score is not None else "")
            cols.append((title, f.read_text(encoding="utf-8")))

    gold = load_gold(ds, iid)
    gold = gold if gold is not None else "(no gold yet)"

    scores = [cer[(iid, c)] for c in combos if (iid, c) in cer]
    mean_cer = sum(scores) / len(scores) if scores else 0.0

    boxes = "".join(
        f"<div class='box'><h3>{html.escape(t)}</h3><pre>{html.escape(x)}</pre></div>"
        for t, x in [("VLM GOLD", gold)] + cols)
    img_html = f"<img src='{rel(img)}'>" if img else "no image"
    pdf_link = f" | <a href='{rel(pdf)}'>PDF</a>" if pdf.exists() else ""

    page = (
        "<meta charset='utf-8'>"
        f"<title>{iid}</title><style>{STYLE}</style>"
        f"<a href='index.html'>&larr; index</a> <b>{iid}</b>{pdf_link}"
        f"<div class='row'><div class='imgbox'>{img_html}</div>{boxes}</div>"
    )
    (out_dir / f"{iid}.html").write_text(page, encoding="utf-8")
    rows.append((mean_cer, iid))

rows.sort(reverse=True)
index = ("<meta charset='utf-8'><h2>Worst (highest mean CER) first</h2><ol>"
         + "".join(f"<li><a href='{i}.html'>{i}</a> &nbsp; mean CER {c:.2f}</li>"
                   for c, i in rows)
         + "</ol>")
(out_dir / "index.html").write_text(index, encoding="utf-8")
print(f"Open: {out_dir / 'index.html'}  ({len(rows)} images)")