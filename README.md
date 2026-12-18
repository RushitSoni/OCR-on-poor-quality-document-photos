# OCR on poor-quality document photos

Read **company, date, address and total** from phone photos of receipts that are blurred, skewed, creased, badly lit
or lying on a table, and **flag the uncertain fields for a human instead of guessing**.

This repo is a test bench: a classical-CV front end (border detection, flattening, cleaning), five OCR engines,
two ways of extracting fields (rules + layout vs a prompted VLM), a multi-engine vote, and the scripts that
measure accuracy, review load, time and cost.

```
phone photo ─► 1 find border ─► 2 flatten ─► 3 measure + clean ─► 4 OCR (several engines)
                                                                        │
          JSON per field {value, confidence, needs_review} ◄─ 5 rules + layout ─► 6 vote across engines
                                        ▲
                                        └── or: prompt a VLM for the same JSON (baseline)
```

| step | what it does | where |
|---|---|---|
| 1-2 Border + flatten | several "where is the paper" masks (brightness, colour distance, saturation, edges) → 4-corner candidates → scored → perspective warp. If no candidate scores ≥ 0.50 the original photo is kept. | `ocr_lab/border.py` |
| 3 Quality + cleaning | measures blur (variance of Laplacian), brightness, shade, skew; fixes only what is needed: shadow removal, unsharp-mask sharpening, 2× bicubic enlargement for narrow images. | `ocr_lab/clean.py` |
| 4 OCR | Tesseract, RapidOCR, PaddleOCR, EasyOCR, Keras-OCR behind one interface; English or multilingual (en + el + zh). | `ocr_lab/engines/` |
| 5 Rules + layout | company / date / address / total from OCR lines and their positions, with cross-checks (cash − change = total, subtotal ≤ total, day/month order from an unambiguous date on the same receipt, OCR digit repair, …). Confidence per field. | `ocr_lab/extract_rules.py` |
| 6 Merge | per field, engines vote; agreement raises confidence, disagreement lowers it. `needs_review = confidence < 0.70`. | `ocr_lab/extract_merge.py` |
| VLM baseline | Groq-hosted VLM prompted for the same JSON; it reports its own confidence. | `ocr_lab/extract_vlm.py` |

---

## Results so far

Test set: **10 real receipts × (1 original + 10 defects) = 110 photos** (`receipt_testset_hf/`, built by
`make_receipt_testset_hf.py`). Defects, all one severity: Gaussian blur, motion blur, skew, perspective tilt, crease,
low light, shadow/glare, noise + low resolution, low-contrast background, and all combined.

**Gold = the VLM's reading of the original (undamaged) photo.** Scores are *agreement with that reading*, not true accuracy.

**Front end**
* Border: mean IoU **0.988** against the known corners, border found on 91 % of photos, ~0.09 s per photo (`results/border/iou.csv`).
* Cleaning (`results/cleaning_experiments/`): kept shadow removal, sharpening, enlargement. Dropped denoising (worse on Gaussian blur),
  contrast stretch (no gain), extra deskew (flattening already straightens). Super-resolution (ESPCN / FSRCNN) gave no clear gain over bicubic.
* Heavy motion blur is not recoverable at this severity: every engine's character error rate is 0.93-1.0 there.

**Field extraction, 100 damaged photos, 400 fields per method** (`python cost_analysis.py`, details in `results/receipt_clean/extraction/COST_REPORT.md`)

| method | raw accuracy | flagged for review | accuracy of unflagged fields | silent errors | accuracy after a perfect human fixes the flagged fields |
|---|---|---|---|---|---|
| VLM on the photo | 94.8 % | 1 % | 95.9 % | 16 | 96.0 % |
| RapidOCR + rules (multilingual) | 84.0 % | 25 % | 98.0 % | 6 | 98.5 % |
| PaddleOCR + rules (multilingual) | 70.5 % | 38 % | 95.2 % | 12 | 97.0 % |
| Tesseract + rules (multilingual) | 66.0 % | 60 % | 98.1 % | 3 | 99.2 % |
| **Merge of the three (multilingual)** | 85.2 % | 29 % | **99.6 %** | **1** | **99.8 %** |

*Silent error* = wrong **and** not flagged, so nobody would look at it. The VLM states almost everything with 0.95-1.0 confidence,
so it gives a reviewer nothing to act on. The merge's disagreement signal does.

**Cost and time per receipt** (OCR seconds measured on the author's CPU; VLM latency, prices and human time are assumptions you can change)

| | machine time | human time | total time | total cost |
|---|---|---|---|---|
| VLM alone | ~2 s (assumed) | ~1 s | ~3 s | ~$0.002 |
| Merge + human on flagged fields | ~13 s (3 engines in sequence) | ~14 s | ~27 s | ~$0.04 |

The merge + human route removes ~150 wrong fields per 1000 receipts compared with the VLM alone, at about **$0.25 per wrong field avoided**
(with 10 s per flagged field at $10/h). It is worth it if one wrong field costs you more than that; if not, the VLM alone is cheaper and faster.
A sensitivity table over human speed and wage is in `COST_REPORT.md`.

**Read these numbers with care**
* Only 10 distinct receipts. The silent-error counts are 1-16 fields; the confidence intervals in `COST_REPORT.md` are wide.
* The 99.8 % figure assumes the human fixes every flagged field and never misses anything. A real reviewer will not.
* The reference is a VLM, not a human. The VLM is also scored against its own reading, which favours it.
* `REPORT.md` includes the 10 easy originals in the OCR rows, `COST_REPORT.md` does not (damaged photos only, same photos for every method), so the figures differ slightly.

---

## Install

Python 3.10+.

```bash
python -m venv .venv
.venv\Scripts\activate            # Windows      (Linux/macOS: source .venv/bin/activate)
pip install -r requirements.txt
```

* **Tesseract** needs the program itself: Windows installer (tick *Additional language data*) or
  `sudo apt install tesseract-ocr tesseract-ocr-ell tesseract-ocr-chi-tra tesseract-ocr-chi-sim`.
* **PaddleOCR**: `pip install -r requirements-paddle.txt` in a **separate venv** (it can conflict with other packages).
* **Keras-OCR**: `pip install -r requirements-keras.txt` in a **separate venv**, Python 3.9-3.11.
* **Multilingual RapidOCR**: `pip install -U rapidocr onnxruntime` (the new package; the old `rapidocr-onnxruntime` only has Chinese/English).
* **VLM (Groq)**: put `GROQ_API_KEY=...` in a `.env` file in the project root (it is git-ignored). Model names are set in `ocr_lab/config.py`
  (`GROQ_MODEL`, `GROQ_FALLBACK_MODEL`) or via env vars. Free-tier pacing and daily limits are handled; results are cached on disk.

## Quick start (everything below is already computed in this repo; these commands re-create it)

```bash
# 0. test set (already in receipt_testset_hf/ and data/receipt_test/)
python make_receipt_testset_hf.py                       # 10 originals x 10 defects; see --help for severities, seeds, pools

# 1. how well is the border found? (no OCR needed)
python eval_border.py                                   # -> results/border/iou.csv + overlay images

# 2. OCR: flatten + clean + every engine, English or multilingual
python run_experiment.py ocr --dataset receipt_clean --engines rapidocr paddleocr tesseract --modes e2e
python run_experiment.py ocr --dataset receipt_clean --engines rapidocr paddleocr tesseract --modes e2e --langs en el zh
python run_experiment.py analyze --dataset receipt_clean   # CER / WER / F1 vs the VLM transcript -> results/receipt_clean/analysis/REPORT.md
python export_quality.py                                # blur / brightness / skew / fixes per photo -> quality.csv

# 3. field extraction
python run_extraction.py vlm                            # VLM JSON for every photo (Groq, cached)
python run_extraction.py rules merge evaluate           # rules per engine + 3-engine vote + report (seconds, no OCR, no Groq)
python run_extraction.py merge --engines rapidocr_ml paddleocr_ml tesseract_ml   # vote of the multilingual runs
python run_extraction.py evaluate                       # -> results/receipt_clean/extraction/REPORT.md + summary.csv

# 4. does merge + human beat the VLM? accuracy, time and cost
python cost_analysis.py                                 # -> COST_REPORT.md + cost_summary.csv
python cost_analysis.py --human-sec 15 --human-hourly 20 --vlm-latency 3 --parallel   # your own assumptions

# 5. look at it
python extraction_viewer.py                             # one HTML page, opens in your browser
```

Use `--limit 5` on `run_experiment.py ocr` for a smoke test. `--force` recomputes cached results.

## The viewer

`python extraction_viewer.py` writes `results/receipt_clean/extraction/viewer.html` (one self-contained file, images embedded, ~17 MB)
and opens it. For each photo it shows the photo (damaged / flattened + cleaned / clean original) next to:
**GOLD** (VLM on the original) · **VLM** on this photo · **RapidOCR, PaddleOCR, Tesseract** with rules (plus raw OCR text) · **MERGE** with the per-engine votes.
Fields are green/red against the gold, with the confidence, a REVIEW badge below 0.70, and a red **SILENT ERROR** badge for wrong-and-unflagged fields.
Switch between English and multilingual OCR runs, filter by defect or by "merge has a silent error", open the **Scoreboard**, move with ← → / j k.
`--max-side 700` and `--no-cleaned` make the file smaller.

## Metrics, as used in the reports

| term | meaning |
|---|---|
| accuracy | field matches the gold: total within 0.01, date exactly, company / address by fuzzy match (≥ 80 / ≥ 75) |
| flagged | confidence < 0.70 → `needs_review: true` |
| accuracy of unflagged | accuracy among fields the system was confident about |
| silent error | wrong and not flagged |
| accuracy after human | 1 − silent errors / fields, assuming the human corrects every flagged field |
| CER / WER / token F1 | text-level scores of OCR output against the VLM transcript (`analysis/`) |

## Repository layout

```
main.py                       original 11-stage learning pipeline on 5 book pages (histograms, thresholds, denoise, morphology, deskew, detect, crop, OCR)
OCR_11_Stage_Quick_Reference_Guide.pdf   short guide to those stages
run_experiment.py             setup | gold | ocr | analyze | all   (OCR study, any dataset)
run_extraction.py             rules | merge | vlm | evaluate       (field extraction)
cost_analysis.py              merge + human vs VLM: accuracy, time, cost
extraction_viewer.py          the HTML viewer
compare_viewer.py             older viewer: image | gold | OCR text of every engine
eval_border.py                border detection IoU
export_quality.py             per-photo quality measurements
make_receipt_testset_hf.py    builds the 110-photo test set from real receipts (Hugging Face Openpdf-MultiReceipt-1K)
test_vlm_groq.py              smoke test of the Groq VLM
ocr_lab/                      library: config, border, clean, stages, engines/, extract_rules, extract_merge, extract_vlm, extract_eval, analysis, gold, metrics ...
data/                         inputs, VLM gold transcripts (data/gold/), receipt_test/ images + manifest
receipt_testset_hf/           the generated test set (ground_truth.json, manifest.csv, contact_sheet.jpg, labels_to_verify.csv)
results/<dataset>/            predictions, cleaned images, analysis/, extraction/   (datasets are never mixed)
CHANGES.txt                   notes on the last extraction update
```

Datasets (`ocr_lab/config.py`): `study5` (book pages), `receipts` (PDF receipts), `receipt_test` (raw phone-style photos),
`receipt_flat` (flattened), **`receipt_clean`** (flattened + cleaned, the one used for extraction).

## Known limits and next steps

* **Get real ground truth.** `receipt_testset_hf/labels_to_verify.csv` holds draft labels parsed from noisy PDF text; hand-correct it
  (save as `verified.csv`, re-run the builder with `--labels`) so scores mean *true* accuracy, and score the VLM fairly.
* **More receipts and severities** (`make_receipt_testset_hf.py --severities 1,3`) before trusting 1-in-400 error rates.
* **Measure the human**: time per flagged field and miss rate on pre-filled fields; plug them into `cost_analysis.py`.
* **Measure VLM latency and tokens** while running `vlm` (currently not stored for the field-extraction call).
* Not done on purpose so far: cascade to the VLM, a blur gate. In `cost_analysis.py` a "merge → VLM for flagged fields" hybrid only ties the VLM alone on this data.
* `viewer.html` is large and generated; consider adding `results/**/viewer.html` to `.gitignore`.
