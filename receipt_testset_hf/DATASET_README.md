# Receipt OCR Test Set: quick reference

**Purpose:** test a pipeline that takes a phone photo of a degraded receipt, finds and flattens the border, cleans it, reads it with OCR/VLM, extracts company, date, address and total as JSON with per-field confidence, and flags low-confidence fields for human review. Compare results on each original against all of its degraded copies.

## Source
- Real receipts from Hugging Face `prithivMLmods/Openpdf-MultiReceipt-1K`, folder `datasets/` (PDFs named `receipt (N).pdf`). Page 1 is rendered and auto-cropped.
- Built by `make_receipt_testset_hf.py`. Default settings: `--pool 150 --seed 42 --severities 2`.
- Selection: 10 distinct, receipt-shaped (tall, narrow), sharp, readable receipts. No A4 invoices or forms. No same-vendor repeats.
- Expected picks (file numbers; confirm in `selected_ids.txt`): 811, 1144, 1082, 616, 986, 584, 886, 1053, 757, 1019.

## Contents (110 images)
| Group | Count | Id pattern | Description |
|---|---|---|---|
| Originals (positives) | 10 | `pos_01` .. `pos_10` | Real receipt, untouched flat crop (JPEG q95, long side at most 2000 px, no table) |
| Negatives | 100 | `neg_<NN>_<category>_s2` | Every original x 10 defect types, severity 2 |

`NN` is the original it was made from (e.g. `neg_03_blur_motion_s2` is original `pos_03` with motion blur). Negatives are 1536x2048 JPEGs of the receipt on a synthetic table, with the degradation applied. Severity runs 1 (mild) to 4 (severe); use `--severities 1,2,3,4` for 410 images.

## Defect categories
`blur_gaussian`, `blur_motion`, `skew_rotation` (rotation 8-35 deg), `perspective_tilt` (keystone), `crease_wrinkle`, `low_light`, `shadow_glare`, `noise_lowres` (small, noisy, heavy JPEG), `low_contrast_bg` (pale cluttered table), `combined_hard` (several defects together).
Blur, motion and low-res strength are scaled to the receipt size in the photo. The effective values are stored in the ground truth.

## Folder layout (relative to where the script ran)
```
receipt_testset_hf/
  images/               pos_01.jpg ... neg_10_combined_hard_s2.jpg      (110 files)
  selected_ids.txt      dataset file id of each original + which negatives came from which
  ground_truth.json     full nested ground truth (list of records)
  manifest.csv          flat table, one row per image
  labels_to_verify.csv  draft text labels (replace with VLM gold)
  contact_sheet.jpg     one row per original: original + its 10 defect versions
  README.md
  _pool/                downloaded source PDFs (not needed after generation)
```
If the folder was zipped, it is `receipt_testset_hf.zip`. Keep your own absolute path here: `<YOUR_PATH>/receipt_testset_hf/`.

## Ground truth fields (per image, in `ground_truth.json` / `manifest.csv`)
- `id`, `file`, `label` (positive/negative), `category`, `severity`, `source_positive`, `source_file`, `source_url`
- `review_expected` (True for severity >= 3 and all `combined_hard`; the pipeline should flag fields on these)
- `fields`: `company`, `date` (ISO), `date_raw`, `address`, `total`. These are draft values from the PDF text layer (`auto_draft=true`); the plan is to use VLM output on the originals as gold. A negative shares its original's fields.
- `geometry`: `receipt_corners_px` (TL,TR,BR,BL; exact, for border-detection IoU), `receipt_width_px`, `rotation_deg`, `keystone_y/x`, `background`
- `degradation`: exact parameters used (`gauss_sigma`, `motion_len`, `light_factor`, `shadow`, `glare`, `lowres_scale`, `noise_sigma`, `jpeg_q`, `crease`)
- `measured`: `blur_var_laplacian`, `mean_brightness` (for tuning quality-gate thresholds)

## How to use for evaluation
1. Run the pipeline on `pos_NN`, then on every `neg_NN_*`, and compare each result with the original's gold fields.
2. Border detection: IoU of the detected quad against `receipt_corners_px`. Skew: estimated angle against `rotation_deg`.
3. Report per defect category and severity, and report original against negatives.
4. Review flag: images with `review_expected=True` should come back flagged. Originals should almost never be flagged.

## Regenerate
```
pip install numpy pillow opencv-python pymupdf huggingface_hub
python make_receipt_testset_hf.py --pool 150 --seed 42 --out receipt_testset_hf --zip
```
Other options: `--severities 1,3`, `--exclude <file numbers>`, `--include <file numbers>`, `--pdf_dir <folder>`, `--positive_mode table`, `--labels verified.csv`.

## Known limits
Degradations are simulated, not real phone photos. There are only 10 originals, so use it for debugging and comparing methods. Only retail receipts are covered, with no invoices or forms. For a final check, add 15-20 real phone photos.
