# OCR benchmark report - dataset `receipts`

* Images evaluated: 69
* Gold source: VLM on Groq free tier -> {'qwen/qwen3.8-27b': 69}
* Images without gold (skipped): 31

## Text images (agreement with VLM gold)

**Best by mean CER:** `paddleocr` / `e2e` (CER 0.394, WER 0.539, F1 0.598).

| engine | mode | n_images | cer_mean | cer_median | wer_mean | f1_mean | exact_match_rate | cer_raw_mean | conf_mean | time_mean_s | failures |
|---|---|---|---|---|---|---|---|---|---|---|---|
| paddleocr | e2e | 69 | 0.394 | 0.461 | 0.539 | 0.598 | 0.000 | 0.393 | 96.353 | 4.536 | 0 |
| rapidocr | e2e | 69 | 0.422 | 0.522 | 0.587 | 0.553 | 0.000 | 0.421 | 83.555 | 5.519 | 0 |
| tesseract | e2e | 69 | 0.457 | 0.492 | 0.549 | 0.594 | 0.000 | 0.426 | 82.592 | 1.083 | 0 |
| easyocr | e2e | 69 | 0.503 | 0.531 | 0.685 | 0.484 | 0.000 | 0.469 | 79.578 | 15.950 | 0 |
| keras_ocr | e2e | 69 | 0.523 | 0.586 | 0.973 | 0.319 | 0.000 | 0.523 | nan | 25.968 | 0 |
| paddleocr | classical | 69 | 0.593 | 0.587 | 0.686 | 0.427 | 0.000 | 0.590 | 91.658 | 3.426 | 0 |
| tesseract | classical | 69 | 0.641 | 0.646 | 0.691 | 0.432 | 0.000 | 0.619 | 84.895 | 6.942 | 0 |
| rapidocr | classical | 69 | 0.656 | 0.671 | 0.794 | 0.296 | 0.000 | 0.654 | 77.139 | 23.152 | 0 |
| easyocr | classical | 69 | 0.890 | 0.937 | 0.931 | 0.118 | 0.000 | 0.630 | 70.950 | 3.573 | 0 |

### Your classical pipeline vs the engine's own detector (mean CER)

| engine | classical | e2e | e2e_minus_classical |
|---|---|---|---|
| easyocr | 0.890 | 0.503 | -0.387 |
| keras_ocr | nan | 0.523 | nan |
| paddleocr | 0.593 | 0.394 | -0.200 |
| rapidocr | 0.656 | 0.422 | -0.233 |
| tesseract | 0.641 | 0.457 | -0.184 |

Negative `e2e_minus_classical` = the engine's built-in detector beats your Otsu+dilate+contour detector.

## Missing gold

receipt_0006, receipt_0043, receipt_0058, receipt_0059, receipt_0068, receipt_0078, receipt_0134, receipt_0178, receipt_0186, receipt_0251, receipt_0283, receipt_0331, receipt_0357, receipt_0470, receipt_0479, receipt_0523, receipt_0528, receipt_0566, receipt_0583, receipt_0745, receipt_0796, receipt_0802, receipt_0839, receipt_0885, receipt_0890, receipt_0942, receipt_1017, receipt_1048, receipt_1167, receipt_1197, receipt_1235

## How to read this

* Scores are **agreement with the VLM**, not true accuracy. If the VLM makes mistakes, they count against (or for) the engines.
* `classical` = your stages 1-8 detector/cropper + the engine as recogniser; `e2e` = the engine's own detector + recogniser.
* CER is order-sensitive. For multi-column layouts (receipts) also look at `token_f1`, which ignores line order.
* Confidence threshold (stage 10) is applied on a 0-100 scale to all engines; engines without confidence (keras-ocr) are never filtered.