# OCR benchmark report - dataset `study5`

* Images evaluated: 8
* Gold source: VLM on Groq free tier -> {'qwen/qwen3.8-27b': 8}
* Images without gold (skipped): 0

## Clean text images (agreement with VLM gold)

**Best by mean CER:** `paddleocr` / `e2e` (CER 0.227, WER 0.322, F1 0.770).

| engine | mode | n_images | cer_mean | cer_median | wer_mean | f1_mean | exact_match_rate | cer_raw_mean | conf_mean | time_mean_s | failures |
|---|---|---|---|---|---|---|---|---|---|---|---|
| paddleocr | e2e | 5 | 0.227 | 0.072 | 0.322 | 0.770 | 0.000 | 0.227 | 97.616 | 1.547 | 0 |
| easyocr | e2e | 5 | 0.230 | 0.068 | 0.294 | 0.792 | 0.000 | 0.230 | 87.720 | 2.904 | 0 |
| rapidocr | e2e | 5 | 0.231 | 0.091 | 0.368 | 0.748 | 0.000 | 0.231 | 86.832 | 1.815 | 0 |
| tesseract | e2e | 5 | 0.232 | 0.080 | 0.267 | 0.816 | 0.200 | 0.232 | 89.856 | 0.396 | 0 |
| keras_ocr | e2e | 5 | 0.249 | 0.091 | 0.384 | 0.695 | 0.000 | 0.249 | nan | 8.299 | 0 |
| paddleocr | classical | 5 | 0.314 | 0.272 | 0.391 | 0.737 | 0.000 | 0.315 | 97.678 | 3.616 | 0 |
| tesseract | classical | 5 | 0.322 | 0.266 | 0.355 | 0.777 | 0.000 | 0.322 | 93.816 | 3.960 | 0 |
| rapidocr | classical | 5 | 0.330 | 0.289 | 0.384 | 0.739 | 0.000 | 0.330 | 86.824 | 7.550 | 0 |
| keras_ocr | classical | 5 | 0.334 | 0.295 | 0.468 | 0.634 | 0.000 | 0.334 | nan | 21.785 | 0 |
| easyocr | classical | 5 | 0.600 | 0.608 | 0.698 | 0.432 | 0.000 | 0.339 | 64.084 | 3.568 | 0 |

### Your classical pipeline vs the engine's own detector (mean CER)

| engine | classical | e2e | e2e_minus_classical |
|---|---|---|---|
| easyocr | 0.600 | 0.230 | -0.369 |
| keras_ocr | 0.334 | 0.249 | -0.085 |
| paddleocr | 0.314 | 0.227 | -0.087 |
| rapidocr | 0.330 | 0.231 | -0.100 |
| tesseract | 0.322 | 0.232 | -0.090 |

Negative `e2e_minus_classical` = the engine's built-in detector beats your Otsu+dilate+contour detector.

## Clean vs degraded pages (mean CER)

| engine | mode | blur | clean | low_contrast | noisy | blur (+vs clean) | low_contrast (+vs clean) | noisy (+vs clean) |
|---|---|---|---|---|---|---|---|---|
| easyocr | classical | 0.925 | 0.600 | 1.000 | 1.000 | 0.325 | 0.400 | 0.400 |
| easyocr | e2e | 0.895 | 0.230 | 0.879 | 0.925 | 0.665 | 0.649 | 0.695 |
| keras_ocr | classical | 0.670 | 0.334 | 1.000 | 1.000 | 0.336 | 0.666 | 0.666 |
| keras_ocr | e2e | 0.618 | 0.249 | 0.628 | 0.756 | 0.369 | 0.379 | 0.508 |
| paddleocr | classical | 0.559 | 0.314 | 1.000 | 1.000 | 0.245 | 0.686 | 0.686 |
| paddleocr | e2e | 0.524 | 0.227 | 0.471 | 0.639 | 0.297 | 0.245 | 0.413 |
| rapidocr | classical | 0.632 | 0.330 | 1.000 | 1.000 | 0.302 | 0.670 | 0.670 |
| rapidocr | e2e | 0.531 | 0.231 | 0.491 | 0.834 | 0.300 | 0.261 | 0.603 |
| tesseract | classical | 0.634 | 0.322 | 1.000 | 1.000 | 0.312 | 0.678 | 0.678 |
| tesseract | e2e | 0.537 | 0.232 | 0.717 | 1.000 | 0.305 | 0.485 | 0.768 |

## Gold quality check (VLM vs your human reference)

| image_id | human_vs_vlm_cer | human_vs_vlm_wer | token_f1 |
|---|---|---|---|
| 01_machine_learning | 0.994 | 1.127 | 0.640 |

## How to read this

* Scores are **agreement with the VLM**, not true accuracy. If the VLM makes mistakes, they count against (or for) the engines.
* `classical` = your stages 1-8 detector/cropper + the engine as recogniser; `e2e` = the engine's own detector + recogniser.
* CER is order-sensitive. For multi-column layouts (receipts) also look at `token_f1`, which ignores line order.
* Confidence threshold (stage 10) is applied on a 0-100 scale to all engines; engines without confidence (keras-ocr) are never filtered.