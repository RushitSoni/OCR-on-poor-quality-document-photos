# OCR benchmark report - dataset `receipt_combined`

* Images evaluated: 110
* Gold source: VLM on Groq free tier -> n/a
* Images without gold (skipped): 0

## Clean text images (agreement with VLM gold)

**Best by mean CER:** `rapidocr` / `e2e` (CER 0.254, WER 0.448, F1 0.639).

| engine | mode | n_images | cer_mean | cer_median | wer_mean | f1_mean | exact_match_rate | cer_raw_mean | conf_mean | time_mean_s | failures |
|---|---|---|---|---|---|---|---|---|---|---|---|
| rapidocr | e2e | 10 | 0.254 | 0.113 | 0.448 | 0.639 | 0.000 | 0.253 | 84.328 | 5.165 | 0 |
| tesseract | e2e | 10 | 0.396 | 0.329 | 0.454 | 0.635 | 0.000 | 0.333 | 81.673 | 1.180 | 0 |

## Clean vs degraded pages (mean CER)

| engine | mode | blur_gaussian | blur_motion | clean | combined_hard | crease_wrinkle | low_contrast_bg | low_light | noise_lowres | perspective_tilt | shadow_glare | skew_rotation | blur_gaussian (+vs clean) | blur_motion (+vs clean) | combined_hard (+vs clean) | crease_wrinkle (+vs clean) | low_contrast_bg (+vs clean) | low_light (+vs clean) | noise_lowres (+vs clean) | perspective_tilt (+vs clean) | shadow_glare (+vs clean) | skew_rotation (+vs clean) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| rapidocr | e2e | 0.511 | 0.255 | 0.254 | 0.276 | 0.259 | 0.259 | 0.266 | 0.291 | 0.259 | 0.257 | 0.273 | 0.257 | 0.001 | 0.021 | 0.005 | 0.005 | 0.012 | 0.037 | 0.004 | 0.002 | 0.019 |
| tesseract | e2e | 0.797 | 0.559 | 0.396 | 0.471 | 0.475 | 0.379 | 0.431 | 0.461 | 0.375 | 0.407 | 0.388 | 0.402 | 0.163 | 0.075 | 0.080 | -0.017 | 0.036 | 0.065 | -0.021 | 0.011 | -0.008 |

## Mean CER per receipt (all its versions)

| receipt | rapidocr | tesseract |
|---|---|---|
| pos_01 | 0.517 | 0.589 |
| pos_02 | 0.079 | 0.192 |
| pos_03 | 0.597 | 0.879 |
| pos_04 | 0.103 | 0.359 |
| pos_05 | 0.549 | 0.631 |
| pos_06 | 0.065 | 0.262 |
| pos_07 | 0.173 | 0.353 |
| pos_08 | 0.125 | 0.305 |
| pos_09 | 0.137 | 0.508 |
| pos_10 | 0.528 | 0.594 |

## How to read this

* Scores are **agreement with the VLM**, not true accuracy. If the VLM makes mistakes, they count against (or for) the engines.
* `classical` = your stages 1-8 detector/cropper + the engine as recogniser; `e2e` = the engine's own detector + recogniser.
* CER is order-sensitive. For multi-column layouts (receipts) also look at `token_f1`, which ignores line order.
* Confidence threshold (stage 10) is applied on a 0-100 scale to all engines; engines without confidence (keras-ocr) are never filtered.