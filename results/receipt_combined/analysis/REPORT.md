# OCR benchmark report - dataset `receipt_combined`

* Images evaluated: 110
* Gold source: VLM on Groq free tier -> n/a
* Images without gold (skipped): 0

## Clean text images (agreement with VLM gold)

**Best by mean CER:** `rapidocr_ml` / `e2e` (CER 0.232, WER 0.308, F1 0.753).

| engine | mode | n_images | cer_mean | cer_median | wer_mean | f1_mean | exact_match_rate | cer_raw_mean | conf_mean | time_mean_s | failures |
|---|---|---|---|---|---|---|---|---|---|---|---|
| rapidocr_ml | e2e | 10 | 0.232 | 0.076 | 0.308 | 0.753 | 0.000 | 0.230 | 97.633 | 3.096 | 0 |
| rapidocr | e2e | 10 | 0.254 | 0.113 | 0.448 | 0.639 | 0.000 | 0.253 | 84.328 | 5.165 | 0 |
| paddleocr | e2e | 10 | 0.258 | 0.134 | 0.399 | 0.676 | 0.000 | 0.258 | 95.641 | 3.560 | 0 |
| paddleocr_ml | e2e | 10 | 0.294 | 0.187 | 0.548 | 0.557 | 0.000 | 0.293 | 94.989 | 5.652 | 0 |
| tesseract_ml | e2e | 10 | 0.369 | 0.333 | 0.494 | 0.618 | 0.000 | 0.333 | 82.169 | 4.086 | 0 |
| tesseract | e2e | 10 | 0.396 | 0.329 | 0.454 | 0.635 | 0.000 | 0.333 | 81.673 | 1.180 | 0 |
| keras_ocr | e2e | 10 | 0.399 | 0.302 | 0.855 | 0.353 | 0.000 | 0.399 | nan | 18.878 | 0 |

## Clean vs degraded pages (mean CER)

| engine | mode | blur_gaussian | blur_motion | clean | combined_hard | crease_wrinkle | low_contrast_bg | low_light | noise_lowres | perspective_tilt | shadow_glare | skew_rotation | blur_gaussian (+vs clean) | blur_motion (+vs clean) | combined_hard (+vs clean) | crease_wrinkle (+vs clean) | low_contrast_bg (+vs clean) | low_light (+vs clean) | noise_lowres (+vs clean) | perspective_tilt (+vs clean) | shadow_glare (+vs clean) | skew_rotation (+vs clean) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| keras_ocr | e2e | 0.732 | 0.523 | 0.399 | 0.455 | 0.406 | 0.399 | 0.403 | 0.443 | 0.411 | 0.399 | 0.406 | 0.333 | 0.124 | 0.056 | 0.007 | 0.001 | 0.004 | 0.045 | 0.013 | 0.001 | 0.008 |
| paddleocr | e2e | 0.423 | 0.321 | 0.258 | 0.285 | 0.283 | 0.265 | 0.283 | 0.296 | 0.266 | 0.262 | 0.271 | 0.165 | 0.063 | 0.027 | 0.024 | 0.007 | 0.025 | 0.037 | 0.008 | 0.004 | 0.012 |
| paddleocr_ml | e2e | 0.424 | 0.331 | 0.294 | 0.298 | 0.307 | 0.302 | 0.318 | 0.320 | 0.304 | 0.299 | 0.308 | 0.129 | 0.037 | 0.004 | 0.013 | 0.008 | 0.023 | 0.025 | 0.009 | 0.005 | 0.014 |
| rapidocr | e2e | 0.511 | 0.255 | 0.254 | 0.276 | 0.259 | 0.259 | 0.266 | 0.291 | 0.259 | 0.257 | 0.273 | 0.257 | 0.001 | 0.021 | 0.005 | 0.005 | 0.012 | 0.037 | 0.004 | 0.002 | 0.019 |
| rapidocr_ml | e2e | 0.353 | 0.255 | 0.232 | 0.242 | 0.241 | 0.237 | 0.236 | 0.243 | 0.238 | 0.234 | 0.238 | 0.122 | 0.024 | 0.010 | 0.010 | 0.006 | 0.004 | 0.011 | 0.007 | 0.003 | 0.006 |
| tesseract | e2e | 0.797 | 0.565 | 0.396 | 0.471 | 0.475 | 0.379 | 0.431 | 0.461 | 0.375 | 0.407 | 0.388 | 0.402 | 0.169 | 0.075 | 0.080 | -0.017 | 0.036 | 0.065 | -0.021 | 0.011 | -0.008 |
| tesseract_ml | e2e | 0.793 | 0.533 | 0.369 | 0.433 | 0.456 | 0.361 | 0.403 | 0.447 | 0.345 | 0.389 | 0.368 | 0.424 | 0.163 | 0.064 | 0.087 | -0.008 | 0.034 | 0.077 | -0.024 | 0.020 | -0.002 |

## Mean CER per receipt (all its versions)

| receipt | keras_ocr | paddleocr | paddleocr_ml | rapidocr | rapidocr_ml | tesseract | tesseract_ml |
|---|---|---|---|---|---|---|---|
| pos_01 | 0.575 | 0.512 | 0.535 | 0.517 | 0.506 | 0.589 | 0.585 |
| pos_02 | 0.239 | 0.065 | 0.109 | 0.079 | 0.028 | 0.193 | 0.192 |
| pos_03 | 0.753 | 0.602 | 0.620 | 0.597 | 0.582 | 0.879 | 0.806 |
| pos_04 | 0.349 | 0.110 | 0.137 | 0.103 | 0.038 | 0.358 | 0.334 |
| pos_05 | 0.624 | 0.538 | 0.560 | 0.549 | 0.523 | 0.630 | 0.614 |
| pos_06 | 0.304 | 0.066 | 0.089 | 0.065 | 0.030 | 0.261 | 0.254 |
| pos_07 | 0.327 | 0.173 | 0.217 | 0.173 | 0.140 | 0.355 | 0.359 |
| pos_08 | 0.341 | 0.167 | 0.152 | 0.125 | 0.065 | 0.305 | 0.230 |
| pos_09 | 0.402 | 0.159 | 0.215 | 0.137 | 0.066 | 0.512 | 0.481 |
| pos_10 | 0.610 | 0.528 | 0.552 | 0.528 | 0.522 | 0.596 | 0.596 |

## How to read this

* Scores are **agreement with the VLM**, not true accuracy. If the VLM makes mistakes, they count against (or for) the engines.
* `classical` = your stages 1-8 detector/cropper + the engine as recogniser; `e2e` = the engine's own detector + recogniser.
* CER is order-sensitive. For multi-column layouts (receipts) also look at `token_f1`, which ignores line order.
* Confidence threshold (stage 10) is applied on a 0-100 scale to all engines; engines without confidence (keras-ocr) are never filtered.