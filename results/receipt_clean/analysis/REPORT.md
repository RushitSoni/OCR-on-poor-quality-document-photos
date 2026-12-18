# OCR benchmark report - dataset `receipt_clean`

* Images evaluated: 110
* Gold source: VLM on Groq free tier -> n/a
* Images without gold (skipped): 0

## Clean text images (agreement with VLM gold)

**Best by mean CER:** `rapidocr` / `e2e` (CER 0.254, WER 0.448, F1 0.639).

| engine | mode | n_images | cer_mean | cer_median | wer_mean | f1_mean | exact_match_rate | cer_raw_mean | conf_mean | time_mean_s | failures |
|---|---|---|---|---|---|---|---|---|---|---|---|
| rapidocr | e2e | 10 | 0.254 | 0.113 | 0.448 | 0.639 | 0.000 | 0.253 | 84.328 | 5.165 | 0 |
| paddleocr | e2e | 10 | 0.258 | 0.134 | 0.399 | 0.676 | 0.000 | 0.258 | 95.641 | 3.560 | 0 |
| tesseract | e2e | 10 | 0.396 | 0.329 | 0.454 | 0.635 | 0.000 | 0.333 | 81.673 | 1.180 | 0 |
| keras_ocr | e2e | 10 | 0.399 | 0.302 | 0.855 | 0.353 | 0.000 | 0.399 | nan | 18.878 | 0 |
| easyocr | e2e | 10 | 0.450 | 0.392 | 0.601 | 0.509 | 0.000 | 0.326 | 76.113 | 11.094 | 0 |

## Clean vs degraded pages (mean CER)

| engine | mode | blur_gaussian | blur_motion | clean | combined_hard | crease_wrinkle | low_contrast_bg | low_light | noise_lowres | perspective_tilt | shadow_glare | skew_rotation | blur_gaussian (+vs clean) | blur_motion (+vs clean) | combined_hard (+vs clean) | crease_wrinkle (+vs clean) | low_contrast_bg (+vs clean) | low_light (+vs clean) | noise_lowres (+vs clean) | perspective_tilt (+vs clean) | shadow_glare (+vs clean) | skew_rotation (+vs clean) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| easyocr | e2e | 0.982 | 0.995 | 0.450 | 0.464 | 0.510 | 0.456 | 0.495 | 0.563 | 0.418 | 0.468 | 0.475 | 0.532 | 0.546 | 0.014 | 0.060 | 0.006 | 0.046 | 0.113 | -0.032 | 0.019 | 0.026 |
| keras_ocr | e2e | 0.732 | 0.930 | 0.399 | 0.455 | 0.406 | 0.399 | 0.403 | 0.443 | 0.411 | 0.399 | 0.406 | 0.333 | 0.531 | 0.056 | 0.007 | 0.001 | 0.004 | 0.045 | 0.013 | 0.001 | 0.008 |
| paddleocr | e2e | 0.423 | 0.943 | 0.258 | 0.285 | 0.283 | 0.265 | 0.283 | 0.296 | 0.266 | 0.262 | 0.271 | 0.165 | 0.684 | 0.027 | 0.024 | 0.007 | 0.025 | 0.037 | 0.008 | 0.004 | 0.012 |
| rapidocr | e2e | 0.511 | 0.970 | 0.254 | 0.276 | 0.259 | 0.259 | 0.266 | 0.291 | 0.259 | 0.257 | 0.273 | 0.257 | 0.716 | 0.021 | 0.005 | 0.005 | 0.012 | 0.037 | 0.004 | 0.002 | 0.019 |
| tesseract | e2e | 0.797 | 0.986 | 0.396 | 0.471 | 0.475 | 0.379 | 0.431 | 0.461 | 0.375 | 0.407 | 0.388 | 0.402 | 0.590 | 0.075 | 0.080 | -0.017 | 0.036 | 0.065 | -0.021 | 0.011 | -0.008 |

## Mean CER per receipt (all its versions)

| receipt | easyocr | keras_ocr | paddleocr | rapidocr | tesseract |
|---|---|---|---|---|---|
| pos_01 | 0.670 | 0.611 | 0.555 | 0.561 | 0.625 |
| pos_02 | 0.367 | 0.287 | 0.143 | 0.165 | 0.253 |
| pos_03 | 0.854 | 0.768 | 0.630 | 0.632 | 0.887 |
| pos_04 | 0.436 | 0.378 | 0.176 | 0.184 | 0.394 |
| pos_05 | 0.770 | 0.652 | 0.577 | 0.590 | 0.657 |
| pos_06 | 0.369 | 0.351 | 0.141 | 0.153 | 0.327 |
| pos_07 | 0.509 | 0.377 | 0.241 | 0.248 | 0.394 |
| pos_08 | 0.520 | 0.387 | 0.234 | 0.203 | 0.364 |
| pos_09 | 0.557 | 0.438 | 0.220 | 0.217 | 0.536 |
| pos_10 | 0.653 | 0.645 | 0.569 | 0.570 | 0.623 |

## How to read this

* Scores are **agreement with the VLM**, not true accuracy. If the VLM makes mistakes, they count against (or for) the engines.
* `classical` = your stages 1-8 detector/cropper + the engine as recogniser; `e2e` = the engine's own detector + recogniser.
* CER is order-sensitive. For multi-column layouts (receipts) also look at `token_f1`, which ignores line order.
* Confidence threshold (stage 10) is applied on a 0-100 scale to all engines; engines without confidence (keras-ocr) are never filtered.