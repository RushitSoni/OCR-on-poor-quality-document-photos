# OCR benchmark report - dataset `receipt_test`

* Images evaluated: 110
* Gold source: VLM on Groq free tier -> {'qwen/qwen3.8-27b': 10}
* Images without gold (skipped): 0

## Clean text images (agreement with VLM gold)

**Best by mean CER:** `rapidocr` / `e2e` (CER 0.257, WER 0.463, F1 0.627).

| engine | mode | n_images | cer_mean | cer_median | wer_mean | f1_mean | exact_match_rate | cer_raw_mean | conf_mean | time_mean_s | failures |
|---|---|---|---|---|---|---|---|---|---|---|---|
| rapidocr | e2e | 10 | 0.257 | 0.113 | 0.463 | 0.627 | 0.000 | 0.255 | 84.456 | 5.226 | 0 |
| paddleocr | e2e | 10 | 0.258 | 0.134 | 0.399 | 0.677 | 0.000 | 0.258 | 95.625 | 3.274 | 0 |
| keras_ocr | e2e | 10 | 0.398 | 0.302 | 0.853 | 0.353 | 0.000 | 0.398 | nan | 22.556 | 0 |
| tesseract | e2e | 10 | 0.400 | 0.329 | 0.453 | 0.635 | 0.000 | 0.332 | 81.472 | 0.963 | 0 |
| easyocr | e2e | 10 | 0.458 | 0.392 | 0.602 | 0.508 | 0.000 | 0.326 | 76.511 | 10.899 | 0 |

## Clean vs degraded pages (mean CER)

| engine | mode | blur_gaussian | blur_motion | clean | combined_hard | crease_wrinkle | low_contrast_bg | low_light | noise_lowres | perspective_tilt | shadow_glare | skew_rotation | blur_gaussian (+vs clean) | blur_motion (+vs clean) | combined_hard (+vs clean) | crease_wrinkle (+vs clean) | low_contrast_bg (+vs clean) | low_light (+vs clean) | noise_lowres (+vs clean) | perspective_tilt (+vs clean) | shadow_glare (+vs clean) | skew_rotation (+vs clean) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| easyocr | e2e | 0.985 | 0.995 | 0.458 | 0.755 | 0.525 | 0.525 | 0.522 | 0.635 | 0.577 | 0.471 | 0.667 | 0.528 | 0.538 | 0.298 | 0.068 | 0.068 | 0.064 | 0.177 | 0.120 | 0.013 | 0.209 |
| keras_ocr | e2e | 0.816 | 0.947 | 0.398 | 0.678 | 0.413 | 0.489 | 0.404 | 0.453 | 0.522 | 0.402 | 0.695 | 0.418 | 0.549 | 0.280 | 0.015 | 0.091 | 0.006 | 0.055 | 0.124 | 0.004 | 0.297 |
| paddleocr | e2e | 0.436 | 0.933 | 0.258 | 0.595 | 0.299 | 0.334 | 0.308 | 0.302 | 0.385 | 0.279 | 0.492 | 0.178 | 0.675 | 0.337 | 0.041 | 0.076 | 0.050 | 0.043 | 0.127 | 0.021 | 0.234 |
| rapidocr | e2e | 0.541 | 0.956 | 0.257 | 0.475 | 0.265 | 0.323 | 0.271 | 0.293 | 0.354 | 0.261 | 0.474 | 0.285 | 0.699 | 0.218 | 0.009 | 0.067 | 0.014 | 0.036 | 0.097 | 0.004 | 0.218 |
| tesseract | e2e | 0.958 | 0.992 | 0.400 | 0.976 | 0.533 | 0.571 | 0.487 | 0.603 | 0.730 | 0.720 | 0.988 | 0.558 | 0.592 | 0.576 | 0.133 | 0.171 | 0.087 | 0.203 | 0.330 | 0.320 | 0.588 |

## Mean CER per receipt (all its versions)

| receipt | easyocr | keras_ocr | paddleocr | rapidocr | tesseract |
|---|---|---|---|---|---|
| pos_01 | 0.733 | 0.660 | 0.573 | 0.587 | 0.775 |
| pos_02 | 0.549 | 0.422 | 0.268 | 0.254 | 0.582 |
| pos_03 | 0.831 | 0.803 | 0.656 | 0.651 | 0.927 |
| pos_04 | 0.540 | 0.475 | 0.282 | 0.252 | 0.627 |
| pos_05 | 0.802 | 0.681 | 0.614 | 0.625 | 0.802 |
| pos_06 | 0.473 | 0.455 | 0.212 | 0.218 | 0.597 |
| pos_07 | 0.572 | 0.476 | 0.292 | 0.294 | 0.689 |
| pos_08 | 0.566 | 0.476 | 0.275 | 0.250 | 0.644 |
| pos_09 | 0.688 | 0.513 | 0.415 | 0.317 | 0.786 |
| pos_10 | 0.716 | 0.691 | 0.615 | 0.618 | 0.807 |

## How to read this

* Scores are **agreement with the VLM**, not true accuracy. If the VLM makes mistakes, they count against (or for) the engines.
* `classical` = your stages 1-8 detector/cropper + the engine as recogniser; `e2e` = the engine's own detector + recogniser.
* CER is order-sensitive. For multi-column layouts (receipts) also look at `token_f1`, which ignores line order.
* Confidence threshold (stage 10) is applied on a 0-100 scale to all engines; engines without confidence (keras-ocr) are never filtered.