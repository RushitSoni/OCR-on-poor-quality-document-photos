# OCR benchmark report - dataset `receipt_flat`

* Images evaluated: 110
* Gold source: VLM on Groq free tier -> n/a
* Images without gold (skipped): 0

## Clean text images (agreement with VLM gold)

**Best by mean CER:** `rapidocr` / `e2e` (CER 0.257, WER 0.463, F1 0.627).

| engine | mode | n_images | cer_mean | cer_median | wer_mean | f1_mean | exact_match_rate | cer_raw_mean | conf_mean | time_mean_s | failures |
|---|---|---|---|---|---|---|---|---|---|---|---|
| rapidocr | e2e | 10 | 0.257 | 0.113 | 0.463 | 0.627 | 0.000 | 0.255 | 84.456 | 5.077 | 0 |
| paddleocr | e2e | 10 | 0.258 | 0.134 | 0.399 | 0.677 | 0.000 | 0.258 | 95.625 | 3.399 | 0 |
| keras_ocr | e2e | 10 | 0.398 | 0.302 | 0.853 | 0.353 | 0.000 | 0.398 | nan | 17.859 | 0 |
| tesseract | e2e | 10 | 0.400 | 0.329 | 0.453 | 0.635 | 0.000 | 0.332 | 81.472 | 1.049 | 0 |
| easyocr | e2e | 10 | 0.458 | 0.392 | 0.602 | 0.508 | 0.000 | 0.326 | 76.511 | 11.439 | 0 |

## Clean vs degraded pages (mean CER)

| engine | mode | blur_gaussian | blur_motion | clean | combined_hard | crease_wrinkle | low_contrast_bg | low_light | noise_lowres | perspective_tilt | shadow_glare | skew_rotation | blur_gaussian (+vs clean) | blur_motion (+vs clean) | combined_hard (+vs clean) | crease_wrinkle (+vs clean) | low_contrast_bg (+vs clean) | low_light (+vs clean) | noise_lowres (+vs clean) | perspective_tilt (+vs clean) | shadow_glare (+vs clean) | skew_rotation (+vs clean) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| easyocr | e2e | 0.987 | 0.995 | 0.458 | 0.657 | 0.512 | 0.453 | 0.499 | 0.617 | 0.417 | 0.445 | 0.464 | 0.529 | 0.538 | 0.200 | 0.055 | -0.005 | 0.041 | 0.159 | -0.041 | -0.012 | 0.006 |
| keras_ocr | e2e | 0.833 | 0.947 | 0.398 | 0.408 | 0.406 | 0.398 | 0.404 | 0.445 | 0.411 | 0.396 | 0.405 | 0.435 | 0.549 | 0.010 | 0.008 | 0.000 | 0.006 | 0.047 | 0.013 | -0.002 | 0.007 |
| paddleocr | e2e | 0.416 | 0.945 | 0.258 | 0.280 | 0.283 | 0.265 | 0.283 | 0.290 | 0.265 | 0.265 | 0.269 | 0.158 | 0.687 | 0.022 | 0.025 | 0.007 | 0.025 | 0.032 | 0.007 | 0.006 | 0.011 |
| rapidocr | e2e | 0.540 | 0.968 | 0.257 | 0.282 | 0.260 | 0.260 | 0.265 | 0.295 | 0.259 | 0.261 | 0.274 | 0.283 | 0.711 | 0.025 | 0.004 | 0.003 | 0.008 | 0.038 | 0.002 | 0.004 | 0.017 |
| tesseract | e2e | 0.961 | 0.986 | 0.400 | 0.791 | 0.483 | 0.382 | 0.431 | 0.505 | 0.385 | 0.791 | 0.381 | 0.561 | 0.586 | 0.392 | 0.083 | -0.018 | 0.031 | 0.105 | -0.015 | 0.391 | -0.018 |

## Mean CER per receipt (all its versions)

| receipt | easyocr | keras_ocr | paddleocr | rapidocr | tesseract |
|---|---|---|---|---|---|
| pos_01 | 0.667 | 0.620 | 0.554 | 0.565 | 0.697 |
| pos_02 | 0.399 | 0.305 | 0.143 | 0.178 | 0.379 |
| pos_03 | 0.857 | 0.770 | 0.628 | 0.632 | 0.922 |
| pos_04 | 0.469 | 0.382 | 0.173 | 0.183 | 0.489 |
| pos_05 | 0.784 | 0.652 | 0.578 | 0.592 | 0.708 |
| pos_06 | 0.399 | 0.362 | 0.141 | 0.158 | 0.439 |
| pos_07 | 0.536 | 0.379 | 0.236 | 0.260 | 0.499 |
| pos_08 | 0.542 | 0.400 | 0.228 | 0.205 | 0.494 |
| pos_09 | 0.578 | 0.433 | 0.226 | 0.220 | 0.586 |
| pos_10 | 0.682 | 0.654 | 0.566 | 0.573 | 0.695 |

## How to read this

* Scores are **agreement with the VLM**, not true accuracy. If the VLM makes mistakes, they count against (or for) the engines.
* `classical` = your stages 1-8 detector/cropper + the engine as recogniser; `e2e` = the engine's own detector + recogniser.
* CER is order-sensitive. For multi-column layouts (receipts) also look at `token_f1`, which ignores line order.
* Confidence threshold (stage 10) is applied on a 0-100 scale to all engines; engines without confidence (keras-ocr) are never filtered.