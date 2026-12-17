# Real-receipt test set (110 images) from prithivMLmods/Openpdf-MultiReceipt-1K

* 10 originals `pos_XX` = distinct real receipts (positive_mode=flat); dataset ids in `selected_ids.txt`.
* 100 negatives `neg_<NN>_<category>_s<severity>`: EVERY original x 10 defect types x severities [2].
  `NN` = the original it was made from. Categories: blur_gaussian, blur_motion, skew_rotation, perspective_tilt, crease_wrinkle, low_light, shadow_glare, noise_lowres, low_contrast_bg, combined_hard. Severity 1 (mild) .. 4 (severe).
* To compare OCR: run it on `pos_NN`, then on every `neg_NN_*`, and score each against the same ground truth
  (`fields` in ground_truth.json). `manifest.csv` groups them via `source_positive`.
* Ground truth: corner quad / rotation / keystone / degradation parameters are exact. Text fields are DRAFTS from the PDF text
  layer (auto_draft=true): verify in `labels_to_verify.csv`, save as verified.csv, rerun with `--labels verified.csv`.
* Blur / motion / low-res strength is scaled to receipt size in the photo; effective values are stored in `degradation`.
* `review_expected=True` -> pipeline should flag low-confidence fields (severity>=3 and all combined_hard).
