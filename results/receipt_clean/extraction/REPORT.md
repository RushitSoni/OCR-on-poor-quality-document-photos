# Field extraction: rules + layout vs VLM JSON

Each set = 1 original (pos_XX) + its 10 damaged copies, all compared to the VLM reading of the original pos image. Scores are agreement with that reading, not true accuracy.
A field is flagged for review when confidence < 0.7.

## Per method and field

| method | field | n | accuracy | flagged | accuracy_unflagged | silent_errors | wrong_flagged |
|---|---|---|---|---|---|---|---|
| rules/easyocr | company | 110 | 0.673 | 0.673 | 0.917 | 3 | 0.917 |
| rules/easyocr | date | 110 | 0.664 | 0.845 | 1.0 | 0 | 1.0 |
| rules/easyocr | address | 110 | 0.545 | 0.691 | 1.0 | 0 | 1.0 |
| rules/easyocr | total | 110 | 0.245 | 0.809 | 0.524 | 10 | 0.88 |
| rules/easyocr | ALL | 440 | 0.532 | 0.755 | 0.88 | 13 | 0.937 |
| rules/keras_ocr | company | 110 | 0.755 | 1.0 |  | 0 | 1.0 |
| rules/keras_ocr | date | 110 | 0.0 | 1.0 |  | 0 | 1.0 |
| rules/keras_ocr | address | 110 | 0.227 | 1.0 |  | 0 | 1.0 |
| rules/keras_ocr | total | 110 | 0.0 | 1.0 |  | 0 | 1.0 |
| rules/keras_ocr | ALL | 440 | 0.245 | 1.0 |  | 0 | 1.0 |
| rules/paddleocr | company | 110 | 0.855 | 0.245 | 0.988 | 1 | 0.938 |
| rules/paddleocr | date | 110 | 0.627 | 0.282 | 0.81 | 15 | 0.634 |
| rules/paddleocr | address | 110 | 0.564 | 0.536 | 0.961 | 2 | 0.958 |
| rules/paddleocr | total | 110 | 0.745 | 0.3 | 1.0 | 0 | 1.0 |
| rules/paddleocr | ALL | 440 | 0.698 | 0.341 | 0.938 | 18 | 0.865 |
| rules/rapidocr | company | 110 | 0.8 | 0.5 | 0.927 | 4 | 0.818 |
| rules/rapidocr | date | 110 | 0.827 | 0.518 | 0.943 | 3 | 0.842 |
| rules/rapidocr | address | 110 | 0.491 | 0.518 | 0.925 | 4 | 0.929 |
| rules/rapidocr | total | 110 | 0.691 | 0.636 | 1.0 | 0 | 1.0 |
| rules/rapidocr | ALL | 440 | 0.702 | 0.543 | 0.945 | 11 | 0.916 |
| rules/tesseract | company | 110 | 0.782 | 0.518 | 1.0 | 0 | 1.0 |
| rules/tesseract | date | 110 | 0.627 | 0.636 | 1.0 | 0 | 1.0 |
| rules/tesseract | address | 110 | 0.5 | 0.618 | 1.0 | 0 | 1.0 |
| rules/tesseract | total | 110 | 0.518 | 0.7 | 0.909 | 3 | 0.943 |
| rules/tesseract | ALL | 440 | 0.607 | 0.618 | 0.982 | 3 | 0.983 |
| vlm | company | 100 | 0.95 | 0.0 | 0.95 | 5 | 0.0 |
| vlm | date | 100 | 0.93 | 0.0 | 0.93 | 7 | 0.0 |
| vlm | address | 100 | 0.93 | 0.05 | 0.979 | 2 | 0.714 |
| vlm | total | 100 | 0.98 | 0.0 | 0.98 | 2 | 0.0 |
| vlm | ALL | 400 | 0.948 | 0.013 | 0.959 | 16 | 0.238 |

## Accuracy per receipt set

| set | rules/easyocr | rules/keras_ocr | rules/paddleocr | rules/rapidocr | rules/tesseract | vlm |
|---|---|---|---|---|---|---|
| pos_01 | 0.636 | 0.386 | 0.795 | 0.818 | 0.614 | 0.975 |
| pos_02 | 0.659 | 0.295 | 0.864 | 0.75 | 0.841 | 0.975 |
| pos_03 | 0.205 | 0.0 | 0.182 | 0.295 | 0.136 | 0.875 |
| pos_04 | 0.682 | 0.409 | 0.682 | 0.818 | 0.795 | 0.975 |
| pos_05 | 0.455 | 0.273 | 0.705 | 0.773 | 0.818 | 0.9 |
| pos_06 | 0.682 | 0.205 | 0.909 | 0.841 | 0.864 | 0.925 |
| pos_07 | 0.682 | 0.227 | 0.864 | 0.795 | 0.682 | 1.0 |
| pos_08 | 0.432 | 0.227 | 0.386 | 0.455 | 0.295 | 0.975 |
| pos_09 | 0.591 | 0.227 | 0.909 | 0.841 | 0.568 | 1.0 |
| pos_10 | 0.295 | 0.205 | 0.682 | 0.636 | 0.455 | 0.875 |
