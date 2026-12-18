# Field extraction: rules + layout vs VLM JSON

Each set = 1 original (pos_XX) + its 10 damaged copies, all compared to the VLM reading of the original pos image. Scores are agreement with that reading, not true accuracy.
A field is flagged for review when confidence < 0.7.

## Per method and field

| method | field | n | accuracy | flagged | accuracy_unflagged | silent_errors | wrong_flagged |
|---|---|---|---|---|---|---|---|
| rules/easyocr | company | 110 | 0.673 | 0.673 | 0.917 | 3 | 0.917 |
| rules/easyocr | date | 110 | 0.664 | 0.845 | 1.0 | 0 | 1.0 |
| rules/easyocr | address | 110 | 0.718 | 0.736 | 1.0 | 0 | 1.0 |
| rules/easyocr | total | 110 | 0.245 | 0.809 | 0.524 | 10 | 0.88 |
| rules/easyocr | ALL | 440 | 0.575 | 0.766 | 0.874 | 13 | 0.93 |
| rules/keras_ocr | company | 110 | 0.755 | 1.0 |  | 0 | 1.0 |
| rules/keras_ocr | date | 110 | 0.0 | 1.0 |  | 0 | 1.0 |
| rules/keras_ocr | address | 110 | 0.473 | 1.0 |  | 0 | 1.0 |
| rules/keras_ocr | total | 110 | 0.0 | 1.0 |  | 0 | 1.0 |
| rules/keras_ocr | ALL | 440 | 0.307 | 1.0 |  | 0 | 1.0 |
| rules/merge | company | 110 | 0.855 | 0.236 | 1.0 | 0 | 1.0 |
| rules/merge | date | 110 | 0.836 | 0.3 | 0.961 | 3 | 0.833 |
| rules/merge | address | 110 | 0.764 | 0.445 | 1.0 | 0 | 1.0 |
| rules/merge | total | 110 | 0.891 | 0.4 | 1.0 | 0 | 1.0 |
| rules/merge | ALL | 440 | 0.836 | 0.345 | 0.99 | 3 | 0.958 |
| rules/merge_ml | company | 110 | 0.864 | 0.236 | 1.0 | 0 | 1.0 |
| rules/merge_ml | date | 110 | 0.882 | 0.236 | 1.0 | 0 | 1.0 |
| rules/merge_ml | address | 110 | 0.809 | 0.427 | 1.0 | 0 | 1.0 |
| rules/merge_ml | total | 110 | 0.891 | 0.227 | 0.988 | 1 | 0.917 |
| rules/merge_ml | ALL | 440 | 0.861 | 0.282 | 0.997 | 1 | 0.984 |
| rules/paddleocr | company | 110 | 0.855 | 0.245 | 0.988 | 1 | 0.938 |
| rules/paddleocr | date | 110 | 0.655 | 0.264 | 0.84 | 13 | 0.658 |
| rules/paddleocr | address | 110 | 0.691 | 0.5 | 0.964 | 2 | 0.941 |
| rules/paddleocr | total | 110 | 0.891 | 0.255 | 1.0 | 0 | 1.0 |
| rules/paddleocr | ALL | 440 | 0.773 | 0.316 | 0.947 | 16 | 0.84 |
| rules/paddleocr_ml | company | 110 | 0.836 | 0.255 | 0.963 | 3 | 0.833 |
| rules/paddleocr_ml | date | 110 | 0.555 | 0.4 | 0.879 | 8 | 0.837 |
| rules/paddleocr_ml | address | 110 | 0.609 | 0.509 | 0.963 | 2 | 0.953 |
| rules/paddleocr_ml | total | 110 | 0.873 | 0.336 | 1.0 | 0 | 1.0 |
| rules/paddleocr_ml | ALL | 440 | 0.718 | 0.375 | 0.953 | 13 | 0.895 |
| rules/rapidocr | company | 110 | 0.8 | 0.5 | 0.927 | 4 | 0.818 |
| rules/rapidocr | date | 110 | 0.827 | 0.473 | 0.948 | 3 | 0.842 |
| rules/rapidocr | address | 110 | 0.736 | 0.482 | 1.0 | 0 | 1.0 |
| rules/rapidocr | total | 110 | 0.836 | 0.545 | 1.0 | 0 | 1.0 |
| rules/rapidocr | ALL | 440 | 0.8 | 0.5 | 0.968 | 7 | 0.92 |
| rules/rapidocr_ml | company | 110 | 0.864 | 0.182 | 0.933 | 6 | 0.6 |
| rules/rapidocr_ml | date | 110 | 0.836 | 0.191 | 1.0 | 0 | 1.0 |
| rules/rapidocr_ml | address | 110 | 0.809 | 0.391 | 1.0 | 0 | 1.0 |
| rules/rapidocr_ml | total | 110 | 0.891 | 0.2 | 0.989 | 1 | 0.917 |
| rules/rapidocr_ml | ALL | 440 | 0.85 | 0.241 | 0.979 | 7 | 0.894 |
| rules/tesseract | company | 110 | 0.782 | 0.518 | 1.0 | 0 | 1.0 |
| rules/tesseract | date | 110 | 0.7 | 0.564 | 1.0 | 0 | 1.0 |
| rules/tesseract | address | 110 | 0.682 | 0.618 | 1.0 | 0 | 1.0 |
| rules/tesseract | total | 110 | 0.555 | 0.7 | 0.909 | 3 | 0.939 |
| rules/tesseract | ALL | 440 | 0.68 | 0.6 | 0.983 | 3 | 0.979 |
| rules/tesseract_ml | company | 110 | 0.782 | 0.518 | 1.0 | 0 | 1.0 |
| rules/tesseract_ml | date | 110 | 0.673 | 0.536 | 1.0 | 0 | 1.0 |
| rules/tesseract_ml | address | 110 | 0.682 | 0.636 | 1.0 | 0 | 1.0 |
| rules/tesseract_ml | total | 110 | 0.555 | 0.691 | 0.912 | 3 | 0.939 |
| rules/tesseract_ml | ALL | 440 | 0.673 | 0.595 | 0.983 | 3 | 0.979 |
| vlm | company | 100 | 0.95 | 0.0 | 0.95 | 5 | 0.0 |
| vlm | date | 100 | 0.93 | 0.0 | 0.93 | 7 | 0.0 |
| vlm | address | 100 | 0.93 | 0.05 | 0.979 | 2 | 0.714 |
| vlm | total | 100 | 0.98 | 0.0 | 0.98 | 2 | 0.0 |
| vlm | ALL | 400 | 0.948 | 0.013 | 0.959 | 16 | 0.238 |

## Accuracy per receipt set

| set | rules/easyocr | rules/keras_ocr | rules/merge | rules/merge_ml | rules/paddleocr | rules/paddleocr_ml | rules/rapidocr | rules/rapidocr_ml | rules/tesseract | rules/tesseract_ml | vlm |
|---|---|---|---|---|---|---|---|---|---|---|---|
| pos_01 | 0.636 | 0.386 | 0.864 | 0.932 | 0.818 | 0.727 | 0.818 | 0.932 | 0.614 | 0.636 | 0.975 |
| pos_02 | 0.659 | 0.295 | 0.886 | 0.909 | 0.864 | 0.75 | 0.841 | 0.909 | 0.841 | 0.841 | 0.975 |
| pos_03 | 0.205 | 0.0 | 0.455 | 0.364 | 0.341 | 0.318 | 0.455 | 0.25 | 0.136 | 0.159 | 0.875 |
| pos_04 | 0.682 | 0.409 | 0.818 | 0.932 | 0.682 | 0.795 | 0.818 | 0.932 | 0.795 | 0.795 | 0.975 |
| pos_05 | 0.5 | 0.295 | 0.886 | 0.932 | 0.705 | 0.705 | 0.795 | 0.932 | 0.841 | 0.75 | 0.9 |
| pos_06 | 0.682 | 0.364 | 0.909 | 0.909 | 0.909 | 0.886 | 0.864 | 0.909 | 0.864 | 0.841 | 0.925 |
| pos_07 | 0.682 | 0.409 | 0.886 | 0.909 | 0.886 | 0.795 | 0.864 | 0.909 | 0.682 | 0.682 | 1.0 |
| pos_08 | 0.659 | 0.432 | 0.886 | 0.909 | 0.886 | 0.727 | 0.886 | 0.909 | 0.773 | 0.75 | 0.975 |
| pos_09 | 0.568 | 0.273 | 0.909 | 0.909 | 0.909 | 0.886 | 0.841 | 0.909 | 0.705 | 0.705 | 1.0 |
| pos_10 | 0.477 | 0.205 | 0.864 | 0.909 | 0.727 | 0.591 | 0.818 | 0.909 | 0.545 | 0.568 | 0.875 |
