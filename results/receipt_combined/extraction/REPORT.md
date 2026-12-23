# Field extraction: rules + layout vs VLM JSON

Each set = 1 original (pos_XX) + its 10 damaged copies, all compared to the VLM reading of the original pos image. Scores are agreement with that reading, not true accuracy.
A field is flagged for review when confidence < 0.7.

## Per method and field

| method | field | n | accuracy | flagged | accuracy_unflagged | silent_errors | wrong_flagged |
|---|---|---|---|---|---|---|---|
| rules/keras_ocr | company | 110 | 0.791 | 1.0 |  | 0 | 1.0 |
| rules/keras_ocr | date | 110 | 0.0 | 1.0 |  | 0 | 1.0 |
| rules/keras_ocr | address | 110 | 0.482 | 1.0 |  | 0 | 1.0 |
| rules/keras_ocr | total | 110 | 0.0 | 1.0 |  | 0 | 1.0 |
| rules/keras_ocr | ALL | 440 | 0.318 | 1.0 |  | 0 | 1.0 |
| rules/merge_ml | company | 110 | 0.891 | 0.173 | 1.0 | 0 | 1.0 |
| rules/merge_ml | date | 110 | 0.973 | 0.155 | 1.0 | 0 | 1.0 |
| rules/merge_ml | address | 110 | 0.891 | 0.382 | 1.0 | 0 | 1.0 |
| rules/merge_ml | total | 110 | 0.964 | 0.155 | 0.989 | 1 | 0.75 |
| rules/merge_ml | ALL | 440 | 0.93 | 0.216 | 0.997 | 1 | 0.968 |
| rules/paddleocr | company | 110 | 0.891 | 0.218 | 0.988 | 1 | 0.917 |
| rules/paddleocr | date | 110 | 0.727 | 0.2 | 0.852 | 13 | 0.567 |
| rules/paddleocr | address | 110 | 0.745 | 0.464 | 0.949 | 3 | 0.893 |
| rules/paddleocr | total | 110 | 0.973 | 0.191 | 1.0 | 0 | 1.0 |
| rules/paddleocr | ALL | 440 | 0.834 | 0.268 | 0.947 | 17 | 0.767 |
| rules/paddleocr_ml | company | 110 | 0.873 | 0.227 | 0.965 | 3 | 0.786 |
| rules/paddleocr_ml | date | 110 | 0.627 | 0.336 | 0.89 | 8 | 0.805 |
| rules/paddleocr_ml | address | 110 | 0.664 | 0.473 | 0.948 | 3 | 0.919 |
| rules/paddleocr_ml | total | 110 | 0.955 | 0.273 | 1.0 | 0 | 1.0 |
| rules/paddleocr_ml | ALL | 440 | 0.78 | 0.327 | 0.953 | 14 | 0.856 |
| rules/rapidocr | company | 110 | 0.845 | 0.455 | 0.933 | 4 | 0.765 |
| rules/rapidocr | date | 110 | 0.909 | 0.382 | 0.956 | 3 | 0.7 |
| rules/rapidocr | address | 110 | 0.818 | 0.427 | 1.0 | 0 | 1.0 |
| rules/rapidocr | total | 110 | 0.927 | 0.464 | 1.0 | 0 | 1.0 |
| rules/rapidocr | ALL | 440 | 0.875 | 0.432 | 0.972 | 7 | 0.873 |
| rules/rapidocr_ml | company | 110 | 0.891 | 0.173 | 0.945 | 5 | 0.583 |
| rules/rapidocr_ml | date | 110 | 0.927 | 0.1 | 1.0 | 0 | 1.0 |
| rules/rapidocr_ml | address | 110 | 0.891 | 0.336 | 1.0 | 0 | 1.0 |
| rules/rapidocr_ml | total | 110 | 0.964 | 0.127 | 0.99 | 1 | 0.75 |
| rules/rapidocr_ml | ALL | 440 | 0.918 | 0.184 | 0.983 | 6 | 0.833 |
| rules/tesseract | company | 110 | 0.827 | 0.491 | 1.0 | 0 | 1.0 |
| rules/tesseract | date | 110 | 0.745 | 0.545 | 1.0 | 0 | 1.0 |
| rules/tesseract | address | 110 | 0.755 | 0.6 | 1.0 | 0 | 1.0 |
| rules/tesseract | total | 110 | 0.582 | 0.7 | 0.909 | 3 | 0.935 |
| rules/tesseract | ALL | 440 | 0.727 | 0.584 | 0.984 | 3 | 0.975 |
| rules/tesseract_ml | company | 110 | 0.827 | 0.491 | 1.0 | 0 | 1.0 |
| rules/tesseract_ml | date | 110 | 0.718 | 0.518 | 1.0 | 0 | 1.0 |
| rules/tesseract_ml | address | 110 | 0.755 | 0.609 | 1.0 | 0 | 1.0 |
| rules/tesseract_ml | total | 110 | 0.582 | 0.691 | 0.912 | 3 | 0.935 |
| rules/tesseract_ml | ALL | 440 | 0.72 | 0.577 | 0.984 | 3 | 0.976 |
| vlm | company | 100 | 0.95 | 0.0 | 0.95 | 5 | 0.0 |
| vlm | date | 100 | 0.93 | 0.0 | 0.93 | 7 | 0.0 |
| vlm | address | 100 | 0.93 | 0.05 | 0.979 | 2 | 0.714 |
| vlm | total | 100 | 0.98 | 0.0 | 0.98 | 2 | 0.0 |
| vlm | ALL | 400 | 0.948 | 0.013 | 0.959 | 16 | 0.238 |

## Accuracy per receipt set

| set | rules/keras_ocr | rules/merge_ml | rules/paddleocr | rules/paddleocr_ml | rules/rapidocr | rules/rapidocr_ml | rules/tesseract | rules/tesseract_ml | vlm |
|---|---|---|---|---|---|---|---|---|---|
| pos_01 | 0.409 | 1.0 | 0.841 | 0.75 | 0.886 | 1.0 | 0.659 | 0.682 | 0.975 |
| pos_02 | 0.295 | 0.955 | 0.932 | 0.818 | 0.909 | 0.955 | 0.886 | 0.886 | 0.975 |
| pos_03 | 0.0 | 0.409 | 0.386 | 0.364 | 0.477 | 0.295 | 0.136 | 0.159 | 0.875 |
| pos_04 | 0.409 | 1.0 | 0.727 | 0.841 | 0.886 | 1.0 | 0.886 | 0.886 | 0.975 |
| pos_05 | 0.295 | 0.977 | 0.727 | 0.727 | 0.864 | 0.977 | 0.909 | 0.818 | 0.9 |
| pos_06 | 0.386 | 1.0 | 1.0 | 0.977 | 0.955 | 1.0 | 0.932 | 0.909 | 0.925 |
| pos_07 | 0.409 | 1.0 | 0.977 | 0.886 | 0.955 | 1.0 | 0.727 | 0.727 | 1.0 |
| pos_08 | 0.477 | 0.977 | 0.977 | 0.818 | 0.977 | 0.977 | 0.818 | 0.795 | 0.975 |
| pos_09 | 0.295 | 0.977 | 0.977 | 0.955 | 0.932 | 0.977 | 0.75 | 0.75 | 1.0 |
| pos_10 | 0.205 | 1.0 | 0.795 | 0.659 | 0.909 | 1.0 | 0.568 | 0.591 | 0.875 |
