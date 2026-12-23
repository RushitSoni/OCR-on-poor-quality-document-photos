# Motion-blur add-on

Install (from your project root):
    git apply integration.patch                # 3 small edits: config.py (flag + 2 datasets), runner.py (1 call)
    copy ocr_lab/motion_deblur.py -> ocr_lab/ ; copy run_motion_pipeline.py -> project root

Run (receipt_clean must already exist):
    python run_motion_pipeline.py --engines rapidocr paddleocr tesseract

It re-runs only the blur_motion photos with motion-blur removal (results/receipt_motion/), builds
results/receipt_combined/ (receipt_clean everywhere, receipt_motion for blur_motion), runs your normal
analysis on it, and prints before/after CER. For field extraction, set DATASET = "receipt_combined"
in run_extraction.py.

Settings (top of ocr_lab/motion_deblur.py), all frozen after tuning on a separate set:
    MIN_STRENGTH 12   NOISE 0.005   MIN_LEN/MAX_LEN 8/70   TILE 256   N_TILES 12
