# Image cleaning experiments (on flattened receipt_test images, CER, lower is better)
* fixes_*_cer.csv : every fix tried alone, per damage type. `none` = no fix. Kept: shadow, sharpen_strong, upscale.
  Dropped: denoise (worse on Gaussian blur), stretch (no gain), deskew (flattening already straightens).
* fixes_*_per_image.csv : same per image, with measured blur, brightness (bright), noise, shade, skew, width.
* superres_cer.csv : plain 2x bicubic vs ESPCN / FSRCNN super-resolution on the 10 noise_lowres images.
  No clear gain over bicubic (RapidOCR 0.287 vs 0.287/0.288; Tesseract 0.456 vs 0.489/0.452), so bicubic is kept.
  EDSR was tried too: ~4 GB RAM and minutes per image on CPU, so it was not evaluated.
