"""
Stages 0-8 of your original pipeline (classical computer vision).

* Stages 1-6 are the "learning" experiments (channels, thresholds, denoising,
  morphology, deskew). They are only executed when `debug=True` and they save
  the SAME figure file names your main.py produced.
* Stages 7-8 (text detection + cropping) are the functional core and always run.
"""
from __future__ import annotations

import json
import logging
import shutil
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")  # batch mode: never block on plt.show()
import matplotlib.pyplot as plt
import numpy as np

from .config import PipelineParams

logger = logging.getLogger(__name__)


# ------------------------------------------------------------------
# helpers
# ------------------------------------------------------------------
def _save_grid(items, path: Path, cols: int, figsize, dpi: int = 150) -> None:
    rows = (len(items) + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=figsize)
    axes = np.atleast_1d(axes).reshape(-1)
    for ax in axes:
        ax.axis("off")
    for ax, (img, title) in zip(axes, items):
        if img.ndim == 3:
            ax.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        else:
            ax.imshow(img, cmap="gray")
        ax.set_title(title)
    fig.tight_layout()
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def _imwrite(path: Path, img: np.ndarray) -> None:
    cv2.imwrite(str(path), img)


def pixel_scale(width: int, params: PipelineParams, scale_params: bool) -> float:
    """1.0 for your book pages (exact original behaviour)."""
    return width / params.reference_width if scale_params else 1.0


# ------------------------------------------------------------------
# STAGE 0 - load + inspect
# ------------------------------------------------------------------
def stage0_load(path: Path) -> np.ndarray:
    # imdecode(fromfile) also works with non-ASCII Windows paths
    data = np.fromfile(str(path), dtype=np.uint8)
    image = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(f"Could not load image: {path}")
    h, w, c = image.shape
    logger.info("Loaded %s | shape=%s dtype=%s min=%d max=%d",
                Path(path).name, image.shape, image.dtype, image.min(), image.max())
    return image


# ------------------------------------------------------------------
# STAGE 1 - channels + grayscale
# ------------------------------------------------------------------
def stage1_grayscale(image: np.ndarray, out_dir: Path | None = None) -> np.ndarray:
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    if out_dir is not None:
        blue, green, red = image[:, :, 0], image[:, :, 1], image[:, :, 2]
        y, x = min(100, image.shape[0] - 1), min(100, image.shape[1] - 1)
        b, g, r = (int(v) for v in image[y, x])
        manual = 0.114 * b + 0.587 * g + 0.299 * r
        logger.info("Pixel (%d,%d) BGR=%s manual_gray=%.2f opencv_gray=%d",
                    x, y, (b, g, r), manual, gray[y, x])
        for name, ch in [("blue", blue), ("green", green), ("red", red)]:
            _imwrite(out_dir / f"{name}_channel.png", ch)
        _imwrite(out_dir / "grayscale.png", gray)
        _save_grid(
            [(image, "Original Image (RGB)"), (blue, "Blue Channel"),
             (green, "Green Channel"), (red, "Red Channel"),
             (gray, "Grayscale Image")],
            out_dir / "stage_1_visualization.png", cols=3, figsize=(15, 9))
    return gray


# ------------------------------------------------------------------
# STAGE 2 - histogram + global thresholding
# ------------------------------------------------------------------
def stage2_thresholding(gray, params: PipelineParams, out_dir: Path | None = None):
    _, binary_manual = cv2.threshold(gray, params.manual_threshold, 255, cv2.THRESH_BINARY)
    otsu_value, binary_otsu = cv2.threshold(
        gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    logger.info("Stage 2 | manual=%d | otsu=%.0f", params.manual_threshold, otsu_value)

    if out_dir is not None:
        hist = cv2.calcHist([gray], [0], None, [256], [0, 256])
        plt.figure(figsize=(10, 4))
        plt.plot(hist)
        plt.title("Grayscale Image Histogram")
        plt.xlabel("Pixel Intensity (0-255)")
        plt.ylabel("Number of Pixels")
        plt.xlim([0, 256])
        plt.grid()
        plt.savefig(out_dir / "grayscale_histogram.png", dpi=150)
        plt.close()
        _imwrite(out_dir / "binary_manual.png", binary_manual)
        _imwrite(out_dir / "binary_otsu.png", binary_otsu)
        _save_grid(
            [(gray, "Original Grayscale"),
             (binary_manual, f"Manual Threshold: {params.manual_threshold}"),
             (binary_otsu, f"Otsu Threshold: {otsu_value:.0f}")],
            out_dir / "stage_2_comparison.png", cols=3, figsize=(15, 6))
    return binary_manual, binary_otsu, float(otsu_value)


# ------------------------------------------------------------------
# STAGE 3 - adaptive thresholding
# ------------------------------------------------------------------
def stage3_adaptive(gray, binary_otsu, params: PipelineParams, out_dir: Path):
    mean_ = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C,
                                  cv2.THRESH_BINARY, params.adaptive_block_size,
                                  params.adaptive_c)
    gauss = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                  cv2.THRESH_BINARY, params.adaptive_block_size,
                                  params.adaptive_c)
    _imwrite(out_dir / "binary_adaptive_mean.png", mean_)
    _imwrite(out_dir / "binary_adaptive_gaussian.png", gauss)
    _save_grid([(gray, "Original Grayscale"), (binary_otsu, "Otsu Threshold"),
                (mean_, "Adaptive Mean"), (gauss, "Adaptive Gaussian")],
               out_dir / "stage_3_comparison.png", cols=2, figsize=(16, 8))


# ------------------------------------------------------------------
# STAGE 4 - denoising (+ controlled noise experiment + PSNR)
# ------------------------------------------------------------------
def stage4_denoise(gray, params: PipelineParams, out_dir: Path) -> dict:
    gaussian = cv2.GaussianBlur(gray, (5, 5), 0)
    median = cv2.medianBlur(gray, 5)
    bilateral = cv2.bilateralFilter(gray, 9, 75, 75)
    for name, img in [("gaussian_blur", gaussian), ("median_blur", median),
                      ("bilateral_blur", bilateral)]:
        _imwrite(out_dir / f"{name}.png", img)
    _save_grid([(gray, "Original Grayscale"), (gaussian, "Gaussian Blur"),
                (median, "Median Blur"), (bilateral, "Bilateral Filter")],
               out_dir / "stage_4_comparison.png", cols=2, figsize=(14, 10))

    # 4.1 controlled noise experiment (reproducible)
    rng = np.random.default_rng(params.noise_seed)
    noise = rng.normal(0, params.noise_sigma, size=gray.shape)
    noisy = np.clip(gray.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    n_gauss = cv2.GaussianBlur(noisy, (5, 5), 0)
    n_median = cv2.medianBlur(noisy, 5)
    n_bilat = cv2.bilateralFilter(noisy, 9, 75, 75)
    _imwrite(out_dir / "noisy_image.png", noisy)
    _save_grid([(noisy, "Noisy Input"), (n_gauss, "Gaussian Denoising"),
                (n_median, "Median Denoising"), (n_bilat, "Bilateral Denoising")],
               out_dir / "stage_4_noise_experiment.png", cols=2, figsize=(14, 10))

    # 4.2 quality metrics
    metrics = {}
    for name, img in [("noisy", noisy), ("gaussian", n_gauss),
                      ("median", n_median), ("bilateral", n_bilat)]:
        mse = float(np.mean((gray.astype(np.float32) - img.astype(np.float32)) ** 2))
        psnr = float(cv2.PSNR(gray, img))
        metrics[name] = {"mse": round(mse, 2), "psnr_db": round(psnr, 2)}
        logger.info("Stage 4.2 | %-9s MSE=%.2f PSNR=%.2f dB", name, mse, psnr)
    return metrics


# ------------------------------------------------------------------
# STAGE 5 - morphology (+ kernel size experiment)
# ------------------------------------------------------------------
def stage5_morphology(binary_otsu, out_dir: Path) -> None:
    binary_morph = cv2.bitwise_not(binary_otsu)  # white = foreground
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    eroded = cv2.erode(binary_morph, kernel, iterations=1)
    dilated = cv2.dilate(binary_morph, kernel, iterations=1)
    opened = cv2.morphologyEx(binary_morph, cv2.MORPH_OPEN, kernel)
    closed = cv2.morphologyEx(binary_morph, cv2.MORPH_CLOSE, kernel)
    for name, img in [("binary_morph_input", binary_morph), ("eroded", eroded),
                      ("dilated", dilated), ("opened", opened), ("closed", closed)]:
        _imwrite(out_dir / f"{name}.png", img)
    _save_grid([(binary_morph, "Inverted Otsu Input"), (eroded, "Erosion"),
                (dilated, "Dilation"), (opened, "Opening"), (closed, "Closing")],
               out_dir / "stage_5_comparison.png", cols=3, figsize=(16, 10))

    items = []
    for size in (2, 3, 5):
        k = cv2.getStructuringElement(cv2.MORPH_RECT, (size, size))
        items.append((cv2.erode(binary_morph, k), f"Erosion: {size}x{size}"))
        items.append((cv2.dilate(binary_morph, k), f"Dilation: {size}x{size}"))
    _save_grid(items, out_dir / "stage_5_kernel_experiment.png", cols=2, figsize=(12, 12))


# ------------------------------------------------------------------
# STAGE 6 - deskew
# ------------------------------------------------------------------
def estimate_skew_angle(gray: np.ndarray) -> float:
    """Canny -> HoughLinesP -> median angle of near-horizontal lines."""
    height, width = gray.shape
    edges = cv2.Canny(gray, 50, 150, apertureSize=3)
    lines = cv2.HoughLinesP(edges, rho=1, theta=np.pi / 180, threshold=50,
                            minLineLength=width // 5, maxLineGap=20)
    if lines is None:
        return 0.0
    angles = []
    for x1, y1, x2, y2 in lines.reshape(-1, 4):
        dx, dy = x2 - x1, y2 - y1
        if dx == 0 and dy == 0:
            continue
        angle = float(np.degrees(np.arctan2(dy, dx)))
        if abs(angle) <= 15:
            angles.append(angle)
    return float(np.median(angles)) if angles else 0.0


def rotate_image(gray: np.ndarray, angle: float) -> np.ndarray:
    h, w = gray.shape
    matrix = cv2.getRotationMatrix2D((w // 2, h // 2), angle, 1.0)
    return cv2.warpAffine(gray, matrix, (w, h), flags=cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_CONSTANT, borderValue=255)


def stage6_deskew_demo(gray, params: PipelineParams, out_dir: Path) -> dict:
    """Your original controlled experiment: tilt by a KNOWN angle, estimate, fix."""
    tilted = rotate_image(gray, params.known_tilt)
    edges = cv2.Canny(tilted, 50, 150, apertureSize=3)
    estimated = estimate_skew_angle(tilted)
    corrected = rotate_image(tilted, estimated)
    remaining = abs(params.known_tilt + estimated)
    logger.info("Stage 6 | known=%.1f estimated=%.3f remaining_error=%.3f deg",
                params.known_tilt, estimated, remaining)
    _imwrite(out_dir / "tilted_image.png", tilted)
    _imwrite(out_dir / "deskew_edges.png", edges)
    _imwrite(out_dir / "deskew_corrected.png", corrected)
    _save_grid([(gray, "Original Grayscale"), (tilted, "Artificially Tilted"),
                (edges, "Canny Edge Detection"), (corrected, "Deskewed Result")],
               out_dir / "stage_6_deskew_comparison.png", cols=2, figsize=(14, 10))
    return {"known_tilt": params.known_tilt, "estimated": round(estimated, 3),
            "remaining_error": round(remaining, 3)}


# ------------------------------------------------------------------
# STAGES 1-6 together
# ------------------------------------------------------------------
def run_diagnostic_stages(image, gray, params: PipelineParams, out_dir: Path) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    stage1_grayscale(image, out_dir)
    _, binary_otsu, otsu_value = stage2_thresholding(gray, params, out_dir)
    stage3_adaptive(gray, binary_otsu, params, out_dir)
    denoise = stage4_denoise(gray, params, out_dir)
    stage5_morphology(binary_otsu, out_dir)
    deskew = stage6_deskew_demo(gray, params, out_dir)
    return {"otsu_threshold": otsu_value, "denoise": denoise, "deskew_demo": deskew}


# ------------------------------------------------------------------
# STAGE 7 - text detection (Otsu -> dilate -> contours -> filter)
# ------------------------------------------------------------------
def filter_boxes(raw_boxes, width: int, height: int, s: float):
    """Your 7 filtering rules. s=1.0 reproduces the original numbers exactly."""
    margin = max(3, round(3 * s))
    kept = []
    for x, y, w, h in raw_boxes:
        area = w * h
        aspect = w / float(h)
        if area < 30 * s * s or w < 8 * s or h < 5 * s:               # rule 1
            continue
        if w > 0.90 * width and h > 0.75 * height:                    # rule 2
            continue
        if w > 0.75 * width and h < 15 * s:                           # rule 3
            continue
        if h > 0.75 * height and w < 15 * s:                          # rule 4
            continue
        if (x <= margin or y <= margin or x + w >= width - margin
                or y + h >= height - margin):                         # rule 5
            continue
        if h > 60 * s:                                                # rule 6
            continue
        if aspect < 0.25 and area < 100 * s * s:                      # rule 7
            continue
        kept.append((x, y, w, h))
    kept.sort(key=lambda b: (b[1], b[0]))
    return kept


def stage7_detect(gray, params: PipelineParams, s: float,
                  out_dir: Path | None = None, debug: bool = False):
    """Returns (selected_boxes, info). In debug mode all 3 kernels are compared."""
    height, width = gray.shape
    _, binary_text = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    kernels = params.detection_kernels if debug else (params.selected_kernel,)
    experiments = {}
    for kw, kh in kernels:
        kernel_size = (max(1, round(kw * s)), max(1, round(kh * s)))
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, kernel_size)
        grouped = cv2.dilate(binary_text, kernel, iterations=1)
        contours, _ = cv2.findContours(grouped.copy(), cv2.RETR_EXTERNAL,
                                       cv2.CHAIN_APPROX_SIMPLE)
        raw = [cv2.boundingRect(c) for c in contours]
        boxes = filter_boxes(raw, width, height, s)
        name = f"{kw}x{kh}"
        experiments[name] = {"grouped": grouped, "raw": len(raw), "boxes": boxes,
                             "kernel_px": kernel_size}
        logger.info("Stage 7 | kernel %s (%s px) raw=%d filtered=%d",
                    name, kernel_size, len(raw), len(boxes))

        if debug and out_dir is not None:
            vis = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
            for i, (x, y, w, h) in enumerate(boxes):
                cv2.rectangle(vis, (x, y), (x + w, y + h), (0, 0, 255), 2)
                cv2.putText(vis, str(i + 1), (x, max(y - 5, 15)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 0, 0), 1)
            _imwrite(out_dir / f"grouped_{name}.png", grouped)
            _imwrite(out_dir / f"detection_{name}.png", vis)
            experiments[name]["vis"] = vis

    selected_name = f"{params.selected_kernel[0]}x{params.selected_kernel[1]}"
    if debug and out_dir is not None:
        _imwrite(out_dir / "detection_binary.png", binary_text)
        items = []
        for name, r in experiments.items():
            items.append((r["grouped"], f"Grouped Text: {name}"))
        for name, r in experiments.items():
            items.append((r["vis"], f"Filtered Boxes: {name}\nRaw: {r['raw']} | "
                                    f"Filtered: {len(r['boxes'])}"))
        _save_grid(items, out_dir / "stage_7_kernel_comparison.png", cols=3,
                   figsize=(18, 12))
        _imwrite(out_dir / "text_detection_boxes.png", experiments[selected_name]["vis"])

    selected = experiments[selected_name]
    return selected["boxes"], {"kernel": selected_name,
                               "raw_boxes": selected["raw"],
                               "filtered_boxes": len(selected["boxes"])}


# ------------------------------------------------------------------
# STAGE 8 - crop regions
# ------------------------------------------------------------------
def stage8_crop(gray, boxes, params: PipelineParams, s: float, crop_dir: Path,
                debug_dir: Path | None = None) -> list[dict]:
    if crop_dir.exists():
        shutil.rmtree(crop_dir)          # never mix crops from an older run
    crop_dir.mkdir(parents=True, exist_ok=True)

    x_pad, y_pad = round(params.x_padding * s), round(params.y_padding * s)
    H, W = gray.shape
    regions = []
    for i, (x, y, w, h) in enumerate(sorted(boxes, key=lambda b: (b[1], b[0])), 1):
        x1, y1 = max(0, x - x_pad), max(0, y - y_pad)
        x2, y2 = min(W, x + w + x_pad), min(H, y + h + y_pad)
        crop = gray[y1:y2, x1:x2]
        if crop.size == 0:
            continue
        path = crop_dir / f"region_{i:02d}.png"
        cv2.imwrite(str(path), crop)
        regions.append({"region_id": i, "bbox": [int(x), int(y), int(w), int(h)],
                        "crop_shape": list(crop.shape), "path": str(path)})

    (crop_dir.parent / "boxes.json").write_text(json.dumps(regions, indent=2))
    logger.info("Stage 8 | cropped %d regions -> %s", len(regions), crop_dir)

    if debug_dir is not None and regions:
        shown = regions[:30]
        items = [(cv2.imread(r["path"], cv2.IMREAD_GRAYSCALE), f"Region {r['region_id']}")
                 for r in shown]
        _save_grid(items, debug_dir / "stage_8_cropped_regions.png", cols=3,
                   figsize=(15, max(2.5, ((len(items) + 2) // 3) * 2.5)))
    return regions