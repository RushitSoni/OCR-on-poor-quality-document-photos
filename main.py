
import cv2
import numpy as np
import matplotlib.pyplot as plt
import os
import logging
from pathlib import Path

# ==========================================
# 1. PROJECT CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

IMAGE_PATH = BASE_DIR / "data" / "input" / "01_machine_learning.png"

OUTPUT_DIR = BASE_DIR / "data" / "output"
LOG_DIR = BASE_DIR / "logs"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
LOG_DIR.mkdir(parents=True, exist_ok=True)


# ==========================================
# 2. LOGGING CONFIGURATION
# ==========================================

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    handlers=[
        logging.FileHandler(LOG_DIR / "ocr_pipeline.log"),
        logging.StreamHandler()
    ]
)

logger = logging.getLogger(__name__)


# ==========================================
# 3. LOAD IMAGE
# ==========================================

logger.info("Starting OCR project")

logger.info(f"Loading image: {IMAGE_PATH}")

image = cv2.imread(str(IMAGE_PATH))

if image is None:
    raise FileNotFoundError(f"Could not load image: {IMAGE_PATH}")

logger.info("Image loaded successfully")


# ==========================================
# 4. INSPECT IMAGE
# ==========================================

print("\n========== IMAGE INFORMATION ==========")

print("Image shape:", image.shape)
print("Image dimensions:", image.ndim)
print("Image data type:", image.dtype)
print("Image size in memory:", image.nbytes, "bytes")

height, width, channels = image.shape

print("Height:", height)
print("Width:", width)
print("Channels:", channels)

print("Minimum pixel value:", image.min())
print("Maximum pixel value:", image.max())


# ==========================================
# 5. INSPECT ONE PIXEL
# ==========================================

y, x = 100, 100

pixel = image[y, x]

print("\n========== PIXEL INFORMATION ==========")

print(f"Pixel location: ({x}, {y})")
print("Pixel values (BGR):", pixel)


# ==========================================
# 6. DISPLAY IMAGE
# ==========================================

# OpenCV loads images in BGR format.
# Matplotlib expects RGB format.

image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

plt.figure(figsize=(10, 8))

plt.imshow(image_rgb)
plt.title("Original Book Page")
plt.axis("off")

plt.show()

logger.info("Stage 0 completed successfully")




# ==========================================
# 7. INSPECT INDIVIDUAL COLOR CHANNELS
# ==========================================

logger.info("Inspecting individual color channels")

# OpenCV channel order: B, G, R

blue_channel = image[:, :, 0]
green_channel = image[:, :, 1]
red_channel = image[:, :, 2]

print("\n========== CHANNEL INFORMATION ==========")

for name, channel in [
    ("Blue", blue_channel),
    ("Green", green_channel),
    ("Red", red_channel)
]:
    print(f"\n{name} channel")
    print("Shape:", channel.shape)
    print("Data type:", channel.dtype)
    print("Min:", channel.min())
    print("Max:", channel.max())

# ==========================================
# 8. CONVERT BGR IMAGE TO GRAYSCALE
# ==========================================

logger.info("Starting grayscale conversion")

gray_image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

print("\n========== GRAYSCALE INFORMATION ==========")

print("Original shape:", image.shape)
print("Grayscale shape:", gray_image.shape)
print("Grayscale dimensions:", gray_image.ndim)
print("Grayscale data type:", gray_image.dtype)
print("Grayscale memory:", gray_image.nbytes, "bytes")
print("Grayscale min:", gray_image.min())
print("Grayscale max:", gray_image.max())

# ==========================================
# 9. VERIFY GRAYSCALE MATHEMATICS
# ==========================================

b, g, r = image[y, x]

manual_gray = (
    0.114 * b +
    0.587 * g +
    0.299 * r
)

opencv_gray = gray_image[y, x]

print("\n========== PIXEL CONVERSION ==========")

print("Original BGR:", image[y, x])
print("Manual grayscale calculation:", manual_gray)
print("OpenCV grayscale value:", opencv_gray)

# ==========================================
# 10. SAVE INTERMEDIATE RESULTS
# ==========================================

logger.info("Saving channel images and grayscale image")

cv2.imwrite(str(OUTPUT_DIR / "blue_channel.png"), blue_channel)
cv2.imwrite(str(OUTPUT_DIR / "green_channel.png"), green_channel)
cv2.imwrite(str(OUTPUT_DIR / "red_channel.png"), red_channel)
cv2.imwrite(str(OUTPUT_DIR / "grayscale.png"), gray_image)

# ==========================================
# 11. VISUALIZE ALL TRANSFORMATIONS
# ==========================================

logger.info("Displaying image transformations")

fig, axes = plt.subplots(2, 3, figsize=(15, 9))

axes[0, 0].imshow(image_rgb)
axes[0, 0].set_title("Original Image (RGB)")

axes[0, 1].imshow(blue_channel, cmap="gray")
axes[0, 1].set_title("Blue Channel")

axes[0, 2].imshow(green_channel, cmap="gray")
axes[0, 2].set_title("Green Channel")

axes[1, 0].imshow(red_channel, cmap="gray")
axes[1, 0].set_title("Red Channel")

axes[1, 1].imshow(gray_image, cmap="gray")
axes[1, 1].set_title("Grayscale Image")

axes[1, 2].axis("off")

for ax in axes.flat:
    ax.axis("off")

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "stage_1_visualization.png",
    dpi=150
)

plt.show()

logger.info("Stage 1 completed successfully")



# ==========================================
# STAGE 2: HISTOGRAM AND THRESHOLDING
# ==========================================

logger.info("Starting Stage 2: Histogram and Thresholding")

# ------------------------------------------
# 1. CALCULATE IMAGE HISTOGRAM
# ------------------------------------------

histogram = cv2.calcHist(
    [gray_image],
    [0],
    None,
    [256],
    [0, 256]
)

print("\n========== HISTOGRAM INFORMATION ==========")

print("Histogram shape:", histogram.shape)
print("Number of intensity bins:", len(histogram))
print("Pixels counted:", int(histogram.sum()))

# Example: number of pixels having intensity 100
print("Pixels with intensity 100:", int(histogram[100]))


# ------------------------------------------
# 2. VISUALIZE HISTOGRAM
# ------------------------------------------

plt.figure(figsize=(10, 4))

plt.plot(histogram)

plt.title("Grayscale Image Histogram")
plt.xlabel("Pixel Intensity (0-255)")
plt.ylabel("Number of Pixels")

plt.xlim([0, 256])
plt.grid()

plt.savefig(
    OUTPUT_DIR / "grayscale_histogram.png",
    dpi=150
)

plt.show()


# ------------------------------------------
# 3. MANUAL GLOBAL THRESHOLDING
# ------------------------------------------

logger.info("Applying manual thresholding")

threshold_value = 180

_, binary_manual = cv2.threshold(
    gray_image,
    threshold_value,
    255,
    cv2.THRESH_BINARY
)

print("\n========== MANUAL THRESHOLDING ==========")

print("Threshold:", threshold_value)
print("Original shape:", gray_image.shape)
print("Binary shape:", binary_manual.shape)

print("Unique binary values:", np.unique(binary_manual))

print("Black pixels:", np.sum(binary_manual == 0))
print("White pixels:", np.sum(binary_manual == 255))





# ------------------------------------------
# 4. VERIFY INDIVIDUAL PIXELS
# ------------------------------------------

print("\n========== PIXEL THRESHOLD EXAMPLES ==========")

for row, col in [(100, 100), (200, 200), (300, 250)]:

    original_value = int(gray_image[row, col])
    binary_value = int(binary_manual[row, col])

    print(
        f"Position ({row}, {col}) | "
        f"Original: {original_value} | "
        f"Binary: {binary_value}"
    )


# ------------------------------------------
# 5. AUTOMATIC THRESHOLDING - OTSU
# ------------------------------------------

logger.info("Applying Otsu thresholding")

otsu_threshold, binary_otsu = cv2.threshold(
    gray_image,
    0,
    255,
    cv2.THRESH_BINARY + cv2.THRESH_OTSU
)

print("\n========== OTSU THRESHOLDING ==========")

print("Automatically selected threshold:", otsu_threshold)
print("Otsu output shape:", binary_otsu.shape)
print("Otsu unique values:", np.unique(binary_otsu))





print("\n========== THRESHOLD COMPARISON ==========")

for name, img in [
    ("Manual 180", binary_manual),
    ("Otsu 140", binary_otsu)
]:
    black_pixels = np.count_nonzero(img == 0)
    white_pixels = np.count_nonzero(img == 255)
    total_pixels = img.size

    print(f"\n{name}")
    print("Black pixels:", black_pixels)
    print("White pixels:", white_pixels)
    print("Black percentage:", round(black_pixels / total_pixels * 100, 2))
    print("White percentage:", round(white_pixels / total_pixels * 100, 2))


# ------------------------------------------
# 6. SAVE OUTPUTS
# ------------------------------------------

cv2.imwrite(
    str(OUTPUT_DIR / "binary_manual.png"),
    binary_manual
)

cv2.imwrite(
    str(OUTPUT_DIR / "binary_otsu.png"),
    binary_otsu
)


# ------------------------------------------
# 7. VISUAL COMPARISON
# ------------------------------------------

fig, axes = plt.subplots(1, 3, figsize=(15, 6))

axes[0].imshow(gray_image, cmap="gray")
axes[0].set_title("Original Grayscale")

axes[1].imshow(binary_manual, cmap="gray")
axes[1].set_title(f"Manual Threshold: {threshold_value}")

axes[2].imshow(binary_otsu, cmap="gray")
axes[2].set_title(f"Otsu Threshold: {otsu_threshold:.0f}")

for ax in axes:
    ax.axis("off")

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "stage_2_comparison.png",
    dpi=150
)

plt.show()

logger.info("Stage 2 completed successfully")



# ==========================================
# STAGE 3: ADAPTIVE THRESHOLDING
# ==========================================

logging.info("Starting Stage 3: Adaptive Thresholding")

# Parameters
block_size = 31
C = 10

# Method 1: Adaptive Mean Thresholding
binary_adaptive_mean = cv2.adaptiveThreshold(
    gray_image,
    255,
    cv2.ADAPTIVE_THRESH_MEAN_C,
    cv2.THRESH_BINARY,
    block_size,
    C
)

# Method 2: Adaptive Gaussian Thresholding
binary_adaptive_gaussian = cv2.adaptiveThreshold(
    gray_image,
    255,
    cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
    cv2.THRESH_BINARY,
    block_size,
    C
)

# Inspect outputs
print("\n========== ADAPTIVE THRESHOLDING ==========")

for name, img in [
    ("Adaptive Mean", binary_adaptive_mean),
    ("Adaptive Gaussian", binary_adaptive_gaussian)
]:
    black_pixels = np.count_nonzero(img == 0)
    white_pixels = np.count_nonzero(img == 255)

    print(f"\n{name}")
    print("Shape:", img.shape)
    print("Data type:", img.dtype)
    print("Black pixels:", black_pixels)
    print("White pixels:", white_pixels)
    print(
        "Black percentage:",
        round(black_pixels / img.size * 100, 2)
    )

# Save outputs
cv2.imwrite(
    str(OUTPUT_DIR / "binary_adaptive_mean.png"),
    binary_adaptive_mean
)

cv2.imwrite(
    str(OUTPUT_DIR / "binary_adaptive_gaussian.png"),
    binary_adaptive_gaussian
)

# Visual comparison
plt.figure(figsize=(16, 8))

plt.subplot(2, 2, 1)
plt.imshow(gray_image, cmap="gray")
plt.title("Original Grayscale")
plt.axis("off")

plt.subplot(2, 2, 2)
plt.imshow(binary_otsu, cmap="gray")
plt.title("Otsu Threshold")
plt.axis("off")

plt.subplot(2, 2, 3)
plt.imshow(binary_adaptive_mean, cmap="gray")
plt.title("Adaptive Mean")
plt.axis("off")

plt.subplot(2, 2, 4)
plt.imshow(binary_adaptive_gaussian, cmap="gray")
plt.title("Adaptive Gaussian")
plt.axis("off")

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "stage_3_comparison.png",
    dpi=150
)

plt.show()

logging.info("Stage 3 completed successfully")


print("Original:", image.shape)
print("Grayscale:", gray_image.shape)
print("Manual:", binary_manual.shape)
print("Otsu:", binary_otsu.shape)

print("Original pixel:", image[100, 100])
print("Grayscale pixel:", gray_image[100, 100])
print("Otsu pixel:", binary_otsu[100, 100])



# ==========================================
# STAGE 4: IMAGE DENOISING
# ==========================================

logger.info("Starting Stage 4: Image Denoising")

# ------------------------------------------
# 1. GAUSSIAN BLUR
# ------------------------------------------

gaussian_blur = cv2.GaussianBlur(
    gray_image,
    (5, 5),
    0
)

# ------------------------------------------
# 2. MEDIAN BLUR
# ------------------------------------------

median_blur = cv2.medianBlur(
    gray_image,
    5
)

# ------------------------------------------
# 3. BILATERAL FILTER
# ------------------------------------------

bilateral_blur = cv2.bilateralFilter(
    gray_image,
    9,
    75,
    75
)

# ------------------------------------------
# 4. INSPECT OUTPUTS
# ------------------------------------------

print("\n========== DENOISING INFORMATION ==========")

for name, img in [
    ("Original Grayscale", gray_image),
    ("Gaussian Blur", gaussian_blur),
    ("Median Blur", median_blur),
    ("Bilateral Filter", bilateral_blur)
]:
    print(f"\n{name}")
    print("Shape:", img.shape)
    print("Data type:", img.dtype)
    print("Minimum:", img.min())
    print("Maximum:", img.max())
    print("Memory:", img.nbytes, "bytes")

# ------------------------------------------
# 5. SAVE OUTPUTS
# ------------------------------------------

cv2.imwrite(
    str(OUTPUT_DIR / "gaussian_blur.png"),
    gaussian_blur
)

cv2.imwrite(
    str(OUTPUT_DIR / "median_blur.png"),
    median_blur
)

cv2.imwrite(
    str(OUTPUT_DIR / "bilateral_blur.png"),
    bilateral_blur
)

# ------------------------------------------
# 6. VISUAL COMPARISON
# ------------------------------------------

fig, axes = plt.subplots(2, 2, figsize=(14, 10))

images = [
    (gray_image, "Original Grayscale"),
    (gaussian_blur, "Gaussian Blur"),
    (median_blur, "Median Blur"),
    (bilateral_blur, "Bilateral Filter")
]

for ax, (img, title) in zip(axes.flat, images):
    ax.imshow(img, cmap="gray")
    ax.set_title(title)
    ax.axis("off")

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "stage_4_comparison.png",
    dpi=150
)

plt.show()

logger.info("Stage 4 completed successfully")


# ==========================================
# STAGE 4.1: CONTROLLED NOISE EXPERIMENT
# ==========================================

logger.info("Starting controlled noise experiment")

# Create reproducible Gaussian noise
rng = np.random.default_rng(42)

noise = rng.normal(
    loc=0,
    scale=20,
    size=gray_image.shape
)

noisy_image = np.clip(
    gray_image.astype(np.float32) + noise,
    0,
    255
).astype(np.uint8)

# Apply denoising methods to the SAME noisy input
noisy_gaussian = cv2.GaussianBlur(
    noisy_image, (5, 5), 0
)

noisy_median = cv2.medianBlur(
    noisy_image, 5
)

noisy_bilateral = cv2.bilateralFilter(
    noisy_image, 9, 75, 75
)

# Save results
cv2.imwrite(
    str(OUTPUT_DIR / "noisy_image.png"),
    noisy_image
)

# Visual comparison
fig, axes = plt.subplots(2, 2, figsize=(14, 10))

results = [
    (noisy_image, "Noisy Input"),
    (noisy_gaussian, "Gaussian Denoising"),
    (noisy_median, "Median Denoising"),
    (noisy_bilateral, "Bilateral Denoising")
]

for ax, (img, title) in zip(axes.flat, results):
    ax.imshow(img, cmap="gray")
    ax.set_title(title)
    ax.axis("off")

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "stage_4_noise_experiment.png",
    dpi=150
)

plt.show()

logger.info("Controlled noise experiment completed")


# ==========================================
# STAGE 4.2: DENOISING QUALITY METRICS
# ==========================================

print("\n========== DENOISING QUALITY ==========")

results = [
    ("Noisy Input", noisy_image),
    ("Gaussian", noisy_gaussian),
    ("Median", noisy_median),
    ("Bilateral", noisy_bilateral)
]

for name, img in results:

    mse = np.mean(
        (gray_image.astype(np.float32) -
         img.astype(np.float32)) ** 2
    )

    psnr = cv2.PSNR(gray_image, img)

    print(f"\n{name}")
    print("MSE:", round(float(mse), 2))
    print("PSNR:", round(float(psnr), 2), "dB")



# ==========================================
# STAGE 5: MORPHOLOGICAL IMAGE PROCESSING
# ==========================================

logger.info("Starting Stage 5: Morphological Operations")

# ------------------------------------------
# 1. PREPARE BINARY IMAGE
# ------------------------------------------

# Otsu image has black text and white background.
# Invert it because morphology treats white as foreground.

binary_morph = cv2.bitwise_not(binary_otsu)

# ------------------------------------------
# 2. CREATE STRUCTURING ELEMENT (KERNEL)
# ------------------------------------------

kernel = cv2.getStructuringElement(
    cv2.MORPH_RECT,
    (3, 3)
)

print("\n========== MORPHOLOGY KERNEL ==========")
print(kernel)

# ------------------------------------------
# 3. EROSION
# ------------------------------------------

eroded = cv2.erode(
    binary_morph,
    kernel,
    iterations=1
)

# ------------------------------------------
# 4. DILATION
# ------------------------------------------

dilated = cv2.dilate(
    binary_morph,
    kernel,
    iterations=1
)

# ------------------------------------------
# 5. OPENING
# ------------------------------------------

opened = cv2.morphologyEx(
    binary_morph,
    cv2.MORPH_OPEN,
    kernel,
    iterations=1
)

# ------------------------------------------
# 6. CLOSING
# ------------------------------------------

closed = cv2.morphologyEx(
    binary_morph,
    cv2.MORPH_CLOSE,
    kernel,
    iterations=1
)

# ------------------------------------------
# 7. INSPECT OUTPUTS
# ------------------------------------------

print("\n========== MORPHOLOGICAL RESULTS ==========")

results = [
    ("Input", binary_morph),
    ("Erosion", eroded),
    ("Dilation", dilated),
    ("Opening", opened),
    ("Closing", closed)
]

for name, img in results:

    foreground_pixels = np.count_nonzero(img == 255)
    background_pixels = np.count_nonzero(img == 0)

    print(f"\n{name}")
    print("Shape:", img.shape)
    print("Foreground pixels:", foreground_pixels)
    print("Background pixels:", background_pixels)
    print("Foreground percentage:",
          round(foreground_pixels / img.size * 100, 2))

# ------------------------------------------
# 8. SAVE OUTPUTS
# ------------------------------------------

cv2.imwrite(
    str(OUTPUT_DIR / "binary_morph_input.png"),
    binary_morph
)

cv2.imwrite(
    str(OUTPUT_DIR / "eroded.png"),
    eroded
)

cv2.imwrite(
    str(OUTPUT_DIR / "dilated.png"),
    dilated
)

cv2.imwrite(
    str(OUTPUT_DIR / "opened.png"),
    opened
)

cv2.imwrite(
    str(OUTPUT_DIR / "closed.png"),
    closed
)

# ------------------------------------------
# 9. VISUAL COMPARISON
# ------------------------------------------

fig, axes = plt.subplots(2, 3, figsize=(16, 10))

for ax, (img, title) in zip(
    axes.flat,
    [
        (binary_morph, "Inverted Otsu Input"),
        (eroded, "Erosion"),
        (dilated, "Dilation"),
        (opened, "Opening"),
        (closed, "Closing")
    ] + [(None, "")]
):
    if img is not None:
        ax.imshow(img, cmap="gray")
        ax.set_title(title)

    ax.axis("off")

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "stage_5_comparison.png",
    dpi=150
)

plt.show()

logger.info("Stage 5 completed successfully")


# ==========================================
# STAGE 5.1: KERNEL SIZE EXPERIMENT
# ==========================================

print("\n========== KERNEL SIZE EXPERIMENT ==========")

kernel_sizes = [2, 3, 5]

fig, axes = plt.subplots(3, 2, figsize=(12, 12))

for i, size in enumerate(kernel_sizes):

    kernel_test = cv2.getStructuringElement(
        cv2.MORPH_RECT,
        (size, size)
    )

    erosion_test = cv2.erode(
        binary_morph,
        kernel_test,
        iterations=1
    )

    dilation_test = cv2.dilate(
        binary_morph,
        kernel_test,
        iterations=1
    )

    axes[i, 0].imshow(erosion_test, cmap="gray")
    axes[i, 0].set_title(f"Erosion: {size}x{size}")
    axes[i, 0].axis("off")

    axes[i, 1].imshow(dilation_test, cmap="gray")
    axes[i, 1].set_title(f"Dilation: {size}x{size}")
    axes[i, 1].axis("off")

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "stage_5_kernel_experiment.png",
    dpi=150
)

plt.show()



# ==========================================
# STAGE 6: DESKEWING AND GEOMETRIC CORRECTION
# ==========================================

logger.info("Starting Stage 6: Deskewing")

# ------------------------------------------
# 1. CREATE A CONTROLLED TILTED IMAGE
# ------------------------------------------

# Our original image is almost straight.
# So, intentionally rotate it clockwise by 7 degrees.
# This allows us to test whether our algorithm
# can estimate and correct the tilt.

known_tilt = -7.0

height, width = gray_image.shape

center = (width // 2, height // 2)

tilt_matrix = cv2.getRotationMatrix2D(
    center,
    known_tilt,
    1.0
)

tilted_image = cv2.warpAffine(
    gray_image,
    tilt_matrix,
    (width, height),
    flags=cv2.INTER_LINEAR,
    borderMode=cv2.BORDER_CONSTANT,
    borderValue=255
)

print("\n========== STEP 1: IMAGE ROTATION ==========")

print("Original shape:", gray_image.shape)
print("Rotation angle:", known_tilt)
print("Tilted image shape:", tilted_image.shape)

# ------------------------------------------
# 2. CANNY EDGE DETECTION
# ------------------------------------------

# Detect strong intensity boundaries.
# These edges help us identify straight lines.

edges = cv2.Canny(
    tilted_image,
    50,
    150,
    apertureSize=3
)

print("\n========== STEP 2: EDGE DETECTION ==========")

print("Edge image shape:", edges.shape)
print("Edge pixels:", np.count_nonzero(edges))

# ------------------------------------------
# 3. HOUGH LINE TRANSFORM
# ------------------------------------------

# Detect straight line segments in the edge image.

lines = cv2.HoughLinesP(
    edges,
    rho=1,
    theta=np.pi / 180,
    threshold=50,
    minLineLength=width // 5,
    maxLineGap=20
)

print("\n========== STEP 3: HOUGH LINE DETECTION ==========")

if lines is None:

    print("No lines detected.")
    detected_angles = []

else:

    print("Original Hough output shape:", lines.shape)

    # IMPORTANT:
    # Normalize output into rows of:
    # [x1, y1, x2, y2]
    #
    # Handles shapes such as:
    # (N, 1, 4)
    # (N, 4)

    lines = lines.reshape(-1, 4)

    print("Normalized Hough shape:", lines.shape)
    print("Total detected line segments:", len(lines))

    # ------------------------------------------
    # 4. CALCULATE LINE ANGLES
    # ------------------------------------------

    detected_angles = []

    for x1, y1, x2, y2 in lines:

        dx = x2 - x1
        dy = y2 - y1

        # Ignore zero-length lines
        if dx == 0 and dy == 0:
            continue

        angle = np.degrees(
            np.arctan2(dy, dx)
        )

        # Keep nearly horizontal lines.
        # Vertical lines are not useful for
        # estimating the page's horizontal text tilt.

        if abs(angle) <= 15:

            detected_angles.append(float(angle))

# ------------------------------------------
# 5. ESTIMATE THE SKEW ANGLE
# ------------------------------------------

print("\n========== STEP 4: ANGLE ESTIMATION ==========")

print("Suitable horizontal line angles:", detected_angles)
print("Number of suitable lines:", len(detected_angles))

if len(detected_angles) == 0:

    logger.warning(
        "No suitable horizontal lines found. "
        "Using zero correction."
    )

    estimated_angle = 0.0

else:

    # Median is less sensitive to extreme
    # detected angles than the mean.

    estimated_angle = float(
        np.median(detected_angles)
    )

print("Estimated correction angle:",
      round(estimated_angle, 3), "degrees")

# ------------------------------------------
# 6. APPLY ROTATION CORRECTION
# ------------------------------------------

# The detected angle is the direction of the
# tilted text line in image coordinates.
#
# Applying this angle with OpenCV's rotation
# matrix rotates the image in the opposite
# visual direction to correct the tilt.

correction_matrix = cv2.getRotationMatrix2D(
    center,
    estimated_angle,
    1.0
)

corrected_image = cv2.warpAffine(
    tilted_image,
    correction_matrix,
    (width, height),
    flags=cv2.INTER_LINEAR,
    borderMode=cv2.BORDER_CONSTANT,
    borderValue=255
)

print("\n========== STEP 5: CORRECTED IMAGE ==========")

print("Correction matrix:")
print(correction_matrix)

print("Corrected image shape:", corrected_image.shape)

# ------------------------------------------
# 7. CALCULATE REMAINING ANGLE ERROR
# ------------------------------------------

remaining_angle_error = abs(
    known_tilt + estimated_angle
)

print("\n========== FINAL DESKEWING RESULTS ==========")

print("Known artificial tilt:",
      known_tilt, "degrees")

print("Estimated correction:",
      round(estimated_angle, 3), "degrees")

print("Remaining angle error:",
      round(remaining_angle_error, 3), "degrees")

# ------------------------------------------
# 8. SAVE INTERMEDIATE OUTPUTS
# ------------------------------------------

cv2.imwrite(
    str(OUTPUT_DIR / "tilted_image.png"),
    tilted_image
)

cv2.imwrite(
    str(OUTPUT_DIR / "deskew_edges.png"),
    edges
)

cv2.imwrite(
    str(OUTPUT_DIR / "deskew_corrected.png"),
    corrected_image
)

# ------------------------------------------
# 9. VISUALIZE COMPLETE PIPELINE
# ------------------------------------------

fig, axes = plt.subplots(2, 2, figsize=(14, 10))

visuals = [
    (gray_image, "Original Grayscale"),
    (tilted_image, "Artificially Tilted"),
    (edges, "Canny Edge Detection"),
    (corrected_image, "Deskewed Result")
]

for ax, (img, title) in zip(axes.flat, visuals):

    ax.imshow(img, cmap="gray")
    ax.set_title(title)
    ax.axis("off")

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "stage_6_deskew_comparison.png",
    dpi=150
)

plt.show()

logger.info("Stage 6 completed successfully")



# ==========================================
# STAGE 7: TEXT DETECTION EXPERIMENTS
# ==========================================

logger.info("Starting Stage 7: Text Detection Experiments")

# ------------------------------------------
# 1. PREPARE INPUT
# ------------------------------------------

detection_input = gray_image.copy()

height, width = detection_input.shape

print("\n========== STEP 1: INPUT ==========")
print("Image shape:", detection_input.shape)
print("Height:", height)
print("Width:", width)

# ------------------------------------------
# 2. BINARY THRESHOLDING
# ------------------------------------------

_, binary_text = cv2.threshold(
    detection_input,
    0,
    255,
    cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
)

print("\n========== STEP 2: THRESHOLDING ==========")
print("Binary shape:", binary_text.shape)
print("Unique values:", np.unique(binary_text))

# ------------------------------------------
# 3. EXPERIMENT WITH THREE KERNELS
# ------------------------------------------

# kernel_sizes = [
#     (9, 2),
#     (15, 2),
#     (20, 2)
# ]
kernel_sizes = [
    (20, 2),
    (25, 2),
    (30, 2)
]
experiment_results = {}

for kernel_size in kernel_sizes:

    print("\n===================================")
    print("KERNEL EXPERIMENT:", kernel_size)
    print("===================================")

    # Create horizontal rectangular kernel
    kernel = cv2.getStructuringElement(
        cv2.MORPH_RECT,
        kernel_size
    )

    # Dilate binary image
    grouped_text = cv2.dilate(
        binary_text,
        kernel,
        iterations=1
    )

    # Find contours
    contours, hierarchy = cv2.findContours(
        grouped_text.copy(),
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    raw_boxes = []

    for contour in contours:

        x, y, w, h = cv2.boundingRect(contour)

        raw_boxes.append((x, y, w, h))

    # --------------------------------------
    # 4. FILTER UNWANTED CONTOURS
    # --------------------------------------

    filtered_boxes = []

    for x, y, w, h in raw_boxes:

        area = w * h
        aspect_ratio = w / float(h)

        # Rule 1: Reject very small regions
        if area < 30 or w < 8 or h < 5:
            continue

        # Rule 2: Reject very large page-sized regions
        if w > 0.90 * width and h > 0.75 * height:
            continue

        # Rule 3: Reject long horizontal page separators
        if w > 0.75 * width and h < 15:
            continue

        # Rule 4: Reject long vertical page borders
        if h > 0.75 * height and w < 15:
            continue
        # Rule 5: Reject components touching image boundaries
        margin = 3

        if (
            x <= margin
            or y <= margin
            or x + w >= width - margin
            or y + h >= height - margin
        ):
            continue

        # Rule 6: Reject unusually tall components
        if h > 60:
            continue

        # Rule 7: Reject narrow vertical artifacts,
        # but allow reasonably sized isolated characters.
        if aspect_ratio < 0.25 and area < 100:
            continue

        filtered_boxes.append((x, y, w, h))

    # Sort from top to bottom
    filtered_boxes.sort(key=lambda box: (box[1], box[0]))

    # --------------------------------------
    # 5. DRAW FILTERED BOUNDING BOXES
    # --------------------------------------

    visualization = cv2.cvtColor(
        detection_input,
        cv2.COLOR_GRAY2BGR
    )

    for index, (x, y, w, h) in enumerate(filtered_boxes):

        cv2.rectangle(
            visualization,
            (x, y),
            (x + w, y + h),
            (0, 0, 255),
            2
        )

        cv2.putText(
            visualization,
            str(index + 1),
            (x, max(y - 5, 15)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.4,
            (255, 0, 0),
            1
        )

    # Save experiment results
    kernel_name = f"{kernel_size[0]}x{kernel_size[1]}"

    cv2.imwrite(
        str(OUTPUT_DIR / f"grouped_{kernel_name}.png"),
        grouped_text
    )

    cv2.imwrite(
        str(OUTPUT_DIR / f"detection_{kernel_name}.png"),
        visualization
    )

    # Store results for comparison
    experiment_results[kernel_name] = {
        "grouped": grouped_text,
        "visualization": visualization,
        "raw_count": len(raw_boxes),
        "filtered_count": len(filtered_boxes),
        "boxes": filtered_boxes
    }

    # Print experiment statistics
    print("Kernel:", kernel_size)
    print("Total contours:", len(contours))
    print("Raw bounding boxes:", len(raw_boxes))
    print("Filtered bounding boxes:", len(filtered_boxes))

    print("\nAccepted boxes:")

    for index, (x, y, w, h) in enumerate(filtered_boxes):

        print(
            f"Box {index + 1}: "
            f"x={x}, y={y}, width={w}, height={h}, "
            f"ratio={w / float(h):.2f}"
        )

# ------------------------------------------
# 6. COMPARE ALL THREE EXPERIMENTS
# ------------------------------------------

fig, axes = plt.subplots(2, 3, figsize=(18, 12))

for column, (name, result) in enumerate(experiment_results.items()):

    # Top row: grouped binary image
    axes[0, column].imshow(
        result["grouped"],
        cmap="gray"
    )

    axes[0, column].set_title(
        f"Grouped Text: {name}"
    )

    axes[0, column].axis("off")

    # Bottom row: filtered bounding boxes
    axes[1, column].imshow(
        cv2.cvtColor(
            result["visualization"],
            cv2.COLOR_BGR2RGB
        )
    )

    axes[1, column].set_title(
        f"Filtered Boxes: {name}\n"
        f"Raw: {result['raw_count']} | "
        f"Filtered: {result['filtered_count']}"
    )

    axes[1, column].axis("off")

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "stage_7_kernel_comparison.png",
    dpi=150
)

plt.show()

# ------------------------------------------
# 7. FINAL EXPERIMENT SUMMARY
# ------------------------------------------

print("\n========== FINAL KERNEL COMPARISON ==========")

print(
    f"{'Kernel':<12}"
    f"{'Raw Boxes':<15}"
    f"{'Filtered Boxes':<15}"
)

for name, result in experiment_results.items():

    print(
        f"{name:<12}"
        f"{result['raw_count']:<15}"
        f"{result['filtered_count']:<15}"
    )

# Save the original binary input
cv2.imwrite(
    str(OUTPUT_DIR / "detection_binary.png"),
    binary_text
)

logger.info("Stage 7 kernel experiments completed successfully")



# ============================================================
# STAGE 8: TEXT REGION EXTRACTION (CROPPING)
# ============================================================

logger.info("Starting Stage 8: Text Region Extraction")

# IMPORTANT:
# Use the same image on which Stage 7 generated its coordinates.
crop_source = gray_image.copy()

# Stage 7's selected bounding boxes:
# Each box contains (x, y, w, h)
boxes_for_cropping = filtered_boxes

# Create output directory
crop_output_dir = OUTPUT_DIR / "text_crops"
crop_output_dir.mkdir(parents=True, exist_ok=True)

# Small padding around each detected text region
# x_padding = 5
# y_padding = 4
x_padding = 5
y_padding = 3

# Sort boxes from top to bottom, then left to right
sorted_boxes = sorted(
    boxes_for_cropping,
    key=lambda box: (box[1], box[0])
)

logger.info("Total detected boxes: %d", len(sorted_boxes))
logger.info("Crop source shape: %s", crop_source.shape)

cropped_regions = []

for index, (x, y, w, h) in enumerate(sorted_boxes, start=1):

    # Add padding
    x1 = max(0, x - x_padding)
    y1 = max(0, y - y_padding)

    x2 = min(crop_source.shape[1], x + w + x_padding)
    y2 = min(crop_source.shape[0], y + h + y_padding)

    # Extract region
    cropped_image = crop_source[y1:y2, x1:x2]

    # Safety check
    if cropped_image.size == 0:
        logger.warning("Skipping empty crop: %d", index)
        continue

    # Save crop
    crop_filename = f"region_{index:02d}.png"
    crop_path = crop_output_dir / crop_filename

    cv2.imwrite(str(crop_path), cropped_image)

    # Store information for later recognition
    cropped_regions.append({
        "region_id": index,
        "bbox": (x, y, w, h),
        "crop": cropped_image,
        "path": str(crop_path)
    })

    logger.info(
        "Region %02d | BBox=(%d,%d,%d,%d) | Crop shape=%s",
        index, x, y, w, h, cropped_image.shape
    )

logger.info("========== CROP DIMENSION INSPECTION ==========")

for region in cropped_regions:

    crop = region["crop"]
    x, y, w, h = region["bbox"]

    logger.info(
        "Region %02d | Original bbox: (%d,%d,%d,%d) | "
        "Crop dimensions: %d x %d",
        region["region_id"],
        x, y, w, h,
        crop.shape[1],
        crop.shape[0]
    )

# ------------------------------------------------------------
# SUMMARY
# ------------------------------------------------------------

logger.info("========== STAGE 8 SUMMARY ==========")
logger.info("Detected boxes: %d", len(sorted_boxes))
logger.info("Successfully cropped: %d", len(cropped_regions))
logger.info("Crop directory: %s", crop_output_dir)

# ------------------------------------------------------------
# VISUALIZE CROPPED REGIONS
# ------------------------------------------------------------

number_of_crops = len(cropped_regions)

if number_of_crops > 0:

    columns = 3
    rows = (number_of_crops + columns - 1) // columns

    fig, axes = plt.subplots(
        rows,
        columns,
        figsize=(15, rows * 2.5)
    )

    axes = np.array(axes).reshape(-1)

    for ax in axes:
        ax.axis("off")

    for i, region in enumerate(cropped_regions):

        ax = axes[i]
        ax.imshow(region["crop"], cmap="gray")
        ax.set_title(f"Region {region['region_id']}")
        ax.axis("off")

    plt.tight_layout()

    visualization_path = OUTPUT_DIR / "stage_8_cropped_regions.png"

    plt.savefig(
        visualization_path,
        dpi=150,
        bbox_inches="tight"
    )

    plt.show()
    plt.close()

    logger.info("Crop visualization saved: %s", visualization_path)

logger.info("Stage 8 completed successfully")



# ============================================================
# STAGE 9: TEXT RECOGNITION USING TESSERACT
# ============================================================

import pytesseract
import csv
import shutil
import re

logger.info("Starting Stage 9: Text Recognition")

# ------------------------------------------------------------
# 1. CONFIGURATION
# ------------------------------------------------------------

CROP_DIR = BASE_DIR / "data" / "output" / "text_crops"

OCR_OUTPUT_DIR = BASE_DIR / "data" / "output" / "ocr_results"
OCR_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

OCR_DEBUG_DIR = OCR_OUTPUT_DIR / "enlarged_crops"
OCR_DEBUG_DIR.mkdir(parents=True, exist_ok=True)

# If Tesseract is not found through PATH, use its default
# Windows installation location.
if shutil.which("tesseract") is None:
    default_tesseract = (
        r"C:\Program Files\Tesseract-OCR\tesseract.exe"
    )

    if Path(default_tesseract).exists():
        pytesseract.pytesseract.tesseract_cmd = default_tesseract
    else:
        raise FileNotFoundError(
            "Tesseract executable not found. "
            "Check your installation and PATH."
        )

# Verify that Python can communicate with Tesseract.
logger.info(
    "Tesseract version: %s",
    pytesseract.get_tesseract_version()
)

# ------------------------------------------------------------
# 2. FIND ALL EXTRACTED IMAGE REGIONS
# ------------------------------------------------------------

image_extensions = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}

crop_files = [
    path for path in CROP_DIR.iterdir()
    if path.suffix.lower() in image_extensions
]

# Natural sorting: region_2 before region_10
def natural_sort_key(path):
    return [
        int(part) if part.isdigit() else part.lower()
        for part in re.split(r"(\d+)", path.name)
    ]

crop_files.sort(key=natural_sort_key)

if not crop_files:
    raise FileNotFoundError(
        f"No crop images found in: {CROP_DIR}"
    )

logger.info("Total crop images found: %d", len(crop_files))


# ------------------------------------------------------------
# 3. RECOGNIZE TEXT FROM EACH CROP
# ------------------------------------------------------------

results = []

for index, crop_path in enumerate(crop_files, start=1):

    # Load one extracted region.
    crop = cv2.imread(str(crop_path), cv2.IMREAD_GRAYSCALE)

    if crop is None:
        logger.warning("Could not read crop: %s", crop_path.name)
        continue

    original_height, original_width = crop.shape

    # Enlarge the crop 3 times.
    scale_factor = 3

    enlarged_crop = cv2.resize(
        crop,
        None,
        fx=scale_factor,
        fy=scale_factor,
        interpolation=cv2.INTER_CUBIC
    )

    enlarged_height, enlarged_width = enlarged_crop.shape

    # Save enlarged crop for visual inspection.
    debug_path = OCR_DEBUG_DIR / crop_path.name
    cv2.imwrite(str(debug_path), enlarged_crop)

    # --------------------------------------------------------
    # TESSERACT CONFIGURATION
    # --------------------------------------------------------

    # OEM 3 = use the default available OCR engine.
    # PSM 7 = treat the image as one text line.
    config = "--oem 3 --psm 7"

    # Get word-level OCR information.
    ocr_data = pytesseract.image_to_data(
        enlarged_crop,
        lang="eng",
        config=config,
        output_type=pytesseract.Output.DICT
    )

    recognized_words = []
    confidence_values = []

    for word, confidence in zip(
        ocr_data["text"],
        ocr_data["conf"]
    ):

        word = word.strip()

        if not word:
            continue

        try:
            confidence = float(confidence)
        except ValueError:
            continue

        if confidence >= 0:
            recognized_words.append(word)
            confidence_values.append(confidence)

    recognized_text = " ".join(recognized_words)

    if confidence_values:
        average_confidence = (
            sum(confidence_values) / len(confidence_values)
        )
    else:
        average_confidence = 0.0

    # Store results.
    results.append({
        "region": index,
        "filename": crop_path.name,
        "original_width": original_width,
        "original_height": original_height,
        "enlarged_width": enlarged_width,
        "enlarged_height": enlarged_height,
        "recognized_text": recognized_text,
        "average_confidence": round(average_confidence, 2)
    })

    logger.info(
        "Region %02d | Original: %dx%d | Enlarged: %dx%d | "
        "Confidence: %.2f | Text: %s",
        index,
        original_width,
        original_height,
        enlarged_width,
        enlarged_height,
        average_confidence,
        recognized_text
    )


# ------------------------------------------------------------
# 4. SAVE RECOGNIZED TEXT
# ------------------------------------------------------------

text_output_path = OCR_OUTPUT_DIR / "recognized_text.txt"

with open(text_output_path, "w", encoding="utf-8") as file:

    for result in results:
        file.write(
            f"Region {result['region']:02d}\n"
        )
        file.write(
            f"{result['recognized_text']}\n\n"
        )


# ------------------------------------------------------------
# 5. SAVE DETAILED RESULTS AS CSV
# ------------------------------------------------------------

csv_output_path = OCR_OUTPUT_DIR / "ocr_details.csv"

if results:

    with open(
        csv_output_path,
        "w",
        newline="",
        encoding="utf-8-sig"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=results[0].keys()
        )

        writer.writeheader()
        writer.writerows(results)


# ------------------------------------------------------------
# 6. STAGE SUMMARY
# ------------------------------------------------------------

logger.info("========== STAGE 9 SUMMARY ==========")
logger.info("Total crops processed: %d", len(results))
logger.info("Recognized text file: %s", text_output_path)
logger.info("Detailed CSV file: %s", csv_output_path)
logger.info("Enlarged crops: %s", OCR_DEBUG_DIR)

logger.info("Stage 9 completed successfully")




# ============================================================
# STAGE 10: OCR POSTPROCESSING AND DOCUMENT RECONSTRUCTION
# ============================================================

import csv
import re

logger.info("Starting Stage 10: OCR Postprocessing")

# ------------------------------------------------------------
# 1. DEFINE INPUT AND OUTPUT PATHS
# ------------------------------------------------------------

stage9_csv = (
    BASE_DIR
    / "data"
    / "output"
    / "ocr_results"
    / "ocr_details.csv"
)

stage10_dir = (
    BASE_DIR
    / "data"
    / "output"
    / "final_document"
)

stage10_dir.mkdir(parents=True, exist_ok=True)

cleaned_csv_path = stage10_dir / "cleaned_regions.csv"
final_text_path = stage10_dir / "reconstructed_document.txt"

logger.info("Input CSV: %s", stage9_csv)
logger.info("Output directory: %s", stage10_dir)

if not stage9_csv.exists():
    raise FileNotFoundError(
        f"Stage 9 CSV not found: {stage9_csv}"
    )


# ------------------------------------------------------------
# 2. LOAD OCR RESULTS
# ------------------------------------------------------------

ocr_records = []

with open(
    stage9_csv,
    "r",
    encoding="utf-8-sig",
    newline=""
) as file:

    reader = csv.DictReader(file)

    for row in reader:

        text = row["recognized_text"].strip()

        confidence = float(
            row["average_confidence"]
        )

        region_number = int(row["region"])

        ocr_records.append({
            "region": region_number,
            "text": text,
            "confidence": confidence
        })


# Preserve region reading order
ocr_records.sort(key=lambda item: item["region"])

logger.info("Total OCR records loaded: %d", len(ocr_records))


# ------------------------------------------------------------
# 3. CLEAN INDIVIDUAL OCR RESULTS
# ------------------------------------------------------------

CONFIDENCE_THRESHOLD = 50.0

cleaned_records = []
rejected_records = []


def clean_ocr_text(text):

    text = text.strip()

    # Normalize common OCR mistakes for bullet symbols.
    # Only apply this when a known bullet-list term follows.
    text = re.sub(
        r"^[e¢©·]\s*(?=(Supervised|Unsupervised|Reinforcement)\b)",
        "• ",
        text,
        flags=re.IGNORECASE
    )

    # Normalize whitespace
    text = re.sub(r"\s+", " ", text)

    return text.strip()


for record in ocr_records:

    original_text = record["text"]
    confidence = record["confidence"]

    # Reject empty results
    if not original_text:
        rejected_records.append(record)
        continue

    # Reject low-confidence results
    if confidence < CONFIDENCE_THRESHOLD:
        rejected_records.append(record)

        logger.info(
            "Rejected Region %02d | Confidence: %.2f | Text: %s",
            record["region"],
            confidence,
            original_text
        )
        continue

    cleaned_text = clean_ocr_text(original_text)

    # Reject symbols-only noise
    if not re.search(r"[A-Za-z0-9]", cleaned_text):
        rejected_records.append(record)
        continue

    cleaned_records.append({
        "region": record["region"],
        "text": cleaned_text,
        "confidence": confidence
    })


logger.info("========== CLEANING SUMMARY ==========")
logger.info("Original regions: %d", len(ocr_records))
logger.info("Accepted regions: %d", len(cleaned_records))
logger.info("Rejected regions: %d", len(rejected_records))


# ------------------------------------------------------------
# 4. SAVE CLEANED REGION DATA
# ------------------------------------------------------------

with open(
    cleaned_csv_path,
    "w",
    encoding="utf-8",
    newline=""
) as file:

    fieldnames = [
        "region",
        "recognized_text",
        "confidence"
    ]

    writer = csv.DictWriter(
        file,
        fieldnames=fieldnames
    )

    writer.writeheader()

    for record in cleaned_records:

        writer.writerow({
            "region": record["region"],
            "recognized_text": record["text"],
            "confidence": record["confidence"]
        })


logger.info("Cleaned CSV saved: %s", cleaned_csv_path)


# ------------------------------------------------------------
# 5. CLASSIFY TEXT REGIONS
# ------------------------------------------------------------

def is_section_heading(text):

    return bool(
        re.match(r"^\d+(\.\d+)*\s+", text)
    )


def is_bullet(text):

    return text.startswith("• ")


def is_page_number(text):

    return bool(re.fullmatch(r"\d{1,3}", text.strip()))


# ------------------------------------------------------------
# 6. RECONSTRUCT THE DOCUMENT
# ------------------------------------------------------------

document_parts = []

# Handle the opening chapter/title fragments.
# Our current sample has:
# Chapter
# Introduction to
# Machine Learning

body_records = cleaned_records.copy()

if body_records and body_records[0]["text"].lower() == "chapter":

    title_parts = []

    # Collect the opening title fragments.
    # Stop if a heading or paragraph starts.
    while body_records and len(title_parts) < 3:

        current_text = body_records[0]["text"]

        if is_section_heading(current_text):
            break

        title_parts.append(current_text)
        body_records.pop(0)

    if title_parts:

        title_text = " ".join(title_parts[1:])

        document_parts.append(
            title_parts[0] + "\n" + title_text
        )


paragraph_buffer = []


def flush_paragraph():

    global paragraph_buffer

    if paragraph_buffer:

        paragraph = " ".join(paragraph_buffer)

        document_parts.append(paragraph)

        paragraph_buffer = []


for record in body_records:

    text = record["text"]

    # Ignore the isolated page number at the end of this sample.
    # Keep this as a labeled footer instead of mixing it into prose.
    if is_page_number(text):
        flush_paragraph()
        document_parts.append(f"[Page number: {text}]")
        continue

    # A section heading starts a new document section.
    if is_section_heading(text):

        flush_paragraph()

        document_parts.append(text)
        continue

    # Bullet points must remain separate lines.
    if is_bullet(text):

        flush_paragraph()

        document_parts.append(text)
        continue

    # Normal paragraph text:
    paragraph_buffer.append(text)

    # A sentence-ending character indicates a likely paragraph end.
    if re.search(r"[.!?][\"')\]]?$", text):

        flush_paragraph()


# Add any remaining unfinished paragraph
flush_paragraph()


# ------------------------------------------------------------
# 7. BUILD FINAL DOCUMENT
# ------------------------------------------------------------

final_document = "\n\n".join(document_parts)

with open(
    final_text_path,
    "w",
    encoding="utf-8"
) as file:

    file.write(final_document)


# ------------------------------------------------------------
# 8. DISPLAY FINAL OUTPUT AND SUMMARY
# ------------------------------------------------------------

logger.info("========== FINAL DOCUMENT ==========")
logger.info("\n%s", final_document)

logger.info("========== STAGE 10 SUMMARY ==========")
logger.info("Regions loaded: %d", len(ocr_records))
logger.info("Regions accepted: %d", len(cleaned_records))
logger.info("Regions rejected: %d", len(rejected_records))
logger.info("Final document characters: %d", len(final_document))
logger.info("Cleaned CSV: %s", cleaned_csv_path)
logger.info("Final text document: %s", final_text_path)

logger.info("Stage 10 completed successfully")



# ============================================================
# STAGE 11: OCR EVALUATION
# ============================================================

logger.info("Starting Stage 11: OCR Evaluation")

# ------------------------------------------------------------
# 1. FILE CONFIGURATION
# ------------------------------------------------------------

GROUND_TRUTH_PATH = (
    BASE_DIR / "data" / "ground_truth" / "reference.txt"
)

PREDICTION_PATH = (
    BASE_DIR
    / "data"
    / "output"
    / "final_document"
    / "reconstructed_document.txt"
)

if not GROUND_TRUTH_PATH.exists():
    raise FileNotFoundError(
        f"Ground truth not found: {GROUND_TRUTH_PATH}"
    )

if not PREDICTION_PATH.exists():
    raise FileNotFoundError(
        f"OCR prediction not found: {PREDICTION_PATH}"
    )


# ------------------------------------------------------------
# 2. LOAD BOTH TEXT FILES
# ------------------------------------------------------------

with open(GROUND_TRUTH_PATH, "r", encoding="utf-8") as file:
    reference_text = file.read()

with open(PREDICTION_PATH, "r", encoding="utf-8") as file:
    predicted_text = file.read()

logger.info("Ground truth loaded")
logger.info("OCR prediction loaded")


# ------------------------------------------------------------
# 3. NORMALIZE TEXT
# ------------------------------------------------------------

def normalize_text(text):

    # Convert the Stage 10 page label back to
    # the actual printed page number.
    text = re.sub(
        r"(?im)^\s*\[Page number:\s*(\d+)\]\s*$",
        r"\1",
        text
    )

    # Remove bullet markers at the start of lines.
    text = re.sub(
        r"(?m)^\s*[•●▪]\s*",
        "",
        text
    )

    # Make comparison case-insensitive.
    text = text.casefold()

    # Convert multiple spaces/newlines into one space.
    text = re.sub(r"\s+", " ", text)

    return text.strip()


reference_normalized = normalize_text(reference_text)
prediction_normalized = normalize_text(predicted_text)


# ------------------------------------------------------------
# 4. LEVENSHTEIN DISTANCE
# ------------------------------------------------------------

def edit_distance(reference, prediction):

    rows = len(reference) + 1
    cols = len(prediction) + 1

    # Create DP matrix.
    dp = [
        [0 for _ in range(cols)]
        for _ in range(rows)
    ]

    # Base cases: empty strings.
    for i in range(rows):
        dp[i][0] = i

    for j in range(cols):
        dp[0][j] = j

    # Fill the matrix.
    for i in range(1, rows):

        for j in range(1, cols):

            if reference[i - 1] == prediction[j - 1]:
                cost = 0
            else:
                cost = 1

            substitution = dp[i - 1][j - 1] + cost
            deletion = dp[i - 1][j] + 1
            insertion = dp[i][j - 1] + 1

            dp[i][j] = min(
                substitution,
                deletion,
                insertion
            )

    return dp[-1][-1]


# ------------------------------------------------------------
# 5. CHARACTER ERROR RATE
# ------------------------------------------------------------

character_errors = edit_distance(
    reference_normalized,
    prediction_normalized
)

total_reference_characters = len(reference_normalized)

if total_reference_characters == 0:
    raise ValueError("Ground truth contains no characters.")

cer = character_errors / total_reference_characters


# ------------------------------------------------------------
# 6. WORD ERROR RATE
# ------------------------------------------------------------

reference_words = reference_normalized.split()
prediction_words = prediction_normalized.split()

word_errors = edit_distance(
    reference_words,
    prediction_words
)

total_reference_words = len(reference_words)

if total_reference_words == 0:
    raise ValueError("Ground truth contains no words.")

wer = word_errors / total_reference_words


# ------------------------------------------------------------
# 7. EXACT MATCH
# ------------------------------------------------------------

exact_match = (
    reference_normalized == prediction_normalized
)


# ------------------------------------------------------------
# 8. DISPLAY EVALUATION RESULTS
# ------------------------------------------------------------

print("\n========== OCR EVALUATION RESULTS ==========")

print("\nCHARACTER LEVEL")
print("Reference characters:", total_reference_characters)
print("Character edit distance:", character_errors)
print("CER:", round(cer, 4))
print("CER percentage:", round(cer * 100, 2), "%")

print("\nWORD LEVEL")
print("Reference words:", total_reference_words)
print("Word edit distance:", word_errors)
print("WER:", round(wer, 4))
print("WER percentage:", round(wer * 100, 2), "%")

print("\nEXACT MATCH")
print("Exact match:", exact_match)

print("\n========== EVALUATION COMPLETE ==========")

logger.info("CER: %.4f", cer)
logger.info("WER: %.4f", wer)
logger.info("Exact match: %s", exact_match)

logger.info("Stage 11 completed successfully")

