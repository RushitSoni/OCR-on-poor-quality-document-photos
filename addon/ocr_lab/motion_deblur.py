"""
Motion-blur removal for receipt photos. CPU only, no training, no ground truth needed.

    from ocr_lab.motion_deblur import remove_motion_blur
    image, info = remove_motion_blur(image)      # image unchanged if no motion blur is found

How it works (3 steps):
  1. FIND the blur.   A straight motion blur leaves a sharp negative spike in the image's
                      "cepstrum" (FFT -> log -> inverse FFT). Its distance from the centre is the
                      blur length, its direction is the blur direction.
  2. DECIDE.          If the spike is weak, there is no motion blur: do nothing.
  3. UNDO it.         Wiener deconvolution with a line-shaped kernel of that length and direction.
"""
from __future__ import annotations

import cv2
import numpy as np

TILE = 256            # size of the text tiles used for the estimate (px)
N_TILES = 12          # how many of the most text-dense tiles are averaged
MIN_LEN, MAX_LEN = 8, 70      # blur lengths searched (px, at the size of the flattened receipt)
MIN_STRENGTH = 12.0   # spike strength needed to call it "motion blur"
NOISE = 0.005         # Wiener noise term: higher = safer but less sharp


def find_blur(gray):
    """-> (length_px, direction_deg, strength). Direction is in image coordinates (x right, y down)."""
    g = gray.astype(np.float32)
    h, w = g.shape
    t = min(TILE, h // 2 * 2, w // 2 * 2)
    sharp = cv2.Laplacian(g, cv2.CV_32F) ** 2                       # where is the text?
    tiles = [(sharp[y:y + t, x:x + t].sum(), y, x)
             for y in range(0, h - t + 1, t // 2) for x in range(0, w - t + 1, t // 2)]
    tiles = sorted(tiles, reverse=True)[:N_TILES]

    window = np.outer(np.hanning(t), np.hanning(t))
    log_spectrum = np.zeros((t, t))
    for _, y, x in tiles:
        tile = g[y:y + t, x:x + t]
        log_spectrum += np.log(np.abs(np.fft.fft2((tile - tile.mean()) * window)) ** 2 + 1e-3)
    cepstrum = np.fft.fftshift(np.real(np.fft.ifft2(log_spectrum / len(tiles))))

    c = t // 2
    yy, xx = np.mgrid[:t, :t]
    radius = np.hypot(yy - c, xx - c)
    ring = (radius >= MIN_LEN) & (radius <= min(MAX_LEN, c - 1))
    spikes = (cepstrum - cv2.GaussianBlur(cepstrum.astype(np.float32), (0, 0), 3)) * ring
    y, x = np.unravel_index(np.argmin(spikes), spikes.shape)         # the deepest negative spike
    strength = -spikes[y, x] / (spikes[ring].std() + 1e-9)
    return float(np.hypot(y - c, x - c)), float(np.degrees(np.arctan2(y - c, x - c)) % 180), float(strength)


def line_kernel(length, direction_deg):
    n = int(length) | 1                                              # odd size
    k = np.zeros((n, n), np.float32)
    k[n // 2, :] = 1
    k = cv2.warpAffine(k, cv2.getRotationMatrix2D(((n - 1) / 2, (n - 1) / 2), -direction_deg, 1.0), (n, n))
    return k / k.sum()


def wiener(gray, kernel, noise=NOISE):
    pad = kernel.shape[0]
    g = cv2.copyMakeBorder(gray.astype(np.float32), pad, pad, pad, pad, cv2.BORDER_REFLECT)
    H = np.fft.fft2(kernel, s=g.shape)
    out = np.real(np.fft.ifft2(np.conj(H) / (np.abs(H) ** 2 + noise) * np.fft.fft2(g)))
    out = np.roll(out, (pad // 2, pad // 2), axis=(0, 1))            # undo the kernel's offset
    return np.clip(out[pad:-pad, pad:-pad], 0, 255)


def remove_motion_blur(image):
    """-> (image, info). `image` is BGR or gray; returned unchanged if no motion blur is found."""
    gray = image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    length, direction, strength = find_blur(gray)
    # a "spike" at the very edge of the search ring is not a real blur length -> treat as no blur
    found = strength >= MIN_STRENGTH and length >= MIN_LEN + 2
    info = {"blur_len": round(length, 1), "blur_dir": round(direction, 1), "strength": round(strength, 1),
            "deblurred": found}
    if not info["deblurred"]:
        return image, info
    out = wiener(gray, line_kernel(round(length), direction)).astype(np.uint8)
    return (out if image.ndim == 2 else cv2.cvtColor(out, cv2.COLOR_GRAY2BGR)), info
