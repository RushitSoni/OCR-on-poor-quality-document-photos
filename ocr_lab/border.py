"""
Stage 2: find the receipt border in a phone photo and flatten it.

Steps (all classical OpenCV, no training):
  1. shrink the photo (faster, and fine text/table grain disappears)
  2. build several "where is the paper?" masks - no single one works for every photo
  3. turn the big blobs of each mask into 4-corner candidates
  4. score every candidate, keep the best one
  5. if even the best one is weak, return None -> the original photo is used
  6. perspective-warp the 4 corners into an upright rectangle
"""
from __future__ import annotations

import cv2
import numpy as np

WORK_SIDE = 800          # long side used for detection
MIN_AREA = 0.10          # receipt must cover at least 10% of the photo
MAX_AREA = 0.96          # bigger than this = already cropped, nothing to do
MIN_SCORE = 0.50         # below this we do not trust the quad


def order_corners(pts: np.ndarray) -> np.ndarray:
    """-> top-left, top-right, bottom-right, bottom-left (clockwise)."""
    pts = np.asarray(pts, np.float32).reshape(4, 2)
    c = pts.mean(0)
    pts = pts[np.argsort(np.arctan2(pts[:, 1] - c[1], pts[:, 0] - c[0]))]  # clockwise on screen
    start = int(np.argmin(pts.sum(1)))
    return np.roll(pts, -start, axis=0)


# ------------------------------------------------------------------ 2. masks
def _masks(img: np.ndarray) -> dict[str, np.ndarray]:
    h, w = img.shape[:2]
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    k = np.ones((7, 7), np.uint8)
    out = {}

    # a) brightness: paper is usually lighter than the table
    light = cv2.GaussianBlur(lab[:, :, 0], (7, 7), 0)
    out["bright"] = cv2.threshold(light, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]

    # b) colour distance from the table (sampled from the outer 3% frame)
    m = max(4, int(0.03 * min(h, w)))
    frame = np.concatenate([lab[:m].reshape(-1, 3), lab[-m:].reshape(-1, 3),
                            lab[:, :m].reshape(-1, 3), lab[:, -m:].reshape(-1, 3)])
    dist = np.linalg.norm(cv2.GaussianBlur(lab, (7, 7), 0).astype(np.float32)
                          - np.median(frame, axis=0).astype(np.float32), axis=2)
    dist = cv2.normalize(dist, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    out["colour"] = cv2.threshold(dist, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]

    # c) low saturation: white paper vs coloured wood / cloth
    sat = cv2.GaussianBlur(cv2.cvtColor(img, cv2.COLOR_BGR2HSV)[:, :, 1], (7, 7), 0)
    out["unsaturated"] = cv2.threshold(sat, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)[1]

    # d) edges: works when paper and table have similar colour
    smooth = cv2.bilateralFilter(gray, 7, 40, 7)
    for name, lo, hi in (("edges", 30, 90), ("faint_edges", 10, 30)):
        e = cv2.dilate(cv2.Canny(smooth, lo, hi), np.ones((3, 3), np.uint8))
        out[name] = e

    for name in ("bright", "colour", "unsaturated"):
        out[name] = cv2.morphologyEx(out[name], cv2.MORPH_CLOSE, k, iterations=2)
        out[name] = cv2.morphologyEx(out[name], cv2.MORPH_OPEN, k)
    return out


# ------------------------------------------------------------------ 3. candidates
def _quads(mask: np.ndarray):
    contours, _ = cv2.findContours(mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    area_img = mask.shape[0] * mask.shape[1]
    for c in sorted(contours, key=cv2.contourArea, reverse=True)[:5]:
        hull = cv2.convexHull(c)
        if cv2.contourArea(hull) < MIN_AREA * area_img:
            continue
        peri = cv2.arcLength(hull, True)
        for eps in (0.01, 0.02, 0.03, 0.05):
            approx = cv2.approxPolyDP(hull, eps * peri, True)
            if len(approx) == 4:
                yield order_corners(approx), hull
                break
        yield order_corners(cv2.boxPoints(cv2.minAreaRect(hull))), hull


# ------------------------------------------------------------------ 4. score
def _score(quad, hull, grad, lab) -> float:
    """0..1 : how much does this quad look like the outline of a sheet of paper?"""
    h, w = grad.shape
    area = cv2.contourArea(quad)
    if not (MIN_AREA <= area / (h * w) <= MAX_AREA) or not cv2.isContourConvex(quad):
        return 0.0
    # how well the 4 corners describe the blob
    hull_area = cv2.contourArea(hull)
    fit = max(0.0, 1.0 - abs(area - hull_area) / area)

    # walk along each side: is there an edge, and is inside lighter than outside?
    centre = quad.mean(0)
    support, contrast = [], []
    for i in range(4):
        a, b = quad[i], quad[(i + 1) % 4]
        t = np.linspace(0.05, 0.95, 60)[:, None]
        pts = a + (b - a) * t
        n = np.array([-(b - a)[1], (b - a)[0]], np.float32)
        n /= np.linalg.norm(n) + 1e-6
        if np.dot(n, centre - (a + b) / 2) < 0:
            n = -n                                            # n points inwards

        def sample(img, p):
            x = np.clip(p[:, 0].round().astype(int), 0, w - 1)
            y = np.clip(p[:, 1].round().astype(int), 0, h - 1)
            return img[y, x]

        near = np.max([sample(grad, pts + n * d) for d in (-3, -1.5, 0, 1.5, 3)], axis=0)
        inside_frame = ((pts > 3) & (pts < np.array([w - 4, h - 4]))).all(1)
        support.append(float(((near > 25) & inside_frame).mean()))
        inner = np.median(sample(lab, pts + n * 9).astype(np.float32), axis=0)
        outer = np.median(sample(lab, pts - n * 9).astype(np.float32), axis=0)
        contrast.append(min(1.0, float(np.linalg.norm(inner - outer)) / 30.0))

    edge = 0.7 * np.mean(support) + 0.3 * min(support)       # one missing side hurts
    colour = 0.7 * np.mean(contrast) + 0.3 * min(contrast)
    size = min(1.0, (area / (h * w)) / 0.35)                 # prefer the whole sheet
    return float(fit * (0.45 * edge + 0.35 * colour + 0.20 * size))


def find_receipt(image: np.ndarray) -> tuple[np.ndarray | None, dict]:
    """-> (4x2 corners in full-resolution pixels, or None) and debug info."""
    scale = WORK_SIDE / max(image.shape[:2])
    small = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    lab = cv2.cvtColor(small, cv2.COLOR_BGR2LAB)
    gray = cv2.GaussianBlur(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY), (5, 5), 0)
    grad = cv2.magnitude(cv2.Scharr(gray, cv2.CV_32F, 1, 0),
                         cv2.Scharr(gray, cv2.CV_32F, 0, 1)) / 4.0

    best, best_score, best_method = None, 0.0, None
    for method, mask in _masks(small).items():
        for quad, hull in _quads(mask):
            s = _score(quad, hull, grad, lab)
            if s > best_score:
                best, best_score, best_method = quad, s, method

    info = {"found": best_score >= MIN_SCORE, "score": round(best_score, 3),
            "method": best_method}
    if not info["found"]:
        return None, info
    return best / scale, info


# ------------------------------------------------------------------ 6. flatten
def flatten(image: np.ndarray, quad: np.ndarray, pad: float = 0.01) -> np.ndarray:
    """Warp the 4 corners to an upright rectangle (with a small safety margin)."""
    quad = order_corners(quad)
    centre = quad.mean(0)
    quad = (centre + (quad - centre) * (1 + pad)).astype(np.float32)
    tl, tr, br, bl = quad
    width = int(round(max(np.linalg.norm(tr - tl), np.linalg.norm(br - bl))))
    height = int(round(max(np.linalg.norm(bl - tl), np.linalg.norm(br - tr))))
    dst = np.float32([[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]])
    matrix = cv2.getPerspectiveTransform(quad, dst)
    return cv2.warpPerspective(image, matrix, (width, height), flags=cv2.INTER_CUBIC,
                               borderMode=cv2.BORDER_REPLICATE)
