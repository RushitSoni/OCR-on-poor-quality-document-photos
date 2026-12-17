#!/usr/bin/env python3
"""
make_receipt_testset_hf.py - ONE-FILE test-set builder from REAL receipts of
    https://huggingface.co/datasets/prithivMLmods/Openpdf-MultiReceipt-1K   (folder: datasets/*.pdf)

GOAL: compare OCR / your pipeline on  ORIGINAL (good) receipt  vs  EVERY kind of degraded copy of it.

What it does
  1. Downloads a candidate pool of PDFs (or reads a local folder with --pdf_dir), renders page 1, auto-crops it.
  2. AUTO-SELECTS N distinct, real, readable RECEIPTS (default 10):
        * receipt-shaped only (tall, narrow)  -> A4 invoices / tickets / forms are rejected
        * sharp, good contrast, little skew, enough text
        * NO REPEATS: same-vendor / same-template receipts are rejected
          (header-logo feature matching + header text + page similarity), one aspect-ratio bucket can't dominate
  3. POSITIVE  = the real receipt, untouched (flat crop)               [--positive_mode table: lying on a table]
  4. NEGATIVES = for EVERY positive, EVERY defect type (10 categories), at the severity level(s) you choose:
        blur_gaussian, blur_motion, skew_rotation, perspective_tilt, crease_wrinkle, low_light,
        shadow_glare, noise_lowres, low_contrast_bg, combined_hard
     => default: 10 positives + 10 x 10 negatives = 110 images.  ids:  neg_<pos no>_<category>_s<severity>
        e.g. neg_03_blur_motion_s2  = receipt #3, motion blur, severity 2
     Blur / motion / low-res strength is scaled to the receipt's size in the photo, so the same severity is
     comparably hard for narrow and wide receipts (effective values are written to the ground truth).
  5. Writes selected_ids.txt, ground_truth.json, manifest.csv, labels_to_verify.csv, contact_sheet.jpg, README.md

Install:   pip install numpy pillow opencv-python pymupdf huggingface_hub
Run:       python make_receipt_testset_hf.py                              # 10 originals x 10 defects (severity 2) = 110 imgs
           python make_receipt_testset_hf.py --severities 1,3             # two severity levels each   = 210 imgs
           python make_receipt_testset_hf.py --severities 1,2,3,4         # all levels                 = 410 imgs
           python make_receipt_testset_hf.py --pool 300 --seed 7          # bigger pool / different picks
           python make_receipt_testset_hf.py --exclude 1232,1237          # drop receipts you dislike (file numbers)
           python make_receipt_testset_hf.py --include 176,365            # force specific receipts in
           python make_receipt_testset_hf.py --pdf_dir my_pdfs            # already-downloaded PDFs
           python make_receipt_testset_hf.py --labels verified.csv        # hand-checked GT: id,company,date,address,total

NOTE on ground truth: the PDFs have no labels. company/date/address/total are DRAFTS parsed from the PDF's noisy
OCR text layer (auto_draft=true). Fix them once in labels_to_verify.csv -> save as verified.csv -> re-run with --labels.
Corner quads / rotation / degradation parameters are exact.
"""
import argparse
import csv
import difflib
import functools
import json
import math
import random
import re
import zlib
import zipfile
from pathlib import Path

import cv2
import numpy as np

REPO = "prithivMLmods/Openpdf-MultiReceipt-1K"
HF_BLOB = "https://huggingface.co/datasets/" + REPO + "/blob/main/"
CW, CH = 1536, 2048
RECEIPT_W = 1000
CATS = ["blur_gaussian", "blur_motion", "skew_rotation", "perspective_tilt",
        "crease_wrinkle", "low_light", "shadow_glare", "noise_lowres",
        "low_contrast_bg", "combined_hard"]

# --------------------------------------------------------------------------- backgrounds
def make_background(kind, seed, tone=225, clutter=False):
    rs = np.random.RandomState(seed)
    if kind == "wood":
        streak = cv2.resize(rs.rand(CH // 60 + 2, CW // 3 + 2).astype(np.float32), (CW, CH), interpolation=cv2.INTER_CUBIC)
        n = 0.72 + 0.55 * streak
        img = np.array([62, 105, 150], np.float32)[None, None, :] * n[..., None]
        pw = rs.randint(260, 380)
        for x in range(0, CW, pw):
            img[:, x:x + pw] *= rs.uniform(0.88, 1.1)
            img[:, x:x + 5] *= 0.35
    elif kind == "dark":
        n = cv2.GaussianBlur(rs.rand(CH, CW).astype(np.float32), (0, 0), 1.2)
        img = np.array([52, 47, 44], np.float32)[None, None, :] * (0.8 + 0.5 * n[..., None])
    elif kind == "cloth":
        yy, xx = np.mgrid[0:CH, 0:CW].astype(np.float32)
        wv = 0.92 + 0.08 * np.sin(xx / 2.2) * np.sin(yy / 2.2)
        img = np.array([112, 76, 48], np.float32)[None, None, :] * wv[..., None]
        img *= (0.93 + 0.14 * cv2.GaussianBlur(rs.rand(CH, CW).astype(np.float32), (0, 0), 3))[..., None]
    else:  # light laminate / pale table
        n = cv2.GaussianBlur(rs.rand(CH, CW).astype(np.float32), (0, 0), 2.0)
        img = np.array([tone - 3, tone, tone + 2], np.float32)[None, None, :] * (0.97 + 0.06 * n[..., None])
    yy, xx = np.mgrid[0:CH, 0:CW].astype(np.float32)
    r2 = ((xx - CW / 2) / (CW / 2)) ** 2 + ((yy - CH / 2) / (CH / 2)) ** 2
    img *= (1 - 0.22 * r2 / 2)[..., None]
    img = np.clip(img, 0, 255).astype(np.uint8)
    if clutter:
        cv2.line(img, (70, 180), (210, 1100), (40, 40, 170), 22)             # red pen
        cv2.line(img, (70, 180), (82, 245), (30, 30, 30), 22)
        for (cx, cy, r, c) in [(1430, 1860, 70, (110, 150, 180)), (1300, 1960, 55, (150, 170, 190))]:
            cv2.circle(img, (cx, cy), r, c, -1)
            cv2.circle(img, (cx, cy), r, (80, 100, 120), 4)
        cv2.rectangle(img, (1290, -10), (1560, 420), (45, 42, 40), -1)       # phone corner
        cv2.circle(img, (60, 1900), 80, (90, 90, 95), 10)                    # key ring
        img = cv2.GaussianBlur(img, (0, 0), 1.2)
    return img


# --------------------------------------------------------------------------- receipt crumpling
def crumple(img, strength, rs):
    h, w = img.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    hf = cv2.resize(rs.randn(h // 16 + 2, w // 16 + 2).astype(np.float32), (w, h), interpolation=cv2.INTER_CUBIC)
    hf = cv2.GaussianBlur(hf, (0, 0), 25)
    hf /= (np.abs(hf).max() + 1e-6)
    gyh, gxh = np.gradient(hf)
    fold = np.zeros((h, w), np.float32)
    dark = np.zeros((h, w), np.float32)
    for _ in range(rs.randint(3, 7)):
        ang = rs.uniform(0, math.pi)
        px, py = rs.uniform(0.1, 0.9) * w, rs.uniform(0.1, 0.9) * h
        d = (xx - px) * math.sin(ang) - (yy - py) * math.cos(ang)
        fold += -np.abs(d) * np.exp(-np.abs(d) / 50.0)
        dark += np.exp(-(d / 1.6) ** 2)
    fold = cv2.GaussianBlur(fold, (0, 0), 2.5)
    gyf, gxf = np.gradient(fold)
    lx, ly = -0.6, -0.8
    shade = 1 + 6.0 * strength * (gxh * lx + gyh * ly) + 0.13 * strength * (gxf * lx + gyf * ly) - 0.16 * strength * np.clip(dark, 0, 1)
    mx = xx + (gxh * 230 + gxf * 4.0) * strength
    my = yy + (gyh * 230 + gyf * 4.0) * strength
    out = cv2.remap(img, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE).astype(np.float32)
    return np.clip(out * shade[..., None], 0, 255).astype(np.uint8)


# --------------------------------------------------------------------------- placement on table
def place_on_bg(receipt, bg, rot_deg, persp, shift):
    h, w = receipt.shape[:2]
    ky, kx = persp
    src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    rel = src - np.float32([w / 2, h / 2])
    nx, ny = rel[:, 0] / (w / 2), rel[:, 1] / (h / 2)
    x2, y2 = rel[:, 0] * (1 - ky * ny), rel[:, 1] * (1 - kx * nx)
    th = math.radians(rot_deg)
    xr, yr = x2 * math.cos(th) - y2 * math.sin(th), x2 * math.sin(th) + y2 * math.cos(th)
    pts = np.stack([xr, yr], 1)
    bw, bh = np.ptp(pts[:, 0]), np.ptp(pts[:, 1])
    s = min(0.90 * CW / bw, 0.93 * CH / bh, 1.15)
    dst = (pts * s + np.float32([CW / 2 + shift[0], CH / 2 + shift[1]])).astype(np.float32)
    M = cv2.getPerspectiveTransform(src, dst)
    warped = cv2.warpPerspective(receipt, M, (CW, CH), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
    mask = cv2.warpPerspective(np.full((h, w), 255, np.uint8), M, (CW, CH), flags=cv2.INTER_LINEAR)
    a = cv2.GaussianBlur(mask, (0, 0), 0.8).astype(np.float32) / 255.0
    sh = cv2.warpAffine(mask, np.float32([[1, 0, 14], [0, 1, 20]]), (CW, CH))
    sh = cv2.GaussianBlur(sh, (0, 0), 22).astype(np.float32) / 255.0
    base = bg.astype(np.float32) * (1 - 0.5 * sh[..., None])
    out = base * (1 - a[..., None]) + warped.astype(np.float32) * a[..., None]
    return np.clip(out, 0, 255).astype(np.uint8), dst


# --------------------------------------------------------------------------- photo-level degradation
def apply_photo_ops(photo, d, quad, rs):
    img = photo.astype(np.float32)
    cx, cy = quad.mean(0)
    yy, xx = None, None
    if d.get("shadow") or d.get("glare"):
        yy, xx = np.mgrid[0:CH, 0:CW].astype(np.float32)
    if d.get("shadow"):
        ang, off = rs.uniform(0, 2 * math.pi), rs.uniform(-150, 150)
        dd = (xx - cx) * math.cos(ang) + (yy - cy) * math.sin(ang) - off
        m = 1.0 / (1.0 + np.exp(-dd / 45.0))
        img *= (1 - d["shadow"] * m)[..., None]
    if d.get("glare"):
        gx, gy, sg = cx + rs.uniform(-200, 200), cy + rs.uniform(-300, 300), rs.uniform(140, 220)
        blob = np.exp(-((xx - gx) ** 2 + (yy - gy) ** 2) / (2 * sg ** 2))
        img += d["glare"] * 235 * blob[..., None] * np.array([0.95, 1.0, 1.0], np.float32)
    img = np.clip(img, 0, 255)
    if d.get("light_factor"):
        img = img * d["light_factor"] * np.array([0.88, 0.97, 1.05], np.float32)
    if d.get("gauss_sigma"):
        img = cv2.GaussianBlur(img, (0, 0), d["gauss_sigma"])
    if d.get("motion_len"):
        L = int(d["motion_len"])
        k = np.zeros((L, L), np.float32)
        k[L // 2, :] = 1
        k = cv2.warpAffine(k, cv2.getRotationMatrix2D(((L - 1) / 2, (L - 1) / 2), d["motion_angle"], 1.0), (L, L))
        img = cv2.filter2D(img, -1, k / max(k.sum(), 1e-6))
    q = quad.copy()
    if d.get("lowres_scale"):
        s = d["lowres_scale"]
        img = cv2.resize(img, (int(CW * s), int(CH * s)), interpolation=cv2.INTER_AREA)
        q = quad * s
    if d.get("noise_sigma"):
        img = img + rs.randn(*img.shape).astype(np.float32) * d["noise_sigma"]
    return np.clip(img, 0, 255).astype(np.uint8), q


# --------------------------------------------------------------------------- category definitions
def cat_params(cat, k, rs):
    """Returns (geometry overrides, degradation dict) for category `cat`, severity index k=0..3."""
    g, d = {}, {}
    sg = lambda: rs.choice([-1, 1])
    if cat == "blur_gaussian":
        d["gauss_sigma"] = [2.5, 4.5, 6.5, 9.0][k]
    elif cat == "blur_motion":
        d["motion_len"], d["motion_angle"] = [15, 25, 37, 50][k], rs.uniform(0, 180)
    elif cat == "skew_rotation":
        g["rot"] = sg() * [8, 15, 25, 35][k]
    elif cat == "perspective_tilt":
        ky, kx = [(0.06, 0.03), (0.12, 0.06), (0.18, 0.09), (0.25, 0.12)][k]
        g["persp"], g["rot"] = (sg() * ky, sg() * kx), rs.uniform(-3, 3)
    elif cat == "crease_wrinkle":
        d["crease"] = [0.5, 0.75, 1.0, 1.3][k]
    elif cat == "low_light":
        d["light_factor"], d["noise_sigma"] = [0.40, 0.28, 0.18, 0.11][k], [4, 6, 9, 12][k]
    elif cat == "shadow_glare":
        d["shadow"], d["glare"] = [0.25, 0.5, 0.15, 0.5][k], [0, 0, 0.9, 1.0][k]
    elif cat == "noise_lowres":
        d["lowres_scale"], d["noise_sigma"], d["jpeg_q"] = [0.5, 0.4, 0.32, 0.26][k], [10, 16, 22, 28][k], [35, 28, 20, 14][k]
    elif cat == "low_contrast_bg":
        g.update(bg_kind="light", bg_tone=[205, 218, 228, 236][k], clutter=True, persp=(0.05, 0.03), rot=sg() * 4)
    elif cat == "combined_hard":
        g["persp"] = (sg() * [0.12, 0.15, 0.18, 0.20][k], sg() * 0.08)
        g["rot"] = sg() * [10, 15, 20, 25][k]
        if k == 0:
            d.update(crease=0.7, gauss_sigma=4.0)
        elif k == 1:
            d.update(light_factor=0.3, shadow=0.4, noise_sigma=8)
        elif k == 2:
            d.update(crease=0.8, motion_len=25, motion_angle=rs.uniform(0, 180), glare=0.8)
        else:
            g.update(bg_kind="light", bg_tone=222, clutter=True)
            d.update(crease=1.0, gauss_sigma=5.0, light_factor=0.4, noise_sigma=10, jpeg_q=30)
    return g, d


def review_hint(cat, k):
    return cat == "combined_hard" or k >= 2


# --------------------------------------------------------------------------- build one image
@functools.lru_cache(maxsize=32)
def _bg_cached(kind, seed, tone, clutter):
    return make_background(kind, seed, tone, clutter)


def build_image(flat, base, g, d, seed):
    rs = np.random.RandomState(seed)
    P = {**base, **g}
    receipt = flat
    if d.get("crease"):
        receipt = crumple(flat, d["crease"], rs)
    bg = _bg_cached(P["bg_kind"], P["bg_seed"], P.get("bg_tone", 225), P.get("clutter", False))
    photo, quad = place_on_bg(receipt, bg, P["rot"], P["persp"], P["shift"])
    dd = {"noise_sigma": 2.0, "jpeg_q": 92, **d}
    # make severity comparable for narrow and wide receipts: scale by receipt width in the photo (900px = reference)
    rw = float((np.linalg.norm(quad[1] - quad[0]) + np.linalg.norm(quad[2] - quad[3])) / 2)
    k = float(np.clip(rw / 900.0, 0.45, 1.3))
    if dd.get("gauss_sigma"):
        dd["gauss_sigma"] = round(dd["gauss_sigma"] * k, 2)
    if dd.get("motion_len"):
        dd["motion_len"] = int(max(3, round(dd["motion_len"] * k)))
    if dd.get("lowres_scale"):
        dd["lowres_scale"] = round(min(1.0, dd["lowres_scale"] * 900.0 / rw), 3)   # receipt ends up ~scale*900 px wide
    photo, quad = apply_photo_ops(photo, dd, quad, rs)
    ok, enc = cv2.imencode(".jpg", photo, [cv2.IMWRITE_JPEG_QUALITY, int(dd["jpeg_q"])])
    photo = cv2.imdecode(enc, cv2.IMREAD_COLOR)
    return photo, enc.tobytes(), quad, P, dd


def _py(o):
    if isinstance(o, np.generic):
        return o.item()
    raise TypeError(type(o))


def measure(photo):
    g = cv2.cvtColor(photo, cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(g, cv2.CV_64F).var()), float(g.mean())


def contact_sheet(items, path, cols=10, tw=192, th=256):
    rows = math.ceil(len(items) / cols)
    sheet = np.full((rows * (th + 26), cols * tw, 3), 255, np.uint8)
    for i, (name, img) in enumerate(items):
        r, c = divmod(i, cols)
        t = cv2.resize(img, (tw - 4, th - 4), interpolation=cv2.INTER_AREA)
        y, x = r * (th + 26), c * tw
        sheet[y + 2:y + th - 2, x + 2:x + tw - 2] = t
        cv2.putText(sheet, name.replace("neg_", "").replace("_", " ")[:26], (x + 3, y + th + 14),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.36, (0, 0, 0), 1, cv2.LINE_AA)
    cv2.imwrite(str(path), sheet, [cv2.IMWRITE_JPEG_QUALITY, 85])


# --------------------------------------------------------------------------- PDF -> receipt image
def pdf_first_page(path):
    try:
        import pymupdf as fitz
    except ImportError:
        import fitz
    doc = fitz.open(str(path))
    page = doc[0]
    z = max(1.0, min(4.0, 2200.0 / max(page.rect.width, page.rect.height)))
    pix = page.get_pixmap(matrix=fitz.Matrix(z, z), alpha=False)
    arr = np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.width, pix.n)
    img = cv2.cvtColor(arr, cv2.COLOR_RGB2BGR) if pix.n >= 3 else cv2.cvtColor(arr, cv2.COLOR_GRAY2BGR)
    text, n_pages = page.get_text(), len(doc)
    page_ratio = page.rect.height / page.rect.width
    doc.close()
    return img, text, n_pages, page_ratio


def autocrop(img, pad=30):
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    border = np.concatenate([g[:5].ravel(), g[-5:].ravel(), g[:, :5].ravel(), g[:, -5:].ravel()])
    bg = float(np.median(border))
    ys, xs = np.where(np.abs(g.astype(np.int16) - bg) > 30)
    if len(ys) < 200:
        return img
    y0, y1 = np.percentile(ys, [0.2, 99.8]).astype(int)
    x0, x1 = np.percentile(xs, [0.2, 99.8]).astype(int)
    y0, x0 = max(0, y0 - pad), max(0, x0 - pad)
    y1, x1 = min(img.shape[0], y1 + pad), min(img.shape[1], x1 + pad)
    if (y1 - y0) * (x1 - x0) < 0.08 * img.shape[0] * img.shape[1]:
        return img
    return img[y0:y1, x0:x1]


def est_skew(bw):
    h, w = bw.shape
    small = cv2.resize(bw, (500, max(1, int(h * 500 / w))), interpolation=cv2.INTER_AREA)
    best, ba = -1, 0.0
    for ang in np.arange(-6, 6.01, 0.5):
        M = cv2.getRotationMatrix2D((small.shape[1] / 2, small.shape[0] / 2), float(ang), 1.0)
        r = cv2.warpAffine(small, M, (small.shape[1], small.shape[0]))
        v = float(np.var(r.sum(1)))
        if v > best:
            best, ba = v, float(ang)
    return ba


def metrics(img):
    h, w = img.shape[:2]
    small = cv2.resize(img, (RECEIPT_W, max(1, int(h * RECEIPT_W / w))), interpolation=cv2.INTER_AREA)
    g = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    p1, p50 = np.percentile(g, [1, 50])   # ink level vs paper level (text is sparse, so not p5/p95)
    _, bw = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    v = cv2.resize(g, (96, 160), interpolation=cv2.INTER_AREA).astype(np.float32).ravel()
    v -= v.mean()
    v /= np.linalg.norm(v) + 1e-6
    return dict(lap=float(cv2.Laplacian(g, cv2.CV_64F).var()), contrast=float(p50 - p1), ink=float((bw > 0).mean()),
                skew=abs(est_skew(bw)), ratio=h / w, w=w, h=h, vec=v)


DATE_RE = re.compile(r"\b(\d{1,2})\s?[./-]\s?(\d{1,2})\s?[./-]\s?(\d{2,4})\b")
AMT_RE = re.compile(r"\b\d{1,5}[.,]\s?\d{2}\b")
TOTAL_KW = re.compile(r"summe|total|gesamt|betrag|zu zahlen|\bbar\b|brutto|endbetrag|zahlung", re.I)
ADDR_RE = re.compile(r"\b\d{5}\b|str\.|stra(ß|ss)e|platz|\bweg\b|allee|gasse|ring\b", re.I)


def _amt(s):
    try:
        v = float(s.replace(" ", "").replace(",", "."))
        return v if 0 < v < 100000 else None
    except ValueError:
        return None


def parse_text(text):
    """Draft fields from the (noisy) PDF text layer. Always verify by eye."""
    lines = [l.strip() for l in text.splitlines() if l.strip()]
    company = next((l for l in lines if sum(c.isalpha() for c in l) >= 3), None)
    addr = [l for l in lines[1:12] if ADDR_RE.search(l)][:2]
    date_raw = date_iso = None
    for l in lines:
        m = DATE_RE.search(l)
        if m:
            d, mo, y = int(m[1]), int(m[2]), int(m[3])
            y = y + 2000 if y < 100 else y
            if mo > 12 and d <= 12:
                d, mo = mo, d
            if 1 <= d <= 31 and 1 <= mo <= 12 and 1990 <= y <= 2035:
                date_raw, date_iso = m[0], f"{y:04d}-{mo:02d}-{d:02d}"
                break
    cands = []
    for l in lines:
        if TOTAL_KW.search(l):
            cands += [v for v in (_amt(a) for a in AMT_RE.findall(l)) if v]
    total = f"{max(cands):.2f}" if cands else None
    return dict(company=company, address=", ".join(addr) or None, date_raw=date_raw, date=date_iso, total=total,
                total_raw=total, currency=None, auto_draft=True, ocr_text=text[:1500],
                text_layer_ok=bool(date_iso and total and len(lines) >= 8))


# --------------------------------------------------------------------------- vendor / template de-duplication
_SIFT = None


def header_desc(img):
    """SIFT features of the top 20% of the receipt (logo / shop header)."""
    global _SIFT
    try:
        if _SIFT is None:
            _SIFT = cv2.SIFT_create(nfeatures=300)
    except AttributeError:
        return None
    h, w = img.shape[:2]
    top = cv2.cvtColor(img[:max(60, int(h * 0.2))], cv2.COLOR_BGR2GRAY)
    top = cv2.resize(top, (400, max(40, int(top.shape[0] * 400 / w))), interpolation=cv2.INTER_AREA)
    kp, ds = _SIFT.detectAndCompute(top, None)
    if ds is None or len(kp) < 8:
        return None
    return np.float32([k.pt for k in kp]), ds


def header_inliers(a, b):
    if a is None or b is None:
        return 0
    ms = [p[0] for p in cv2.BFMatcher().knnMatch(a[1], b[1], k=2) if len(p) == 2 and p[0].distance < 0.7 * p[1].distance]
    if len(ms) < 8:
        return 0
    A, B = a[0][[x.queryIdx for x in ms]], b[0][[x.trainIdx for x in ms]]
    _, mask = cv2.estimateAffinePartial2D(A, B, method=cv2.RANSAC, ransacReprojThreshold=4)
    return int(mask.sum()) if mask is not None else 0


def _norm(t):
    return re.sub(r"[^a-z0-9]", "", t.lower())


def _header_text(text):
    return _norm(" ".join([l for l in text.splitlines() if l.strip()][:8]))[:160]


def is_dup(a, b):
    """Same receipt/template/vendor? (page pixels, full text, header text, header logo)."""
    if float(a["m"]["vec"] @ b["m"]["vec"]) > 0.985:
        return True
    ta, tb = a["norm"], b["norm"]
    if len(ta) > 100 and len(tb) > 100 and difflib.SequenceMatcher(None, ta[:600], tb[:600]).ratio() >= 0.95:
        return True
    ha, hb = a["htxt"], b["htxt"]
    if len(ha) > 25 and len(hb) > 25 and difflib.SequenceMatcher(None, ha, hb).ratio() >= 0.60:
        return True
    return header_inliers(a["hdesc"], b["hdesc"]) >= 35


def fid_num(fid):
    m_ = re.search(r"\((\d+)\)", fid)
    return int(m_.group(1)) if m_ else None


# --------------------------------------------------------------------------- selection
def rank01(vals):
    order = np.argsort(np.argsort(vals))
    return order / max(1, len(vals) - 1)


def select(cands, n, forced=()):
    def a4_like(c):
        return 1.35 <= c["page_ratio"] <= 1.45

    def hard(c):
        m = c["m"]
        return (1.8 <= m["ratio"] <= 5.0 and not (a4_like(c) and m["ratio"] < 2.0) and m["w"] >= 300
                and 0.004 <= m["ink"] <= 0.30 and m["contrast"] >= 90 and m["skew"] <= 2.5 and c["nlines"] >= 8)

    def soft(c):
        m = c["m"]
        return (1.6 <= m["ratio"] <= 6.0 and not (a4_like(c) and m["ratio"] < 2.0) and m["w"] >= 250
                and 0.003 <= m["ink"] <= 0.35 and m["contrast"] >= 60 and m["skew"] <= 4.0 and c["nlines"] >= 5)

    pool = [c for c in cands if hard(c)]
    if len(pool) < 2 * n:
        print(f"[warn] only {len(pool)} receipts pass the strict filter - relaxing (increase --pool for better picks)")
        pool = [c for c in cands if soft(c)]
    if not pool:
        raise SystemExit("No receipt-like PDFs in the pool - increase --pool or check --pdf_dir")
    rl, rc = rank01([c["m"]["lap"] for c in pool]), rank01([c["m"]["contrast"] for c in pool])
    for c, a_, b_ in zip(pool, rl, rc):
        m = c["m"]
        c["score"] = float(0.40 * a_ + 0.25 * b_ + 0.15 * (1 - min(abs(m["ink"] - 0.05) / 0.05, 1))
                           + 0.10 * (1 - min(m["skew"] / 2.5, 1)) + 0.10 * c["parsed"]["text_layer_ok"])
    pool.sort(key=lambda c: -c["score"])
    picked = []
    for c in forced:                                         # --include
        c.setdefault("score", 9.0)
        picked.append(c)
    cap, buckets = max(2, math.ceil(n / 3)), {}
    for c in picked:
        b = int(round(c["m"]["ratio"] * 2))
        buckets[b] = buckets.get(b, 0) + 1
    for c in pool:                                           # pass 1: distinct + aspect variety
        if len(picked) >= n:
            break
        if c in picked or any(is_dup(c, p) for p in picked):
            continue
        b = int(round(c["m"]["ratio"] * 2))
        if buckets.get(b, 0) >= cap:
            continue
        picked.append(c)
        buckets[b] = buckets.get(b, 0) + 1
    for c in pool:                                           # pass 2: distinct, ignore aspect cap
        if len(picked) >= n:
            break
        if c not in picked and not any(is_dup(c, p) for p in picked):
            picked.append(c)
    if len(picked) < n:
        print(f"[warn] only {len(picked)} DISTINCT receipts found - raise --pool (e.g. 300) to get {n} without repeats")
    return picked


def fit_thumb(img, tw, th):
    h, w = img.shape[:2]
    s = min((tw - 4) / w, (th - 4) / h)
    t = cv2.resize(img, (max(1, int(w * s)), max(1, int(h * s))), interpolation=cv2.INTER_AREA)
    canvas = np.full((th, tw, 3), 255, np.uint8)
    y0, x0 = (th - t.shape[0]) // 2, (tw - t.shape[1]) // 2
    canvas[y0:y0 + t.shape[0], x0:x0 + t.shape[1]] = t
    return canvas


def contact_sheet_grid(rows, path, tw=150, th=200):
    """rows: list of list of (label, image); one row per original receipt."""
    ncol = max(len(r) for r in rows)
    sheet = np.full((len(rows) * (th + 16), ncol * tw, 3), 255, np.uint8)
    for r, row in enumerate(rows):
        for c, (label, img) in enumerate(row):
            y, x = r * (th + 16), c * tw
            sheet[y:y + th, x:x + tw] = fit_thumb(img, tw, th)
            cv2.putText(sheet, label[:24], (x + 3, y + th + 12), cv2.FONT_HERSHEY_SIMPLEX, 0.33, (0, 0, 0), 1, cv2.LINE_AA)
    cv2.imwrite(str(path), sheet, [cv2.IMWRITE_JPEG_QUALITY, 85])


# --------------------------------------------------------------------------- main
def gather_pdfs(a, out, include):
    if a.pdf_dir:
        return [(f"datasets/{p.name}", p) for p in sorted(Path(a.pdf_dir).rglob("*.pdf"))]
    try:
        from huggingface_hub import HfApi, hf_hub_download
    except ImportError:
        raise SystemExit("pip install huggingface_hub   (or download PDFs yourself and use --pdf_dir)")
    names = sorted(f for f in HfApi().list_repo_files(REPO, repo_type="dataset") if f.startswith("datasets/") and f.endswith(".pdf"))
    print(f"dataset has {len(names)} PDFs; downloading a random pool of {min(a.pool, len(names))} (seed {a.seed})")
    chosen = random.Random(a.seed).sample(names, min(a.pool, len(names)))
    for n_ in include:
        nm = f"datasets/receipt ({n_}).pdf"
        if nm in names and nm not in chosen:
            chosen.append(nm)
    res = []
    for i, f in enumerate(chosen, 1):
        try:
            res.append((f, Path(hf_hub_download(REPO, f, repo_type="dataset", local_dir=str(out / "_pool")))))
        except Exception as e:
            print("  skip", f, e)
        if i % 25 == 0:
            print(f"  downloaded {i}/{len(chosen)}")
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="receipt_testset_hf")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--n_pos", type=int, default=10, help="number of original (positive) receipts")
    ap.add_argument("--severities", default="2",
                    help="comma list of severity levels 1(mild)..4(severe) applied to EVERY defect type of EVERY receipt (default 2)")
    ap.add_argument("--pool", type=int, default=150, help="how many PDFs to download as candidates")
    ap.add_argument("--pdf_dir", default=None, help="use already-downloaded PDFs instead of downloading")
    ap.add_argument("--exclude", default="", help="receipt file numbers to never pick, e.g. 1232,1237")
    ap.add_argument("--include", default="", help="receipt file numbers to force in, e.g. 176,365")
    ap.add_argument("--positive_mode", choices=["flat", "table"], default="flat",
                    help="flat = untouched real scan (default). table = real scan photographed flat on a table")
    ap.add_argument("--labels", default=None, help="CSV with hand-verified GT: id (or source_file),company,date,address,total")
    ap.add_argument("--zip", action="store_true")
    a = ap.parse_args()
    sevs = sorted({max(1, min(4, int(x))) for x in a.severities.split(",") if x.strip()}) or [2]
    excl = {int(x) for x in re.findall(r"\d+", a.exclude)}
    incl = [int(x) for x in re.findall(r"\d+", a.include)]
    out = Path(a.out)
    (out / "images").mkdir(parents=True, exist_ok=True)
    rnd = random.Random(a.seed)

    # 1-2. candidates
    cands = []
    for fid, path in gather_pdfs(a, out, incl):
        if fid_num(fid) in excl:
            continue
        try:
            img, text, npg, pr = pdf_first_page(path)
            crop = autocrop(img)
            cands.append(dict(fid=fid, path=path, img=crop, m=metrics(crop), parsed=parse_text(text), pages=npg, page_ratio=pr,
                              norm=_norm(text), htxt=_header_text(text), hdesc=header_desc(crop),
                              nlines=len([l for l in text.splitlines() if l.strip()])))
        except Exception as e:
            print("  skip", fid, e)
    print(f"{len(cands)} candidate receipts analysed")
    forced = [c for c in cands if fid_num(c["fid"]) in incl]
    picked = select(cands, a.n_pos, forced)
    n_pos = len(picked)

    ver = {}
    if a.labels:
        with open(a.labels, newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                for key in (r.get("id"), r.get("source_file")):
                    if key:
                        ver[key] = r

    flats, fields, flat_native = [], [], []
    for i, c in enumerate(picked):
        img = c["img"]
        s = min(1.0, 2000.0 / max(img.shape[:2]))
        flat_native.append(cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else img)
        h, w = img.shape[:2]
        sc = min(RECEIPT_W / w, 1700 / h)
        flats.append(cv2.resize(img, (int(w * sc), int(h * sc)), interpolation=cv2.INTER_AREA if sc < 1 else cv2.INTER_CUBIC))
        f = {k: v for k, v in c["parsed"].items() if k != "text_layer_ok"}
        v = ver.get(f"pos_{i + 1:02d}") or ver.get(c["fid"])
        if v:
            f.update(company=v.get("company") or f["company"], date=v.get("date") or f["date"],
                     address=v.get("address") or f["address"], total=v.get("total") or f["total"], auto_draft=False)
        fields.append(f)

    bases = [dict(bg_kind=["wood", "dark", "cloth"][i % 3], bg_seed=a.seed * 100 + i, rot=rnd.uniform(-2.5, 2.5),
                  persp=(rnd.uniform(-0.02, 0.02), rnd.uniform(-0.02, 0.02)), shift=(rnd.uniform(-35, 35), rnd.uniform(-35, 35)))
             for i in range(n_pos)]

    records, photos = [], {}

    def add(sid, label, cat, sev, src_i, photo, jpg, quad, P, dd, review):
        (out / "images" / f"{sid}.jpg").write_bytes(jpg)
        lap, br = measure(photo)
        h, w = photo.shape[:2]
        c = picked[src_i]
        rw = float((np.linalg.norm(quad[1] - quad[0]) + np.linalg.norm(quad[2] - quad[3])) / 2)
        records.append(dict(
            id=sid, file=f"images/{sid}.jpg", label=label, category=cat, severity=sev, source_positive=f"pos_{src_i + 1:02d}",
            source_file=c["fid"], source_url=HF_BLOB + c["fid"].replace(" ", "%20"), review_expected=review, fields=fields[src_i],
            geometry=dict(image_size=[w, h], receipt_corners_px=[[round(float(x), 1), round(float(y), 1)] for x, y in quad],
                          corner_order="TL,TR,BR,BL of the receipt", receipt_width_px=round(rw, 1),
                          rotation_deg=round(float(P["rot"]), 2), keystone_y=round(float(P["persp"][0]), 3),
                          keystone_x=round(float(P["persp"][1]), 3), background=P["bg_kind"]),
            degradation={k: (round(v, 3) if isinstance(v, float) else v) for k, v in dd.items() if k != "noise_sigma" or v},
            measured=dict(blur_var_laplacian=round(lap, 1), mean_brightness=round(br, 1))))
        photos[sid] = photo

    # 4. positives (originals)
    for i in range(n_pos):
        sid = f"pos_{i + 1:02d}"
        if a.positive_mode == "flat":
            im = flat_native[i]
            ok, enc = cv2.imencode(".jpg", im, [cv2.IMWRITE_JPEG_QUALITY, 95])
            h, w = im.shape[:2]
            add(sid, "positive", "clean", 0, i, cv2.imdecode(enc, cv2.IMREAD_COLOR), enc.tobytes(),
                np.float32([[0, 0], [w, 0], [w, h], [0, h]]), dict(rot=0.0, persp=(0.0, 0.0), bg_kind="none"), {"jpeg_q": 95}, False)
        else:
            (out / "flat_originals").mkdir(exist_ok=True)
            cv2.imwrite(str(out / "flat_originals" / f"{sid}.png"), flat_native[i])
            photo, jpg, quad, P, dd = build_image(flats[i], bases[i], {}, {}, zlib.crc32(sid.encode()) + a.seed)
            add(sid, "positive", "clean", 0, i, photo, jpg, quad, P, dd, False)

    # 5. negatives: EVERY original x EVERY defect type x chosen severities
    for i in range(n_pos):
        for cat in CATS:
            for sev in sevs:
                sid = f"neg_{i + 1:02d}_{cat}_s{sev}"
                seed = zlib.crc32(sid.encode()) + a.seed
                g, d = cat_params(cat, sev - 1, np.random.RandomState(seed))
                photo, jpg, quad, P, dd = build_image(flats[i], bases[i], g, d, seed)
                add(sid, "negative", cat, sev, i, photo, jpg, quad, P, dd, review_hint(cat, sev - 1))
        print(f"  receipt {i + 1}/{n_pos} done")

    # 6. metadata
    (out / "ground_truth.json").write_text(json.dumps(records, indent=2, ensure_ascii=False, default=_py), encoding="utf-8")
    cols = ["id", "file", "label", "category", "severity", "source_positive", "source_file", "review_expected", "company", "date",
            "date_raw", "address", "total", "auto_draft", "width", "height", "receipt_width_px", "rotation_deg", "keystone_y",
            "keystone_x", "background", "gauss_sigma", "motion_len", "light_factor", "shadow", "glare", "lowres_scale",
            "noise_sigma", "jpeg_q", "crease", "blur_var_laplacian", "mean_brightness", "corners_json"]
    with open(out / "manifest.csv", "w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=cols)
        wr.writeheader()
        for r in records:
            g_ = r["geometry"]
            row = dict(id=r["id"], file=r["file"], label=r["label"], category=r["category"], severity=r["severity"],
                       source_positive=r["source_positive"], source_file=r["source_file"], review_expected=r["review_expected"],
                       width=g_["image_size"][0], height=g_["image_size"][1], receipt_width_px=g_["receipt_width_px"],
                       rotation_deg=g_["rotation_deg"], keystone_y=g_["keystone_y"], keystone_x=g_["keystone_x"],
                       background=g_["background"], blur_var_laplacian=r["measured"]["blur_var_laplacian"],
                       mean_brightness=r["measured"]["mean_brightness"], corners_json=json.dumps(g_["receipt_corners_px"], default=_py))
            row.update({k: r["fields"].get(k) for k in ("company", "date", "date_raw", "address", "total", "auto_draft")})
            row.update({k: r["degradation"].get(k, "") for k in ("gauss_sigma", "motion_len", "light_factor", "shadow", "glare",
                                                                 "lowres_scale", "noise_sigma", "jpeg_q", "crease")})
            wr.writerow(row)

    with open(out / "labels_to_verify.csv", "w", newline="", encoding="utf-8") as f:
        wr = csv.writer(f)
        wr.writerow(["id", "source_file", "company_draft", "date_draft", "address_draft", "total_draft",
                     "company", "date", "address", "total", "ocr_text_layer"])
        for i, c in enumerate(picked):
            p = fields[i]
            wr.writerow([f"pos_{i + 1:02d}", c["fid"], p["company"], p["date"], p["address"], p["total"], "", "", "", "",
                         (p["ocr_text"] or "").replace("\n", " | ")])

    with open(out / "selected_ids.txt", "w", encoding="utf-8") as f:
        f.write(f"# Source: https://huggingface.co/datasets/{REPO}  (folder datasets/)\n")
        f.write(f"# Pool analysed: {len(cands)} PDFs, seed {a.seed}. {n_pos} distinct receipt-shaped originals picked "
                f"(sharp, contrast, low skew, no same-vendor repeats).\n")
        f.write(f"# Negatives: every original x {len(CATS)} defect types x severities {sevs}\n\n")
        f.write("## ORIGINALS / POSITIVES  (test id | dataset file id | score | url)\n")
        for i, c in enumerate(picked):
            f.write(f"pos_{i + 1:02d} | {c['fid']} | score={c['score']:.3f} | {HF_BLOB + c['fid'].replace(' ', '%20')}\n")
        f.write("\n## NEGATIVES  (test id | derived from | category | severity | dataset file id)\n")
        for r in records:
            if r["label"] == "negative":
                f.write(f"{r['id']} | {r['source_positive']} | {r['category']} | s{r['severity']} | {r['source_file']}\n")

    s0 = sevs[0]
    grid = []
    for i in range(n_pos):
        row = [(f"pos_{i + 1:02d} ORIGINAL", photos[f"pos_{i + 1:02d}"])]
        row += [(cat.replace("_", " ") + f" s{s0}", photos[f"neg_{i + 1:02d}_{cat}_s{s0}"]) for cat in CATS]
        grid.append(row)
    contact_sheet_grid(grid, out / "contact_sheet.jpg")

    n_neg = len(records) - n_pos
    (out / "README.md").write_text(f"""# Real-receipt test set ({len(records)} images) from {REPO}

* {n_pos} originals `pos_XX` = distinct real receipts (positive_mode={a.positive_mode}); dataset ids in `selected_ids.txt`.
* {n_neg} negatives `neg_<NN>_<category>_s<severity>`: EVERY original x {len(CATS)} defect types x severities {sevs}.
  `NN` = the original it was made from. Categories: {', '.join(CATS)}. Severity 1 (mild) .. 4 (severe).
* To compare OCR: run it on `pos_NN`, then on every `neg_NN_*`, and score each against the same ground truth
  (`fields` in ground_truth.json). `manifest.csv` groups them via `source_positive`.
* Ground truth: corner quad / rotation / keystone / degradation parameters are exact. Text fields are DRAFTS from the PDF text
  layer (auto_draft=true): verify in `labels_to_verify.csv`, save as verified.csv, rerun with `--labels verified.csv`.
* Blur / motion / low-res strength is scaled to receipt size in the photo; effective values are stored in `degradation`.
* `review_expected=True` -> pipeline should flag low-confidence fields (severity>=3 and all combined_hard).
""", encoding="utf-8")

    if a.zip:
        zp = Path(str(out) + ".zip")
        with zipfile.ZipFile(zp, "w", zipfile.ZIP_DEFLATED) as z:
            for p in sorted(out.rglob("*")):
                if p.is_file() and "_pool" not in p.parts:
                    z.write(p, p.relative_to(out.parent))
        print("zip ->", zp)
    print(f"Done: {n_pos} originals + {n_neg} negatives = {len(records)} images in {out.resolve()}  |  ids -> {out / 'selected_ids.txt'}")


if __name__ == "__main__":
    main()