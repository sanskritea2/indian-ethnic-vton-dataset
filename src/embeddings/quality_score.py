"""Composite data-quality score per image (0–1)."""
from __future__ import annotations
from pathlib import Path
import cv2, numpy as np

def quality_score(path: Path) -> float:
    im = cv2.imread(str(path))
    if im is None: return 0.0
    h, w = im.shape[:2]
    gray = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
    blur = cv2.Laplacian(gray, cv2.CV_64F).var()
    brightness = gray.mean()
    res_score = min(min(w,h) / 1024, 1.0)
    blur_score = min(blur / 300, 1.0)
    bright_score = 1.0 - abs(brightness - 128) / 128
    return float(np.clip(0.4*res_score + 0.4*blur_score + 0.2*bright_score, 0, 1))
