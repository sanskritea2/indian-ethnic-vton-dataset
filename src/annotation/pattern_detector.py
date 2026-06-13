"""Rule-based pattern heuristic (solid / striped / floral / printed).
For production, swap in a fine-tuned ResNet head."""
from __future__ import annotations
from pathlib import Path
import cv2, numpy as np

def detect_pattern(image_path: Path) -> str:
    im = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
    if im is None: return "unknown"
    edges = cv2.Canny(im, 80, 160)
    density = edges.mean() / 255.0
    # Hough lines for stripes
    lines = cv2.HoughLinesP(edges, 1, np.pi/180, 80, minLineLength=40, maxLineGap=5)
    line_count = 0 if lines is None else len(lines)

    if density < 0.02: return "solid"
    if line_count > 25 and density < 0.10: return "striped"
    if density > 0.12: return "floral"
    return "printed"
