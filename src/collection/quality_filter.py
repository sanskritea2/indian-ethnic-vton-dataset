"""Quality filter: resolution, blur (Laplacian variance), brightness."""
from __future__ import annotations
import argparse, logging
from pathlib import Path
import cv2, numpy as np

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("quality")
ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "dataset"

def score(path: Path) -> tuple[float,int,int,float]:
    im = cv2.imread(str(path))
    if im is None: return 0.0, 0, 0, 0.0
    h, w = im.shape[:2]
    gray = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
    blur = cv2.Laplacian(gray, cv2.CV_64F).var()
    brightness = float(gray.mean())
    return blur, w, h, brightness

def main(min_res: int = 512, min_blur: float = 60.0):
    removed = 0
    for img in list(DATA.rglob("*.jpg")):
        blur, w, h, b = score(img)
        if min(w, h) < min_res or blur < min_blur or b < 20 or b > 240:
            log.info("drop %s (res=%dx%d blur=%.1f bright=%.1f)", img.name, w, h, blur, b)
            img.unlink(missing_ok=True); removed += 1
    log.info("Removed %d low-quality images", removed)

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--min-resolution", type=int, default=512)
    ap.add_argument("--min-blur", type=float, default=60.0)
    args = ap.parse_args()
    main(args.min_resolution, args.min_blur)
