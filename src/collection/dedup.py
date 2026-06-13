"""Perceptual-hash duplicate removal across the dataset."""
from __future__ import annotations
from pathlib import Path
import imagehash, logging
from PIL import Image
from collections import defaultdict

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("dedup")
ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "dataset"

def run(threshold: int = 4) -> dict:
    buckets: dict[str, list[Path]] = defaultdict(list)
    for img in DATA.rglob("*.jpg"):
        try:
            h = str(imagehash.phash(Image.open(img)))
            buckets[h].append(img)
        except Exception as e:
            log.warning("skip %s: %s", img, e)
    removed = 0
    for paths in buckets.values():
        for dup in paths[1:]:
            dup.unlink(missing_ok=True); removed += 1
    log.info("Removed %d duplicates", removed)
    return {"removed": removed, "unique": len(buckets)}

if __name__ == "__main__":
    run()
