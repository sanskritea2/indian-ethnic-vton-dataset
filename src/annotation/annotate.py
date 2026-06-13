"""End-to-end annotation: walks dataset/, emits annotations.jsonl"""
from __future__ import annotations
import json
from pathlib import Path
from tqdm import tqdm
from .color_extractor import dominant_color
from .pattern_detector import detect_pattern

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "dataset"

def main():
    out = DATA / "metadata" / "annotations.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with out.open("w", encoding="utf-8") as f:
        for cat_dir in sorted(DATA.iterdir()):
            if not cat_dir.is_dir() or cat_dir.name == "metadata": continue
            for img in tqdm(list(cat_dir.glob("*.jpg")), desc=cat_dir.name):
                rec = {
                    "image_id": img.name,
                    "category": cat_dir.name,
                    "color": dominant_color(img),
                    "pattern": detect_pattern(img),
                    "sleeve_type": "unknown",
                    "neck_type": "unknown",
                    "fabric": "unknown",
                }
                f.write(json.dumps(rec) + "\n"); n += 1
    print(f"Wrote {n} annotations → {out}")

if __name__ == "__main__":
    main()
