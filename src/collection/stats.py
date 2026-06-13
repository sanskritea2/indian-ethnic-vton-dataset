"""Compute dataset statistics → metadata/stats.json"""
from __future__ import annotations
import json
from pathlib import Path
from collections import Counter
ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "dataset"

def compute() -> dict:
    counts = Counter()
    total = 0
    for cat_dir in DATA.iterdir():
        if cat_dir.is_dir() and cat_dir.name != "metadata":
            n = sum(1 for _ in cat_dir.glob("*.jpg"))
            counts[cat_dir.name] = n; total += n
    stats = {"total_images": total, "categories": dict(counts)}
    out = DATA / "metadata" / "stats.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(stats, indent=2))
    return stats

if __name__ == "__main__":
    print(json.dumps(compute(), indent=2))
