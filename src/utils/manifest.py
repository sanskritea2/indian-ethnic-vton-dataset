"""Build a master CSV manifest of dataset/."""
from pathlib import Path
import csv
ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "dataset"

def build():
    out = DATA / "metadata" / "manifest.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="") as f:
        w = csv.writer(f); w.writerow(["image_id","category","path"])
        for cat in DATA.iterdir():
            if cat.is_dir() and cat.name != "metadata":
                for img in cat.glob("*.jpg"):
                    w.writerow([img.name, cat.name, str(img)])
    return out

if __name__ == "__main__":
    print(build())
