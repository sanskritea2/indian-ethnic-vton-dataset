"""Create the dataset folder skeleton."""
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
for c in ["kurti","saree","lehenga","salwar_suit","anarkali","coord_set","dress","top","metadata"]:
    (ROOT / "dataset" / c).mkdir(parents=True, exist_ok=True)
(ROOT / "masks").mkdir(exist_ok=True)
print("Initialized dataset/ and masks/")
