"""Optional: load public research datasets (DeepFashion, Fashionpedia) and
map their items into the Indian-category folder layout where possible.
Stubbed to keep this file lightweight; extend per your dataset license."""
from pathlib import Path
import logging
log = logging.getLogger("open_loader")

def load_deepfashion(src: Path, dest: Path) -> int:
    log.info("DeepFashion loader stub — implement category mapping per LICENSE.")
    return 0
