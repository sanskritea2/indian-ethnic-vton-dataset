from pathlib import Path
import numpy as np, tempfile, cv2
from src.embeddings.quality_score import quality_score

def test_quality_range():
    with tempfile.TemporaryDirectory() as d:
        p = Path(d)/"x.jpg"
        cv2.imwrite(str(p), (np.random.rand(800,800,3)*255).astype("uint8"))
        s = quality_score(p)
        assert 0.0 <= s <= 1.0
