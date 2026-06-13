from pathlib import Path
from PIL import Image
import numpy as np, tempfile
from src.annotation.color_extractor import dominant_color

def test_blue_image():
    with tempfile.TemporaryDirectory() as d:
        p = Path(d)/"x.jpg"
        Image.fromarray((np.ones((64,64,3),dtype="uint8")*np.array([40,80,200],dtype="uint8"))).save(p)
        assert dominant_color(p) in {"blue","navy"}
