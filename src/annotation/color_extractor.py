"""K-Means dominant color extraction → human-readable color name."""
from __future__ import annotations
from pathlib import Path
import numpy as np, cv2
from sklearn.cluster import KMeans

# 14 perceptually common fashion colors
PALETTE = {
    "black":(0,0,0),"white":(255,255,255),"red":(200,30,30),"maroon":(128,0,32),
    "pink":(255,105,180),"orange":(255,140,0),"yellow":(240,210,40),
    "green":(40,160,80),"blue":(40,80,200),"navy":(20,30,90),
    "purple":(128,0,128),"brown":(120,70,40),"beige":(220,200,170),"grey":(150,150,150),
}

def _nearest(rgb):
    r,g,b = rgb
    return min(PALETTE, key=lambda k: (PALETTE[k][0]-r)**2+(PALETTE[k][1]-g)**2+(PALETTE[k][2]-b)**2)

def dominant_color(image_path: Path, k: int = 4) -> str:
    im = cv2.imread(str(image_path))
    if im is None: return "unknown"
    im = cv2.cvtColor(cv2.resize(im, (128,128)), cv2.COLOR_BGR2RGB).reshape(-1,3)
    km = KMeans(n_clusters=k, n_init=4, random_state=0).fit(im)
    counts = np.bincount(km.labels_)
    return _nearest(km.cluster_centers_[counts.argmax()].astype(int))
