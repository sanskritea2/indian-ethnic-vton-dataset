"""CLIP ViT-B/32 image embeddings + cosine similarity search index."""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np, torch
from PIL import Image

try:
    import clip  # openai/CLIP
except ImportError:
    clip = None

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "dataset"
META = DATA / "metadata"

class CLIPEmbedder:
    def __init__(self, device: str | None = None):
        if clip is None: raise RuntimeError("Install CLIP: pip install git+https://github.com/openai/CLIP.git")
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model, self.preprocess = clip.load("ViT-B/32", device=self.device)

    @torch.inference_mode()
    def embed(self, path: Path) -> np.ndarray:
        x = self.preprocess(Image.open(path).convert("RGB")).unsqueeze(0).to(self.device)
        v = self.model.encode_image(x).float().cpu().numpy()[0]
        return v / (np.linalg.norm(v) + 1e-9)

    def build_index(self) -> dict:
        ids, vecs = [], []
        for img in DATA.rglob("*.jpg"):
            if "metadata" in img.parts: continue
            ids.append(img.name); vecs.append(self.embed(img))
        arr = np.stack(vecs).astype(np.float32)
        np.save(META / "clip_embeddings.npy", arr)
        (META / "clip_ids.json").write_text(json.dumps(ids))
        return {"n": len(ids), "dim": arr.shape[1]}

def search(query_image: Path, top_k: int = 8) -> list[tuple[str,float]]:
    emb = CLIPEmbedder().embed(query_image)
    arr = np.load(META / "clip_embeddings.npy")
    ids = json.loads((META / "clip_ids.json").read_text())
    sims = arr @ emb
    idx = sims.argsort()[::-1][:top_k]
    return [(ids[i], float(sims[i])) for i in idx]

if __name__ == "__main__":
    print(CLIPEmbedder().build_index())
