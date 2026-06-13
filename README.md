# Indian Ethnic Wear Dataset for Virtual Try-On Systems (VTON)

> A custom, portfolio-grade computer-vision dataset pipeline focused on Indian women's
> ethnic categories — **kurti, saree, lehenga, salwar suit, anarkali, co-ord set,
> dress, top** — with annotations, garment segmentation, human pose estimation,
> CLIP embeddings, and a Streamlit dashboard.

**Author:** Your Name · ML Internship Portfolio Project
**Stack:** PyTorch · OpenCV · MediaPipe · CLIP · Streamlit · scikit-learn

---

## Table of Contents
1. [Project Overview](#project-overview)
2. [Dataset Pipeline](#dataset-pipeline)
3. [Annotation Process](#annotation-process)
4. [Segmentation Process](#segmentation-process)
5. [Pose Estimation Process](#pose-estimation-process)
6. [Embeddings & Similarity Search](#embeddings--similarity-search)
7. [Dashboard](#dashboard)
8. [Architecture](#architecture)
9. [Setup](#setup)
10. [Future Improvements](#future-improvements)

---

## Project Overview

Virtual Try-On (VTON) research is dominated by Western fashion datasets
(DeepFashion, VITON, VITON-HD, DressCode). Indian ethnic wear introduces
**unique geometric and textural challenges**: pleated drapes (saree pallu),
multi-layer garments (lehenga + dupatta), high-frequency embroidery, and
asymmetric silhouettes. This project builds an end-to-end pipeline to
**collect, annotate, segment, pose-tag, and analyze** an Indian ethnic-wear
dataset suitable for downstream VTON model training.

**Pipeline stages**
1. Collection — scraper templates + dedup + quality filter
2. Annotation — category / color / pattern / sleeve / neck / fabric
3. Segmentation — garment mask via PyTorch DeepLabV3 + GrabCut refinement
4. Pose — MediaPipe 33-landmark keypoints
5. Embeddings — CLIP ViT-B/32 + cosine similarity search
6. Analysis — Streamlit dashboard with health metrics

---

## Dataset Pipeline

```text
dataset/
├── kurti/
├── saree/
├── lehenga/
├── salwar_suit/
├── anarkali/
├── coord_set/
├── dress/
├── top/
└── metadata/
    ├── manifest.csv
    ├── annotations.jsonl
    └── stats.json
```

Run:
```bash
python -m src.collection.scraper --source myntra --category kurti --limit 200
python -m src.collection.dedup
python -m src.collection.quality_filter --min-resolution 512
python -m src.collection.stats
```

> **Ethics:** Scraper templates respect `robots.txt` and add polite rate
> limiting. Use only for research and personal portfolio purposes; do not
> republish source images. For a fully reproducible variant, swap in the
> open-dataset loader (`src/collection/open_loader.py`).

---

## Annotation Process

Hybrid: a **rule-based color/pattern detector** seeds initial labels which
are then verified by a small ResNet-18 multi-head classifier
(`src/annotation/attribute_classifier.py`). Final labels stored as JSONL.

```json
{
  "image_id": "kurti_0001.jpg",
  "category": "kurti",
  "color": "blue",
  "pattern": "floral",
  "sleeve_type": "3/4 sleeve",
  "neck_type": "round neck",
  "fabric": "cotton",
  "quality_score": 0.91
}
```

---

## Segmentation Process

`src/segmentation/segmenter.py` runs DeepLabV3-ResNet50 (torchvision)
followed by GrabCut refinement and morphological cleanup. Masks are
saved as 8-bit PNGs aligned to the source resolution.

---

## Pose Estimation Process

`src/pose/pose_estimator.py` wraps MediaPipe Pose to emit 33 normalized
landmarks per image, plus a compact subset used by VTON warping:

```json
{"left_shoulder":[0.41,0.27],"right_shoulder":[0.59,0.27],"left_elbow":[0.36,0.45]}
```

---

## Embeddings & Similarity Search

`src/embeddings/clip_embedder.py` indexes every image with CLIP ViT-B/32.
Cosine similarity powers "find visually similar kurtis" in the dashboard.

---

## Dashboard

```bash
streamlit run dashboard/app.py
```
Tabs: **Overview · Categories · Colors · Patterns · Quality · Similarity Search**.

---

## Architecture

See `docs/architecture.mmd` and `docs/workflow.mmd`.

---

## Setup

```bash
git clone <repo>
cd indian-ethnic-vton-dataset
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python scripts/init_dataset.py
streamlit run dashboard/app.py
```

Python 3.10+ recommended. GPU optional but speeds up segmentation/CLIP.

---

## Future Improvements
- Dupatta and pallu sub-segmentation
- Try-On warping baseline (TPS + ClothFlow)
- Diffusion-based synthetic augmentation
- Multilingual captioning (Hindi/Tamil/Bengali)
- Active-learning loop for annotation efficiency

---

## License
MIT — research and educational use.
