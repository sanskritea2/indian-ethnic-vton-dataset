#!/usr/bin/env bash
set -euo pipefail
echo "1) Collection (templates — configure sources first)"
# python -m src.collection.scraper --source myntra --category kurti --limit 200
python -m src.collection.dedup
python -m src.collection.quality_filter --min-resolution 512
python -m src.collection.stats
echo "2) Annotation"
python -m src.annotation.annotate
echo "3) Segmentation"
python -m src.segmentation.segmenter
echo "4) Pose"
python -m src.pose.pose_estimator
echo "5) CLIP embeddings"
python -m src.embeddings.clip_embedder
echo "Done. Launch dashboard: streamlit run dashboard/app.py"
