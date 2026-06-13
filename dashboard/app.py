"""Indian Ethnic Wear VTON Dataset — Streamlit Dashboard.

Run: streamlit run dashboard/app.py
"""
from __future__ import annotations
import json
from pathlib import Path
from collections import Counter

import streamlit as st
import pandas as pd
import plotly.express as px
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "dataset"
META = DATA / "metadata"

st.set_page_config(page_title="Indian Ethnic VTON Dataset", layout="wide", page_icon="🪡")
st.title("🪡 Indian Ethnic Wear Dataset — VTON Dashboard")
st.caption("Custom dataset pipeline · Annotation · Segmentation · Pose · CLIP Search")

def load_annotations() -> pd.DataFrame:
    f = META / "annotations.jsonl"
    if not f.exists(): return pd.DataFrame()
    return pd.DataFrame([json.loads(l) for l in f.read_text().splitlines() if l.strip()])

def category_counts() -> Counter:
    c = Counter()
    for cat in DATA.iterdir():
        if cat.is_dir() and cat.name != "metadata":
            c[cat.name] = sum(1 for _ in cat.glob("*.jpg"))
    return c

ann = load_annotations()
cats = category_counts()
total = sum(cats.values())

tab1, tab2, tab3, tab4, tab5 = st.tabs(
    ["📊 Overview","🎨 Colors & Patterns","🩺 Quality","🧵 Browse","🔍 Similarity Search"]
)

with tab1:
    c1,c2,c3,c4 = st.columns(4)
    c1.metric("Total images", total)
    c2.metric("Categories", len(cats))
    c3.metric("Annotated", len(ann))
    c4.metric("Missing annotations", max(total - len(ann), 0))
    if cats:
        df = pd.DataFrame({"category": list(cats), "count": list(cats.values())})
        st.plotly_chart(px.bar(df, x="category", y="count", title="Images per category", color="category"),
                        use_container_width=True)

with tab2:
    if ann.empty:
        st.info("Run `python -m src.annotation.annotate` to populate annotations.")
    else:
        col1, col2 = st.columns(2)
        with col1:
            st.plotly_chart(px.pie(ann, names="color", title="Color distribution"), use_container_width=True)
        with col2:
            st.plotly_chart(px.pie(ann, names="pattern", title="Pattern distribution"), use_container_width=True)
        st.dataframe(ann.head(50))

with tab3:
    st.subheader("Dataset health")
    duplicates = META / "duplicates.json"
    issues = []
    if total == 0: issues.append("No images collected yet.")
    if ann.empty:  issues.append("No annotations file present.")
    if not (META / "clip_embeddings.npy").exists(): issues.append("CLIP index not built.")
    if not issues:
        st.success("All checks passed.")
    else:
        for i in issues: st.warning(i)

with tab4:
    cat = st.selectbox("Category", list(cats.keys()) if cats else ["—"])
    if cats:
        imgs = list((DATA / cat).glob("*.jpg"))[:24]
        cols = st.columns(4)
        for i, p in enumerate(imgs):
            with cols[i % 4]:
                st.image(Image.open(p), caption=p.name, use_container_width=True)

with tab5:
    st.write("Upload an image to find visually similar items via CLIP embeddings.")
    up = st.file_uploader("Query image", type=["jpg","jpeg","png"])
    if up and (META / "clip_embeddings.npy").exists():
        from src.embeddings.clip_embedder import search
        tmp = META / "_query.jpg"
        tmp.write_bytes(up.read())
        results = search(tmp, top_k=8)
        st.write("Top matches:")
        cols = st.columns(4)
        for i, (name, sim) in enumerate(results):
            # find path
            for cat in DATA.iterdir():
                p = cat / name
                if p.exists():
                    with cols[i % 4]:
                        st.image(str(p), caption=f"{name} ({sim:.2f})", use_container_width=True)
                    break
