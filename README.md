# Indian Ethnic Wear Dataset for Virtual Try-On Systems

A Computer Vision and Dataset Engineering project focused on creating AI-ready datasets for Indian ethnic fashion. The project addresses the lack of representation of Indian apparel in existing Virtual Try-On (VTON) datasets, which are primarily focused on Western clothing.

---

## Project Overview

This project builds an end-to-end pipeline for:

- Dataset Collection
- Data Cleaning & Quality Filtering
- Duplicate Detection & Removal
- Attribute Annotation
- Garment Segmentation
- Human Pose Estimation
- CLIP-based Image Embeddings
- Fashion Similarity Search
- Dataset Analytics Dashboard

The goal is to create a structured dataset suitable for Virtual Try-On research and fashion AI applications.

---

## Problem Statement

Most publicly available fashion datasets focus on Western apparel and lack sufficient representation of Indian ethnic wear such as:

- Sarees
- Kurtis
- Lehengas
- Salwar Suits
- Anarkalis
- Co-ord Sets
- Dresses
- Tops

This project aims to bridge that gap by building a dataset engineering pipeline specifically for Indian fashion.

---

## Repository Structure

```text
indian-ethnic-vton-dataset/
│
├── dashboard/
├── dataset/
├── docs/
├── masks/
├── notebooks/
├── scripts/
├── src/
│   ├── annotation/
│   ├── collection/
│   ├── embeddings/
│   ├── pose/
│   ├── segmentation/
│   └── utils/
│
├── tests/
├── README.md
├── requirements.txt
└── LICENSE
```

---

## Core Modules

### Dataset Collection

- Image scraping and collection
- Dataset organization
- Metadata generation
- Dataset statistics

### Data Quality Pipeline

- Duplicate image detection
- Quality filtering
- Dataset validation

### Annotation Engine

Automatically extracts:

- Category
- Color
- Pattern
- Sleeve Type
- Neck Type

### Garment Segmentation

Uses:

- PyTorch
- DeepLabV3-ResNet50
- OpenCV
- GrabCut Refinement

Output:

- Clothing masks
- Foreground extraction

### Human Pose Estimation

Uses:

- MediaPipe Pose

Generates:

- Human keypoints
- Body landmarks
- Pose metadata

### CLIP Embeddings

Uses:

- OpenAI CLIP

Features:

- Image embeddings
- Similarity search
- Fashion retrieval

---

## Technology Stack

### Computer Vision

- OpenCV
- PyTorch
- TorchVision
- MediaPipe

### Deep Learning

- DeepLabV3
- CLIP ViT-B/32

### Data Processing

- NumPy
- Pandas

### Dashboard

- Streamlit

---

## Workflow

```text
Raw Images
     │
     ▼
Dataset Collection
     │
     ▼
Duplicate Removal
     │
     ▼
Quality Filtering
     │
     ▼
Annotation Engine
     │
     ▼
Garment Segmentation
     │
     ▼
Pose Estimation
     │
     ▼
CLIP Embeddings
     │
     ▼
Similarity Search
     │
     ▼
Final AI-Ready Dataset
```

---

## Installation

Clone the repository:

```bash
git clone https://github.com/sanskritea2/indian-ethnic-vton-dataset.git
```

Move into the project:

```bash
cd indian-ethnic-vton-dataset
```

Install dependencies:

```bash
pip install -r requirements.txt
```

---

## Running the Dashboard

```bash
streamlit run dashboard/app.py
```

---

## Future Improvements

- Fine-tuned segmentation models
- Virtual Try-On integration
- Larger dataset coverage
- Automatic garment classification
- Multi-modal fashion search
- Real-time recommendation engine

---

## Applications

- Virtual Try-On Systems
- Fashion Recommendation Engines
- E-commerce Search
- Computer Vision Research
- Fashion AI
- Apparel Classification

---

## Author

**Sanskriti Singh**

GitHub: https://github.com/sanskritea2

---

## License

This project is released for educational and research purposes.
