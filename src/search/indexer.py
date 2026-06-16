"""Offline pipeline: build a FAISS index from the product catalog.

Encodes every catalog image with the shared encoder and writes a cosine-
similarity index (inner product over L2-normalised vectors).
"""
import numpy as np
import pandas as pd
import faiss
from PIL import Image

import config
from src.embedding.encoder import ImageEncoder


def build_index():
    if not config.CATALOG_METADATA.exists():
        raise FileNotFoundError(
            "Catalog not found. Run `python scripts/build_catalog.py` first."
        )

    df = pd.read_csv(config.CATALOG_METADATA)
    encoder = ImageEncoder()

    vectors = []
    for _, row in df.iterrows():
        img = Image.open(config.CATALOG_DIR / row["image_path"])
        vectors.append(encoder.encode_image(img))

    matrix = np.stack(vectors).astype("float32")
    index = faiss.IndexFlatIP(config.EMBED_DIM)  # cosine sim via normalised vectors
    index.add(matrix)
    faiss.write_index(index, str(config.INDEX_PATH))
    print(f"[indexer] Indexed {index.ntotal} products -> {config.INDEX_PATH}")
    return index


if __name__ == "__main__":
    build_index()
