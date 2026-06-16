"""End-to-end pipeline tests (run in demo mode by default)."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np

import config
from src.generation.generator import DesignGenerator
from src.embedding.encoder import ImageEncoder
from src.recommend.ranker import rank


def test_generation_and_embedding():
    gen = DesignGenerator()
    imgs = gen.generate("a red summer dress", num_images=2)
    assert len(imgs) == 2

    enc = ImageEncoder()
    vec = enc.encode_image(imgs[0])
    assert vec.shape == (config.EMBED_DIM,)
    assert abs(float(np.linalg.norm(vec)) - 1.0) < 1e-3


def test_ranker_price_filter():
    candidates = [
        {"product_id": "1", "price": 500, "similarity": 0.9},
        {"product_id": "2", "price": 5000, "similarity": 0.95},
        {"product_id": "3", "price": 1200, "similarity": 0.7},
    ]
    ranked = rank(candidates, price_max=2000, top_k=5)
    ids = [c["product_id"] for c in ranked]
    assert "2" not in ids          # filtered out by price
    assert ranked[0]["product_id"] == "1"  # high similarity, low price wins


def test_search_if_index_exists():
    if not config.INDEX_PATH.exists():
        return  # index not built yet; skip
    from src.search.search import ProductSearch

    gen = DesignGenerator()
    enc = ImageEncoder()
    search = ProductSearch()
    img = gen.generate("a blue jacket", num_images=1)[0]
    results = search.search(enc.encode_image(img), k=5)
    assert len(results) > 0
    assert "similarity" in results[0]
