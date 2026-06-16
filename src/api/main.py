"""FastAPI service exposing the generation + recommendation pipeline."""
import sys
import io
import base64
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from typing import Optional, List
from fastapi import FastAPI
from pydantic import BaseModel

import config
from src.generation.generator import DesignGenerator
from src.embedding.encoder import ImageEncoder
from src.search.search import ProductSearch
from src.recommend.ranker import rank

app = FastAPI(title="AI Fashion Design Generator")

_generator: Optional[DesignGenerator] = None
_encoder: Optional[ImageEncoder] = None
_search: Optional[ProductSearch] = None


def _img_to_data_url(img) -> str:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


@app.on_event("startup")
def _startup():
    global _generator, _encoder, _search
    _generator = DesignGenerator()
    _encoder = ImageEncoder()
    try:
        _search = ProductSearch()
    except FileNotFoundError as exc:
        print(f"[api] {exc}")
        _search = None


class GenerateReq(BaseModel):
    prompt: str
    num_images: int = 2
    seed: Optional[int] = None


class DesignReq(BaseModel):
    prompt: str
    num_images: int = 2
    price_max: Optional[float] = None
    top_k: int = 8
    seed: Optional[int] = None


@app.get("/health")
def health():
    return {
        "status": "ok",
        "generator": _generator.mode if _generator else None,
        "encoder": _encoder.mode if _encoder else None,
        "search_ready": _search is not None,
    }


@app.post("/generate")
def generate(req: GenerateReq):
    images = _generator.generate(req.prompt, req.num_images, req.seed)
    return {"images": [_img_to_data_url(i) for i in images]}


@app.post("/design")
def design(req: DesignReq):
    images = _generator.generate(req.prompt, req.num_images, req.seed)
    recommendations: List[dict] = []
    if _search is not None and images:
        qvec = _encoder.encode_image(images[0])
        candidates = _search.search(qvec, k=max(req.top_k * 3, 15))
        recommendations = rank(candidates, price_max=req.price_max, top_k=req.top_k)
    return {
        "images": [_img_to_data_url(i) for i in images],
        "recommendations": recommendations,
    }
