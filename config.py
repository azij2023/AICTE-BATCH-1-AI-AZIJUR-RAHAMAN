"""Central configuration for the AI Fashion Design Generator.

All paths, model identifiers and tunable parameters live here so the rest of
the codebase has a single source of truth.
"""
from pathlib import Path
import os

# ---------------------------------------------------------------- Paths
ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
CATALOG_DIR = DATA_DIR / "catalog"
CATALOG_IMAGES_DIR = CATALOG_DIR / "images"
CATALOG_METADATA = CATALOG_DIR / "metadata.csv"
INDEX_PATH = DATA_DIR / "product.index"
GENERATED_DIR = DATA_DIR / "generated"
LORA_DIR = ROOT / "models" / "lora"

for _d in (DATA_DIR, CATALOG_DIR, CATALOG_IMAGES_DIR, GENERATED_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------- Models
SD_MODEL_ID = os.getenv("SD_MODEL_ID", "runwayml/stable-diffusion-v1-5")
CLIP_MODEL_ID = os.getenv("CLIP_MODEL_ID", "openai/clip-vit-base-patch32")
# CLIP ViT-B/32 image features are 512-d; the fallback encoder matches this so
# the FAISS index dimension is identical in both modes.
EMBED_DIM = 512

# ---------------------------------------------------------------- Generation
NUM_INFERENCE_STEPS = int(os.getenv("NUM_INFERENCE_STEPS", "30"))
GUIDANCE_SCALE = float(os.getenv("GUIDANCE_SCALE", "7.5"))
IMAGE_SIZE = 512

# ---------------------------------------------------------------- Ranking
RANK_ALPHA = 1.0    # weight on visual similarity
RANK_BETA = 0.15    # penalty on normalised price (affordability bias)

# ---------------------------------------------------------------- Mode
# Set FASHION_DEMO=1 to force lightweight demo mode even if torch is installed.
FORCE_DEMO = os.getenv("FASHION_DEMO", "0") == "1"


def real_models_available() -> bool:
    """True if heavy ML libraries can be imported and demo mode is not forced.

    Each component still attempts its own model load and falls back gracefully,
    so this is only a fast pre-check.
    """
    if FORCE_DEMO:
        return False
    try:
        import torch  # noqa: F401
        return True
    except Exception:
        return False
