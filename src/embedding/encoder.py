"""Image encoding.

Uses OpenAI CLIP (ViT-B/32) to map images into a 512-d embedding space when
the model is available. Otherwise falls back to a deterministic, colour-based
embedding so the search pipeline still functions in demo mode (recommendations
become colour-coherent rather than semantically rich).

The same encoder must be used to build the index and to query it.
"""
import numpy as np
from PIL import Image

import config


class ImageEncoder:
    def __init__(self):
        self.mode = "fallback"
        self.model = None
        self.processor = None

        if config.real_models_available():
            try:
                import torch
                from transformers import CLIPModel, CLIPProcessor

                self.torch = torch
                self.device = "cuda" if torch.cuda.is_available() else "cpu"
                self.model = CLIPModel.from_pretrained(config.CLIP_MODEL_ID).to(self.device)
                self.model.eval()
                self.processor = CLIPProcessor.from_pretrained(config.CLIP_MODEL_ID)
                self.mode = "clip"
            except Exception as exc:  # noqa: BLE001
                print(f"[encoder] CLIP unavailable ({exc}); using fallback encoder.")

        if self.mode == "fallback":
            print("[encoder] Using colour-based fallback embeddings (demo mode).")

    # ------------------------------------------------------------------ public
    def encode_image(self, image: Image.Image) -> np.ndarray:
        return self.encode_images([image])[0]

    def encode_images(self, images):
        if self.mode == "clip":
            return self._encode_clip(images)
        return np.stack([self._fallback(im) for im in images])

    # ------------------------------------------------------------------ private
    def _encode_clip(self, images):
        imgs = [im.convert("RGB") for im in images]
        inputs = self.processor(images=imgs, return_tensors="pt").to(self.device)
        with self.torch.no_grad():
            feats = self.model.get_image_features(**inputs)
        feats = feats.cpu().numpy().astype("float32")
        feats /= np.linalg.norm(feats, axis=1, keepdims=True) + 1e-8
        return feats

    def _fallback(self, image: Image.Image) -> np.ndarray:
        """Colour-thumbnail embedding: visually/colour-similar images map close."""
        small = image.convert("RGB").resize((16, 16))
        arr = np.asarray(small, dtype="float32").flatten()  # 16*16*3 = 768
        if arr.shape[0] >= config.EMBED_DIM:
            vec = arr[: config.EMBED_DIM]
        else:
            vec = np.pad(arr, (0, config.EMBED_DIM - arr.shape[0]))
        vec /= np.linalg.norm(vec) + 1e-8
        return vec.astype("float32")
