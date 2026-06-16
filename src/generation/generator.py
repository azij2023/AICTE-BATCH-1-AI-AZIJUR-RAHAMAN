"""Design generation.

Uses Stable Diffusion (optionally with a fine-tuned LoRA adapter) when the
models are available. Otherwise produces a clearly-labelled placeholder image
whose dominant colour is derived from the prompt, so the rest of the pipeline
(embedding -> search -> recommend) can run and demonstrate sensible behaviour.
"""
import hashlib
import math
import random
import textwrap

from PIL import Image, ImageDraw, ImageFont

import config
from src.generation.prompt_utils import build_prompt

# Named colours shared with the catalog builder so placeholder generations are
# colour-coherent with the products in demo mode.
COLOR_MAP = {
    "red": (200, 50, 50), "blue": (50, 90, 200), "navy": (30, 45, 90),
    "green": (60, 150, 80), "yellow": (225, 200, 70), "orange": (230, 140, 50),
    "pink": (235, 150, 180), "purple": (140, 80, 180), "black": (35, 35, 40),
    "white": (235, 235, 235), "grey": (140, 140, 145), "gray": (140, 140, 145),
    "brown": (130, 90, 60), "beige": (215, 200, 170), "pastel": (200, 215, 235),
}


def color_from_prompt(prompt: str):
    p = (prompt or "").lower()
    for name, rgb in COLOR_MAP.items():
        if name in p:
            return rgb
    return (150, 150, 155)


class DesignGenerator:
    def __init__(self):
        self.mode = "fallback"
        self.pipe = None

        if config.real_models_available():
            try:
                import torch
                from diffusers import StableDiffusionPipeline

                self.torch = torch
                self.device = "cuda" if torch.cuda.is_available() else "cpu"
                dtype = torch.float16 if self.device == "cuda" else torch.float32
                self.pipe = StableDiffusionPipeline.from_pretrained(
                    config.SD_MODEL_ID, torch_dtype=dtype, safety_checker=None
                ).to(self.device)

                if config.LORA_DIR.exists() and any(config.LORA_DIR.iterdir()):
                    try:
                        self.pipe.load_lora_weights(str(config.LORA_DIR))
                        print("[generator] LoRA weights loaded.")
                    except Exception as exc:  # noqa: BLE001
                        print(f"[generator] Could not load LoRA ({exc}); using base model.")

                self.mode = "diffusion"
            except Exception as exc:  # noqa: BLE001
                print(f"[generator] Stable Diffusion unavailable ({exc}); using placeholder generator.")

        if self.mode == "fallback":
            print("[generator] Using placeholder generator (demo mode).")

    # ------------------------------------------------------------------ public
    def generate(self, prompt: str, num_images: int = 1, seed: int = None):
        if self.mode == "diffusion":
            return self._generate_sd(prompt, num_images, seed)
        return [self._placeholder(prompt, i) for i in range(num_images)]

    # ------------------------------------------------------------------ private
    def _generate_sd(self, prompt, num_images, seed):
        full, negative = build_prompt(prompt)
        generator = None
        if seed is not None:
            generator = self.torch.Generator(device=self.device).manual_seed(seed)
        result = self.pipe(
            [full] * num_images,
            negative_prompt=[negative] * num_images,
            num_inference_steps=config.NUM_INFERENCE_STEPS,
            guidance_scale=config.GUIDANCE_SCALE,
            generator=generator,
        )
        return result.images

    def _placeholder(self, prompt, idx):
        base = color_from_prompt(prompt)
        size = config.IMAGE_SIZE
        bg = (252, 248, 243)
        img = Image.new("RGB", (size, size), bg)
        draw = ImageDraw.Draw(img)

        p = (prompt or "").lower()
        r, g, b = base
        dark    = (max(0, r - 55),  max(0, g - 55),  max(0, b - 55))
        darker  = (max(0, r - 85),  max(0, g - 85),  max(0, b - 85))
        light   = (min(255, r + 55), min(255, g + 55), min(255, b + 55))
        lighter = (min(255, r + 85), min(255, g + 85), min(255, b + 85))
        gold    = (212, 175, 55)

        is_floral  = any(w in p for w in ("floral", "flower", "bloom", "rose", "daisy"))
        is_striped = any(w in p for w in ("stripe", "striped", "pinstripe"))
        is_plaid   = any(w in p for w in ("plaid", "check", "tartan", "gingham"))
        is_party   = any(w in p for w in ("party", "evening", "gown", "cocktail", "glam"))
        is_off     = "off-shoulder" in p or "off shoulder" in p
        is_ruffled = any(w in p for w in ("ruffle", "frill", "layered"))

        if any(w in p for w in ("shirt", "top", "blouse", "tee", "jacket", "coat", "hoodie", "cardigan", "sweater")):
            garment = "top"
        elif any(w in p for w in ("trouser", "pant", "jeans", "shorts", "skirt")):
            garment = "bottom"
        else:
            garment = "dress"

        cx = size // 2
        rng = random.Random(idx * 137)

        # subtle mannequin outline
        mc = (210, 205, 200)
        draw.ellipse([cx - 22, 28, cx + 22, 82], outline=mc, width=2)
        draw.line([cx - 8, 82, cx - 10, 110], fill=mc, width=2)
        draw.line([cx + 8, 82, cx + 10, 110], fill=mc, width=2)

        if garment == "dress":
            skirt_bottom = 455 if is_party else 425

            # bodice with waist taper
            bodice = [(cx-80, 110), (cx+80, 110),
                      (cx+58, 135), (cx+44, 205),
                      (cx-44, 205), (cx-58, 135)]
            draw.polygon(bodice, fill=base, outline=dark)

            # skirt
            skirt = [(cx-44, 205), (cx+44, 205),
                     (cx+(145 if is_party else 115), skirt_bottom),
                     (cx-(145 if is_party else 115), skirt_bottom)]
            draw.polygon(skirt, fill=light, outline=dark)

            # waistband
            draw.rectangle([cx-45, 202, cx+45, 214], fill=darker)

            # neckline
            if is_off:
                draw.line([cx-92, 110, cx+92, 110], fill=darker, width=5)
                for i in range(-80, 85, 18):
                    draw.arc([cx+i-9, 103, cx+i+9, 118], 0, 180, fill=lighter, width=2)
            else:
                draw.polygon([(cx-38, 110), (cx, 158), (cx+38, 110)],
                             fill=bg, outline=dark)

            # straps / shoulders
            if not is_off:
                draw.line([cx-62, 132, cx-72, 110], fill=dark, width=5)
                draw.line([cx+62, 132, cx+72, 110], fill=dark, width=5)

            # pattern overlay on skirt
            if is_floral:
                for _ in range(28):
                    fx = rng.randint(cx - 130, cx + 130)
                    fy = rng.randint(218, skirt_bottom - 15)
                    draw.ellipse([fx-5, fy-5, fx+5, fy+5], fill=darker)
                    for ang in range(0, 360, 60):
                        rad = math.radians(ang)
                        px2 = int(fx + 9 * math.cos(rad))
                        py2 = int(fy + 9 * math.sin(rad))
                        draw.ellipse([px2-3, py2-3, px2+3, py2+3], fill=lighter)

            elif is_striped:
                for i in range(-180, 200, 18):
                    x1, y1 = cx - 130 + i, 205
                    x2, y2 = cx - 130 + i + 55, skirt_bottom
                    draw.line([x1, y1, x2, y2], fill=dark, width=2)

            elif is_plaid:
                for i in range(-130, 135, 20):
                    draw.line([cx+i, 205, cx+i, skirt_bottom], fill=dark, width=1)
                for j in range(205, skirt_bottom, 20):
                    draw.line([cx-130, j, cx+130, j], fill=dark, width=1)

            # ruffled hem
            if is_ruffled:
                for i in range(-130, 135, 22):
                    draw.arc([cx+i-11, skirt_bottom-14, cx+i+11, skirt_bottom+4],
                             0, 180, fill=lighter, width=3)

            # party sparkles
            if is_party:
                for _ in range(20):
                    sx = rng.randint(cx-140, cx+140)
                    sy = rng.randint(215, skirt_bottom)
                    s = rng.randint(2, 5)
                    draw.ellipse([sx-s, sy-s, sx+s, sy+s], fill=gold)

            # hem line
            draw.line([cx-(145 if is_party else 115), skirt_bottom,
                       cx+(145 if is_party else 115), skirt_bottom],
                      fill=darker, width=2)

        elif garment == "top":
            sleeve_l = [(cx-75, 110), (cx-145, 248), (cx-122, 258), (cx-62, 138)]
            sleeve_r = [(cx+75, 110), (cx+145, 248), (cx+122, 258), (cx+62, 138)]
            draw.polygon(sleeve_l, fill=light,  outline=dark)
            draw.polygon(sleeve_r, fill=light,  outline=dark)
            draw.polygon([(cx-75, 110), (cx+75, 110),
                          (cx+64, 325), (cx-64, 325)],
                         fill=base, outline=dark)
            # collar / lapels
            draw.polygon([(cx-35, 110), (cx, 158), (cx-18, 110)],
                         fill=bg, outline=dark)
            draw.polygon([(cx+35, 110), (cx, 158), (cx+18, 110)],
                         fill=bg, outline=dark)
            # buttons
            for by in range(168, 320, 28):
                draw.ellipse([cx-7, by-7, cx+7, by+7], fill=darker, outline=dark)
            # chest pocket
            draw.rectangle([cx+22, 158, cx+62, 198], outline=dark, width=2)
            if is_striped:
                for i in range(-60, 65, 15):
                    draw.line([cx+i, 110, cx+i, 325], fill=dark, width=1)

        else:  # bottom
            draw.rectangle([cx-88, 152, cx+88, 184], fill=darker)
            draw.ellipse([cx-12, 152, cx+12, 174], fill=dark)  # belt buckle
            draw.polygon([(cx-88, 184), (cx-4, 184),
                          (cx-16, 425), (cx-98, 425)],
                         fill=base, outline=dark)
            draw.polygon([(cx+4, 184), (cx+88, 184),
                          (cx+98, 425), (cx+16, 425)],
                         fill=base, outline=dark)
            # pockets
            draw.arc([cx-84, 188, cx-22, 240], 180, 360, fill=dark, width=2)
            draw.arc([cx+22, 188, cx+84, 240], 180, 360, fill=dark, width=2)
            # seam
            draw.line([cx-46, 184, cx-38, 425], fill=dark, width=1)
            draw.line([cx+46, 184, cx+38, 425], fill=dark, width=1)
            if is_striped:
                for i in range(-82, 88, 14):
                    draw.line([cx+i, 184, cx+i, 425], fill=darker, width=1)

        # elegant frame
        draw.rectangle([3, 3, size-4, size-4], outline=(185, 178, 170), width=1)

        # fashion card label
        draw.rectangle([0, size-58, size, size], fill=(22, 18, 16))
        font = ImageFont.load_default()
        caption = textwrap.fill((prompt or "design").strip(), width=42)
        draw.multiline_text((14, size-51), caption, fill=(228, 222, 215), font=font)

        return img
