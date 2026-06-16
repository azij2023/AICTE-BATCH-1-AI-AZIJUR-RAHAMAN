"""Generate a synthetic product catalog: images + metadata.csv.

This is the single source of truth for products and lets the project run
end-to-end with no web scraping. To use real products later, replace this
output with your own metadata.csv (same columns) and product images.

Schema: product_id, title, category, color, style, price, currency, url, image_path
"""
import sys
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd
from PIL import Image, ImageDraw, ImageFont

import config
from src.generation.generator import COLOR_MAP

# category -> (min_price, max_price) in INR
CATEGORIES = {
    "dress": (1200, 4500), "shirt": (500, 2200), "t-shirt": (300, 1500),
    "jeans": (900, 3500), "jacket": (1800, 6000), "hoodie": (800, 2800),
    "skirt": (600, 2500), "kurta": (700, 3000), "saree": (1500, 8000),
    "trousers": (800, 3200),
}
STYLES = ["casual", "formal", "summer", "winter", "party", "ethnic", "streetwear", "minimal"]


def _make_image(color_rgb, label, path, size=512, category="dress"):
    bg = (245, 245, 248)
    img = Image.new("RGB", (size, size), bg)
    draw = ImageDraw.Draw(img)

    r, g, b = color_rgb
    dark = (max(0, r - 40), max(0, g - 40), max(0, b - 40))
    light = (min(255, r + 40), min(255, g + 40), min(255, b + 40))
    cx, cy = size // 2, size // 2

    tops = {"shirt", "t-shirt", "jacket", "hoodie", "kurta"}
    bottoms = {"jeans", "skirt", "trousers"}

    if category in bottoms:
        draw.rectangle([cx - 80, 160, cx + 80, 190], fill=dark)
        draw.polygon([(cx - 80, 190), (cx - 5, 190), (cx - 15, 400), (cx - 100, 400)],
                     fill=color_rgb, outline=dark)
        draw.polygon([(cx + 5, 190), (cx + 80, 190), (cx + 100, 400), (cx + 15, 400)],
                     fill=color_rgb, outline=dark)
    elif category in tops:
        sleeve_l = [(cx - 75, 150), (cx - 130, 230), (cx - 110, 238), (cx - 65, 175)]
        sleeve_r = [(cx + 75, 150), (cx + 130, 230), (cx + 110, 238), (cx + 65, 175)]
        draw.polygon(sleeve_l, fill=light, outline=dark)
        draw.polygon(sleeve_r, fill=light, outline=dark)
        draw.polygon([(cx - 75, 150), (cx + 75, 150), (cx + 65, 310), (cx - 65, 310)],
                     fill=color_rgb, outline=dark)
        draw.line([(cx - 40, 150), (cx, 180), (cx + 40, 150)], fill=dark, width=3)
    else:  # dress, saree, etc.
        draw.polygon([(cx - 70, 130), (cx + 70, 130), (cx + 55, 230), (cx - 55, 230)],
                     fill=color_rgb, outline=dark)
        draw.polygon([(cx - 55, 230), (cx + 55, 230), (cx + 120, 420), (cx - 120, 420)],
                     fill=light, outline=dark)
        draw.line([(cx - 70, 130), (cx, 175), (cx + 70, 130)], fill=dark, width=3)
        draw.line([(cx - 70, 130), (cx - 85, 105)], fill=dark, width=4)
        draw.line([(cx + 70, 130), (cx + 85, 105)], fill=dark, width=4)

    draw.rectangle([4, 4, size - 5, size - 5], outline=(200, 200, 205), width=2)
    draw.rectangle([0, size - 40, size, size], fill=(30, 30, 35))
    font = ImageFont.load_default()
    draw.text((10, size - 30), label, fill=(240, 240, 240), font=font)
    img.save(path)


def build(n=120, seed=42):
    random.seed(seed)
    color_names = [c for c in COLOR_MAP if c != "gray"]  # drop duplicate of 'grey'
    rows = []
    for i in range(n):
        cat = random.choice(list(CATEGORIES))
        color = random.choice(color_names)
        style = random.choice(STYLES)
        lo, hi = CATEGORIES[cat]
        price = round(random.uniform(lo, hi), -1)  # round to nearest 10
        pid = f"{i + 1:04d}"
        fname = f"{pid}.png"
        _make_image(COLOR_MAP[color], f"{color} {cat}", config.CATALOG_IMAGES_DIR / fname, category=cat)
        rows.append({
            "product_id": pid,
            "title": f"{style.title()} {color.title()} {cat.title()}",
            "category": cat,
            "color": color,
            "style": style,
            "price": price,
            "currency": "INR",
            "url": f"https://example-shop.com/p/{pid}",
            "image_path": f"images/{fname}",
        })

    df = pd.DataFrame(rows)
    df.to_csv(config.CATALOG_METADATA, index=False)
    print(f"[catalog] Wrote {len(df)} products -> {config.CATALOG_METADATA}")
    print(f"[catalog] Images in {config.CATALOG_IMAGES_DIR}")


if __name__ == "__main__":
    build()
