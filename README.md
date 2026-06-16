# AI Fashion Design Generator

**Text-to-Clothing Design Using Generative AI with Product Recommendation**

Describe a garment in plain words → the system generates clothing design images,
then recommends visually similar, affordable real products. Built to make fashion
design accessible to people without artistic or technical skills.

```
prompt ──► generate designs (Stable Diffusion) ──► embed (CLIP) ──► search (FAISS) ──► rank by match + price
```

---

## ✨ Two modes

The project runs in either mode automatically:

| Mode | When | Generation | Recommendations |
|------|------|------------|-----------------|
| **Demo** (default) | no GPU / ML libs not installed | labelled placeholder images, colour from prompt | colour-based matching over the catalog |
| **Real** | GPU + `requirements-ml.txt` installed | Stable Diffusion (+ optional LoRA) | CLIP semantic/visual similarity |

Demo mode lets you run the whole app and verify the pipeline on any laptop.
Installing the ML requirements on a GPU machine upgrades it to real generation —
**no code changes needed**.

---

## 📁 Project structure

```
ai-fashion-generator/
├── config.py                  # paths, model IDs, params, mode detection
├── app.py                     # Streamlit UI (runs the whole pipeline)
├── src/
│   ├── generation/
│   │   ├── generator.py       # Stable Diffusion (+LoRA) / placeholder generator
│   │   └── prompt_utils.py    # style template + negative prompt
│   ├── embedding/
│   │   └── encoder.py         # CLIP / colour-based fallback encoder
│   ├── search/
│   │   ├── indexer.py         # build FAISS index from catalog (offline)
│   │   └── search.py          # query-time nearest-neighbour search
│   ├── recommend/
│   │   └── ranker.py          # similarity + affordability ranking
│   └── api/
│       └── main.py            # FastAPI service (/generate, /design, /health)
├── scripts/
│   ├── build_catalog.py       # generate synthetic product catalog
│   ├── build_index.py         # build the FAISS index
│   └── finetune_lora.py       # LoRA fine-tuning template (run on GPU)
├── tests/
│   └── test_pipeline.py
├── data/                      # catalog + index (generated; git-ignored)
├── models/lora/               # fine-tuned adapter goes here
├── requirements.txt           # core (runs demo)
├── requirements-ml.txt        # torch/diffusers/transformers (real models)
└── Dockerfile
```

---

## 🚀 Quick start (demo mode, any machine)

```bash
# 1. install core dependencies
pip install -r requirements.txt

# 2. build the product catalog and search index (one time)
python scripts/build_catalog.py
python scripts/build_index.py

# 3a. run the web app
streamlit run app.py

# 3b. OR run the API
uvicorn src.api.main:app --reload
```

Open the Streamlit URL, type a description (e.g. *"a red party dress"*), and you'll
see generated designs plus matching products from the catalog.

---

## 🔥 Enabling real generation (GPU)

On a machine with a GPU (your own, Google Colab, or Kaggle):

```bash
pip install -r requirements.txt -r requirements-ml.txt
python scripts/build_catalog.py
python scripts/build_index.py     # now builds a CLIP-based index
streamlit run app.py
```

On first run, model weights download from Hugging Face automatically
(~4–5 GB for Stable Diffusion 1.5, ~600 MB for CLIP). The app detects the GPU
and switches to real generation. Check the sidebar — it shows the active mode.

> If you switch between demo and real mode, **rebuild the index**
> (`python scripts/build_index.py`) so it matches the active encoder.

### Optional: fine-tune a LoRA for better fashion images

```bash
# put fashion training images in data/finetune/
#   (filenames become captions, e.g. red_summer_dress.png -> "red summer dress")
python scripts/finetune_lora.py
```

The adapter is saved to `models/lora/` and auto-loaded by the generator next run.
See `scripts/finetune_lora.py` for parameters (rank, learning rate, steps).

---

## 🔌 API reference

| Method | Endpoint    | Body                                              | Returns |
|--------|-------------|---------------------------------------------------|---------|
| GET    | `/health`   | —                                                 | status + active modes |
| POST   | `/generate` | `{prompt, num_images, seed?}`                     | design images (base64 data URLs) |
| POST   | `/design`   | `{prompt, num_images, price_max?, top_k, seed?}`  | designs **+** ranked recommendations |

Example:
```bash
curl -X POST localhost:8000/design \
  -H "Content-Type: application/json" \
  -d '{"prompt": "a pastel summer dress", "num_images": 2, "price_max": 3000, "top_k": 6}'
```

---

## 🛍️ Using real products

The catalog is synthetic so the project runs out of the box. To use real products,
replace `data/catalog/metadata.csv` (and the images it points to) with your own,
keeping these columns:

```
product_id, title, category, color, style, price, currency, url, image_path
```

Then rebuild the index: `python scripts/build_index.py`.
Respect each source's terms of service and robots.txt when collecting product data.

---

## 🐳 Docker

```bash
docker build -t fashion-gen .
docker run -p 8501:8501 fashion-gen
```

(The image runs demo mode. For real models, base the image on a CUDA image and
also install `requirements-ml.txt`.)

---

## 🧪 Tests

```bash
python -m pytest tests/ -q
```

---

## 📊 Evaluation pointers

- **Generation quality:** FID (realism), CLIP score (prompt–image alignment), human survey.
- **Recommendation quality:** Precision@K / Recall@K, qualitative match review.

---

## 🧭 Roadmap ideas

Virtual try-on · 3D / pattern export · taste personalisation · sustainability filter ·
multi-language prompts.
