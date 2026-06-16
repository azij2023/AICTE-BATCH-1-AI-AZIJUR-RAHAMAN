"""Streamlit UI for the AI Fashion Design Generator.

Runs the full pipeline in-process (no separate API server needed):
    prompt -> generated designs -> similar products.

Run with:  streamlit run app.py
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

import streamlit as st

import config
from src.generation.generator import DesignGenerator
from src.embedding.encoder import ImageEncoder
from src.search.search import ProductSearch
from src.recommend.ranker import rank

st.set_page_config(page_title="AI Fashion Design Generator", layout="wide")


@st.cache_resource
def load_pipeline():
    generator = DesignGenerator()
    encoder = ImageEncoder()
    try:
        search = ProductSearch()
    except FileNotFoundError:
        search = None
    return generator, encoder, search


generator, encoder, search = load_pipeline()

st.title("👗 AI Fashion Design Generator")
st.caption("Describe a garment in plain words, generate designs, and discover similar affordable products.")

with st.sidebar:
    st.header("Settings")
    num_images = st.slider("Designs to generate", 1, 4, 2)
    price_max = st.slider("Max price (INR)", 0, 8000, 8000, step=100)
    top_k = st.slider("Recommendations", 3, 12, 6)
    mode_note = ("Real Stable Diffusion + CLIP"
                 if generator.mode == "diffusion" else
                 "Demo mode — placeholder generations, colour-based matching")
    st.info(f"Generator: **{generator.mode}**\n\nEncoder: **{encoder.mode}**\n\n{mode_note}")
    if search is None:
        st.warning("Product index not found. Run build_catalog.py then build_index.py.")

prompt = st.text_input(
    "Describe your design",
    placeholder="a pastel summer dress with floral patterns and puffed sleeves",
)

if st.button("Generate", type="primary") and prompt.strip():
    with st.spinner("Generating designs..."):
        images = generator.generate(prompt, num_images)

    st.subheader("Generated designs")
    cols = st.columns(len(images))
    for col, img in zip(cols, images):
        col.image(img, use_container_width=True)

    if search is not None:
        with st.spinner("Finding similar products..."):
            qvec = encoder.encode_image(images[0])
            candidates = search.search(qvec, k=max(top_k * 3, 15))
            recs = rank(candidates, price_max=(price_max or None), top_k=top_k)

        st.subheader("Similar products you can buy")
        ncols = min(len(recs), 3) or 1
        rcols = st.columns(ncols)
        for idx, r in enumerate(recs):
            with rcols[idx % ncols]:
                st.image(str(config.CATALOG_DIR / r["image_path"]), use_container_width=True)
                st.markdown(f"**{r['title']}**")
                st.markdown(f"₹{int(r['price'])}  ·  match {r['similarity']:.2f}")
                st.markdown(f"[View product]({r['url']})")
