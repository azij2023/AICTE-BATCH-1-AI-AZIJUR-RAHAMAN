"""Build the FAISS product index (wrapper around src.search.indexer)."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.search.indexer import build_index

if __name__ == "__main__":
    build_index()
