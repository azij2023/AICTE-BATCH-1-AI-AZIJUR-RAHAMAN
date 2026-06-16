"""Query-time search over the product index."""
import numpy as np
import pandas as pd
import faiss

import config


class ProductSearch:
    def __init__(self):
        if not config.INDEX_PATH.exists():
            raise FileNotFoundError(
                "Index not found. Run `python scripts/build_index.py` first."
            )
        self.index = faiss.read_index(str(config.INDEX_PATH))
        self.df = pd.read_csv(config.CATALOG_METADATA).reset_index(drop=True)

    def search(self, query_vec: np.ndarray, k: int = 10):
        """Return the k nearest catalog products as dicts with a similarity score."""
        q = query_vec.astype("float32").reshape(1, -1)
        k = min(k, self.index.ntotal)
        scores, idxs = self.index.search(q, k)

        results = []
        for score, i in zip(scores[0], idxs[0]):
            if i < 0:
                continue
            row = self.df.iloc[int(i)].to_dict()
            row["similarity"] = float(score)
            results.append(row)
        return results
