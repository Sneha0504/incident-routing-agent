"""Embed each historical incident's intake code-string and index with FAISS.

For a new ticket we retrieve the top-K most similar past incidents and look at
the groups that finally resolved them. We use cosine similarity (normalize the
vectors and use an inner-product index).
"""

import faiss
import pandas as pd
from sentence_transformers import SentenceTransformer

from . import config, features

_model = None


def get_model():
    global _model
    if _model is None:
        _model = SentenceTransformer(config.EMBED_MODEL)
    return _model


def _embed(texts):
    model = get_model()
    vecs = model.encode(list(texts), show_progress_bar=False,
                        convert_to_numpy=True, normalize_embeddings=True)
    return vecs.astype("float32")


def build_index(history, name="history"):
    """Build and save the FAISS index over the given incidents."""
    texts = features.make_text_series(history)
    vecs = _embed(texts)

    index = faiss.IndexFlatIP(vecs.shape[1])   # inner product on normalized = cosine
    index.add(vecs)

    faiss.write_index(index, str(config.INDEX_DIR / f"{name}.faiss"))
    # Keep the parallel metadata we need to answer retrieval queries.
    meta = history[["number", config.TARGET, "category", "priority"]].reset_index(drop=True)
    meta.to_parquet(config.INDEX_DIR / f"{name}_meta.parquet")
    print(f"indexed {len(history):,} incidents into '{name}', dim {vecs.shape[1]}")
    return index


class Retriever:
    def __init__(self, name="history"):
        self.index = faiss.read_index(str(config.INDEX_DIR / f"{name}.faiss"))
        self.meta = pd.read_parquet(config.INDEX_DIR / f"{name}_meta.parquet")

    def _neighbors_from(self, sims, idx):
        neighbors = []
        for score, i in zip(sims, idx):
            m = self.meta.iloc[int(i)]
            neighbors.append({
                "number": m["number"],
                "group": m[config.TARGET],
                "category": m["category"],
                "similarity": float(score),
            })
        return neighbors

    def query(self, row, k=config.TOP_K):
        text = features.make_text(row)
        vec = _embed([text])
        sims, idx = self.index.search(vec, k)
        return self._neighbors_from(sims[0], idx[0])

    def query_batch(self, df, k=config.TOP_K):
        """Retrieve neighbors for many rows at once (fast: one encode call)."""
        texts = features.make_text_series(df)
        vecs = _embed(texts)
        sims, idx = self.index.search(vecs, k)
        return [self._neighbors_from(sims[r], idx[r]) for r in range(len(df))]


def majority_group(neighbors):
    """Most common final group among neighbors + its share (used as confidence)."""
    if not neighbors:
        return None, 0.0
    counts = {}
    for n in neighbors:
        counts[n["group"]] = counts.get(n["group"], 0) + 1
    best = max(counts, key=counts.get)
    share = counts[best] / len(neighbors)
    return best, share
