"""Embedding backends.

Primary: Sentence-Transformers multilingual MiniLM (understands English + Telugu, runs on CPU).
Fallback: TF-IDF (word + char n-grams) so the system still works fully offline / on low-end laptops.
Each backend exposes a calibration range used to turn cosine similarity into a 0-1 confidence.
"""
from __future__ import annotations

import numpy as np

import config


class TfidfEmbedder:
    name = "tfidf-fallback"
    calib = (0.03, 0.35)   # cosine range mapped to confidence 0..1

    def __init__(self):
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.pipeline import FeatureUnion
        self.vec = FeatureUnion([
            ("word", TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=1)),
            ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True, min_df=1)),
        ])
        self.fitted = False

    def fit(self, texts: list[str]):
        self.vec.fit(texts)
        self.fitted = True
        return self

    def encode(self, texts: list[str]) -> np.ndarray:
        m = self.vec.transform(texts).toarray().astype("float32")
        n = np.linalg.norm(m, axis=1, keepdims=True)
        return m / np.maximum(n, 1e-9)


class STEmbedder:
    calib = (0.15, 0.65)

    def __init__(self, model_name: str):
        from sentence_transformers import SentenceTransformer
        self.model = SentenceTransformer(model_name)
        self.name = model_name.split("/")[-1]
        self.fitted = True

    def fit(self, texts):  # dense models need no fitting
        return self

    def encode(self, texts: list[str]) -> np.ndarray:
        return np.asarray(self.model.encode(texts, normalize_embeddings=True, batch_size=32,
                                            show_progress_bar=False), dtype="float32")


def get_embedder():
    if not config.FORCE_TFIDF:
        try:
            return STEmbedder(config.EMBED_MODEL)
        except Exception as e:  # model missing / offline
            print(f"[saarathi] Sentence-Transformers unavailable ({e.__class__.__name__}); using TF-IDF fallback")
    return TfidfEmbedder()
