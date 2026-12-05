"""Hybrid retrieval index: dense vectors (FAISS, numpy fallback) + BM25, fused with Reciprocal Rank Fusion.

Why hybrid? Government text is full of exact tokens (scheme names, 'SADAREM', 'Rs 4,000', 'CCRC')
that dense models blur, while citizens ask in loose paraphrase. BM25 catches the former, dense the latter.
"""
from __future__ import annotations

import math
import pickle
from collections import Counter
from pathlib import Path

import numpy as np

import config
from core.ingest import Chunk
from core.text_utils import tokenize

try:
    import faiss  # type: ignore
except Exception:  # pragma: no cover
    faiss = None


class BM25:
    def __init__(self, docs: list[list[str]], k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.docs = docs
        self.N = len(docs)
        self.avgdl = sum(map(len, docs)) / max(self.N, 1)
        self.tf = [Counter(d) for d in docs]
        df = Counter(t for d in docs for t in set(d))
        self.idf = {t: math.log(1 + (self.N - n + 0.5) / (n + 0.5)) for t, n in df.items()}

    def scores(self, q: list[str]) -> np.ndarray:
        out = np.zeros(self.N, dtype="float32")
        for i, (tf, d) in enumerate(zip(self.tf, self.docs)):
            dl = len(d)
            s = 0.0
            for t in q:
                if t in tf:
                    f = tf[t]
                    s += self.idf[t] * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * dl / self.avgdl))
            out[i] = s
        return out


class HybridIndex:
    def __init__(self, embedder):
        self.embedder = embedder
        self.chunks: list[Chunk] = []
        self.matrix: np.ndarray | None = None
        self.faiss_index = None
        self.bm25: BM25 | None = None

    # ---------- build ----------
    def _doc_text(self, c: Chunk) -> str:
        return f"{c.title}. {c.section}. {c.text}"

    def build(self, chunks: list[Chunk]):
        self.chunks = chunks
        texts = [self._doc_text(c) for c in chunks]
        self.embedder.fit(texts)
        self.matrix = self.embedder.encode(texts)
        self.bm25 = BM25([tokenize(t) for t in texts])
        if faiss is not None:
            self.faiss_index = faiss.IndexFlatIP(self.matrix.shape[1])
            self.faiss_index.add(self.matrix)
        return self

    # ---------- search ----------
    def _dense(self, qv: np.ndarray) -> np.ndarray:
        if self.faiss_index is not None:
            sims, ids = self.faiss_index.search(qv, len(self.chunks))
            out = np.zeros(len(self.chunks), dtype="float32")
            out[ids[0]] = sims[0]
            return out
        return (self.matrix @ qv[0]).astype("float32")

    def search(self, query: str, k: int = config.TOP_K, domain: str | None = None,
               mode: str = "hybrid") -> list[dict]:
        """mode: hybrid | dense | bm25. Returns ranked dicts with chunk + scores."""
        if not self.chunks:
            return []
        qv = self.embedder.encode([query])
        dense = self._dense(qv)
        sparse = self.bm25.scores(tokenize(query))
        mask = np.array([domain in (None, "auto") or c.domain == domain for c in self.chunks])

        def ranks(scores):
            order = [i for i in np.argsort(-scores) if mask[i]]
            return {i: r for r, i in enumerate(order)}

        rd, rs = ranks(dense), ranks(sparse)
        if mode == "dense":
            fused = {i: dense[i] for i in rd}
        elif mode == "bm25":
            fused = {i: sparse[i] for i in rs}
        else:
            fused = {i: 1 / (config.RRF_K + rd[i]) + 1 / (config.RRF_K + rs[i]) for i in rd}
        top = sorted(fused, key=fused.get, reverse=True)[:k]
        bmax = float(sparse[mask].max()) if mask.any() else 0.0
        return [{"chunk": self.chunks[i], "dense": float(dense[i]),
                 "bm25": float(sparse[i] / bmax) if bmax > 0 else 0.0,
                 "score": float(fused[i])} for i in top]

    def confidence(self, query_tokens: list[str], hits: list[dict]) -> float:
        """0..1 retrieval confidence = calibrated top cosine blended with query-term coverage."""
        if not hits:
            return 0.0
        lo, hi = self.embedder.calib
        top_cos = max(h["dense"] for h in hits)
        dense_c = min(max((top_cos - lo) / (hi - lo), 0.0), 1.0)
        ctx = set(tokenize(" ".join(f"{h['chunk'].title} {h['chunk'].section} {h['chunk'].text}" for h in hits)))
        q = [t for t in set(query_tokens)]
        cover = sum(1 for t in q if t in ctx or any(c.startswith(t[:5]) for c in ctx if len(t) >= 5)) / max(len(q), 1)
        return round(0.5 * dense_c + 0.5 * cover, 3)

    def encode(self, texts: list[str]) -> np.ndarray:
        return self.embedder.encode(texts)

    # ---------- persistence ----------
    def save(self, path: Path = config.INDEX_DIR):
        path.mkdir(parents=True, exist_ok=True)
        with open(path / "index.pkl", "wb") as f:
            # TF-IDF vocab must travel with the index; dense models are reloaded by name
            emb = self.embedder if self.embedder.__class__.__name__ == "TfidfEmbedder" else None
            pickle.dump({"chunks": self.chunks, "matrix": self.matrix, "tfidf": emb,
                         "embedder_name": self.embedder.name}, f)

    @classmethod
    def load(cls, embedder, path: Path = config.INDEX_DIR):
        with open(path / "index.pkl", "rb") as f:
            d = pickle.load(f)
        if d["embedder_name"] != embedder.name:
            raise ValueError("Index built with a different embedder; rebuild required")
        idx = cls(d["tfidf"] or embedder)
        idx.chunks, idx.matrix = d["chunks"], d["matrix"]
        idx.bm25 = BM25([tokenize(idx._doc_text(c)) for c in idx.chunks])
        if faiss is not None:
            idx.faiss_index = faiss.IndexFlatIP(idx.matrix.shape[1])
            idx.faiss_index.add(idx.matrix)
        return idx
