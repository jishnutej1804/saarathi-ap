"""Pre-build the vector index (also downloads the embedding model on first run).
Run:  python scripts/build_index.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from core.rag import SaarathiEngine  # noqa: E402

if __name__ == "__main__":
    e = SaarathiEngine(rebuild=True)
    docs = e.documents()
    print(f"Indexed {len(e.index.chunks)} chunks from {len(docs)} documents using {e.embedder.name}")
    for d in docs:
        print(f"  [{d['domain']:10}] {d['title']}  ({d['chunks']} chunks)")
    print(f"Answer engine: {e.llm.label}")
