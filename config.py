"""Central configuration for Saarathi-AP. Override any value with an environment variable."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
UPLOAD_DIR = DATA_DIR / "uploads"
INDEX_DIR = ROOT / "index_store"
RULES_PATH = DATA_DIR / "scheme_rules.json"

DOMAINS = ["governance", "healthcare", "education"]
DOMAIN_LABELS = {
    "governance": "🏛️ Governance & Schemes",
    "healthcare": "🏥 Healthcare",
    "education": "🎓 Education",
}

# Retrieval
EMBED_MODEL = os.getenv("SAARATHI_EMBED_MODEL", "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")
FORCE_TFIDF = os.getenv("SAARATHI_FORCE_TFIDF", "0") == "1"   # offline / CPU-only fallback
CHUNK_SIZE = int(os.getenv("SAARATHI_CHUNK_SIZE", "600"))
CHUNK_OVERLAP = int(os.getenv("SAARATHI_CHUNK_OVERLAP", "100"))
TOP_K = int(os.getenv("SAARATHI_TOP_K", "4"))
RRF_K = 60  # reciprocal-rank-fusion constant

# Trust gates
MIN_CONFIDENCE = float(os.getenv("SAARATHI_MIN_CONFIDENCE", "0.42"))   # abstain below this
GROUNDING_SIM = float(os.getenv("SAARATHI_GROUNDING_SIM", "0.45"))     # sentence support threshold
STALE_DAYS = int(os.getenv("SAARATHI_STALE_DAYS", "540"))              # warn if source older than this

# LLM: auto | ollama | groq | extractive
LLM_PROVIDER = os.getenv("SAARATHI_LLM", "auto")
OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "qwen2.5:3b")
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
GROQ_MODEL = os.getenv("GROQ_MODEL", "llama-3.1-8b-instant")
LLM_TIMEOUT = int(os.getenv("SAARATHI_LLM_TIMEOUT", "60"))
