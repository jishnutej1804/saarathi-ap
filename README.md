# 🪔 Saarathi-AP — Evidence-Grounded Civic AI for Swarna Andhra

**INNOVISION AP 2026 · Theme: AI for Smarter Governance, Healthcare & Education**

Saarathi-AP answers citizens' questions about **welfare schemes, public healthcare and school learning** using only
trusted government documents. Every answer is **cited, sentence-verified, number-checked and trust-scored**, and
when the documents don't contain the answer, it **refuses to guess** and points to the right office.
A **Benefit Navigator** turns one household profile into a list of every scheme the family may be entitled to.

> Sample knowledge base: compiled from public GoAP / MoHFW / NCERT information for demonstration. Amounts and rules
> must be verified against official circulars before real deployment.

---

## Quick start (≈10 minutes)

```bash
# 1. Python 3.10+ recommended
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# 2. (Optional, recommended) free local LLM — data never leaves the laptop
#    Install Ollama from https://ollama.com, then:
ollama pull qwen2.5:3b               # ~2 GB, runs on 8 GB RAM CPU
#    OR use a free Groq API key instead:
#    export GROQ_API_KEY=...         (Windows: set GROQ_API_KEY=...)

# 3. Build the index (downloads the 470 MB multilingual embedding model once)
python scripts/build_index.py

# 4. Launch
streamlit run app.py
```

**No internet / weak laptop?** It still works: `SAARATHI_FORCE_TFIDF=1 SAARATHI_LLM=extractive streamlit run app.py`
uses TF-IDF embeddings and the extractive (zero-hallucination) answer engine — no model downloads at all.

```bash
pytest -q                            # 28 unit tests (offline config, ~1 s)
python eval/evaluate.py              # retrieval + answer metrics -> eval/results.json (shown in the app)
python scripts/make_demo_pdf.py      # sample circular PDF for the live-upload demo
```

---

## Folder structure

```
saarathi_ap/
├── app.py                      # Streamlit UI: Ask · Benefit Navigator · Study Mode · Knowledge Base · Trust Dashboard
├── config.py                   # all tunables (models, thresholds, LLM provider) via env vars
├── requirements.txt
├── .streamlit/config.toml      # theme
├── core/
│   ├── ingest.py               # PDF/TXT loading, metadata header, section-aware chunking, PDF reflow
│   ├── embeddings.py           # multilingual Sentence-Transformer, TF-IDF fallback
│   ├── vectorstore.py          # FAISS dense + BM25 sparse, Reciprocal Rank Fusion, confidence, persistence
│   ├── glossary.py             # Telugu / Tenglish → English query expansion
│   ├── privacy.py              # Aadhaar/phone/PAN/email/bank/card redaction before processing
│   ├── safety.py               # emergency triage (108 / 14416), medical guard-rails
│   ├── llm.py                  # Ollama (local) · Groq (API) · Extractive (offline) behind one interface
│   ├── verify.py               # sentence grounding + numeric fidelity + citation validity
│   ├── eligibility.py          # rule engine for the Benefit Navigator (each rule cites its clause)
│   ├── rag.py                  # the guarded pipeline + quiz generator
│   └── text_utils.py           # Unicode tokeniser, stemming, sentence/number helpers
├── data/
│   ├── governance/  (5 docs)   # NTR Bharosa, Talliki Vandanam, Annadata Sukhibhava, Deepam-2/Stree Shakti, six-step & services
│   ├── healthcare/  (5 docs)   # Vaidya Seva, dengue/malaria, maternal-child, heat/snake/pesticide first aid, hospital rights
│   ├── education/   (5 docs)   # SSC guide, photosynthesis, quadratic equations, AP history/geography, scholarships
│   └── scheme_rules.json       # 10 schemes + six-step validation as machine-readable rules
├── eval/
│   ├── golden_set.json         # 33 answerable (incl. Tenglish) + 7 out-of-scope questions
│   └── evaluate.py
├── scripts/
│   ├── build_index.py
│   └── make_demo_pdf.py
└── tests/test_core.py
```

### Adding your own documents
Upload PDF/TXT in the **Knowledge Base** tab, or drop files into `data/<domain>/` and rebuild. An optional header
gives better citations and freshness warnings:

```
Title: ...
Domain: governance | healthcare | education
Department: ...
Source: ...
Effective-Date: YYYY-MM-DD
---
## Section heading
Body text...
```

---

## How a question flows

```
Citizen query (EN / తెలుగు / Tenglish)
  │
  ├─1 Privacy shield ── mask Aadhaar, phone, PAN, bank/card nos. (nothing stored)
  ├─2 Emergency triage ─ snake bite / poisoning / chest pain → 🚨 108 banner first
  ├─3 Telugu expansion ─ "pinchanu" → pension, "jwaram" → fever
  ├─4 Domain router ─── picks the domain whose evidence answers most confidently
  ├─5 Hybrid retrieval ─ FAISS (meaning) + BM25 (exact terms like SADAREM, CCRC) → RRF fusion
  ├─6 Confidence gate ─ below threshold → ABSTAIN + correct office/helpline (no guessing)
  ├─7 Generation ────── LLM restricted to numbered context, must cite [n]; extractive fallback
  ├─8 Verifier ──────── each sentence matched to evidence; every number must exist in source;
  │                      unsupported sentences removed (strict mode)
  └─9 Output ────────── answer + trust score + clickable sources + stale-document warnings
```

---

## Evaluation (measured on the included golden set)

Offline configuration (TF-IDF + extractive, no GPU, no LLM, no internet):

| Retriever | Hit@1 | Hit@3 | MRR |
|---|---|---|---|
| Dense only | 0.909 | 1.000 | 0.955 |
| BM25 only | 0.939 | 1.000 | 0.970 |
| Hybrid (RRF), no glossary | 0.879 | 0.939 | 0.919 |
| **Hybrid + Telugu glossary** | **0.939** | **1.000** | **0.970** |

| Answer metric | Result |
|---|---|
| Key-fact recall | 91% |
| Grounded sentences | 100% |
| Numeric fidelity (no invented amounts) | 100% |
| Domain auto-routing | 94% |
| Out-of-scope abstention | 100% |
| False abstention | 0% |
| Latency p50 / p95 | ~10 / 11 ms |

Re-run with the Sentence-Transformer and an LLM to get your own numbers; the app's Trust Dashboard shows the
latest `eval/results.json`. **Honest caveat:** thresholds were tuned on this same 40-question set, so treat these as
development scores. Before the finals, write 30+ fresh questions as a held-out test set (see the demo script).

---

## LLM options

| Provider | Cost | Privacy | Setup |
|---|---|---|---|
| Ollama `qwen2.5:3b` / `llama3.2:3b` | Free | Fully local | `ollama pull qwen2.5:3b` |
| Groq `llama-3.1-8b-instant` | Free tier | Query + context sent to API (PII already masked) | `GROQ_API_KEY` |
| Extractive | Free | Fully local | none — always available, cannot hallucinate |

Select in the sidebar or with `SAARATHI_LLM=auto|ollama|groq|extractive`. If the LLM fails mid-demo, the engine falls
back to extractive automatically.

## Known limitations
- Extractive mode can't do reasoning (e.g. "which grade is 85 marks?" → needs an LLM).
- Telugu answers need an LLM; the verifier is lenient for Telugu output (cross-lingual check is future work).
- Eligibility results are indicative; final decisions rest with field verification.
