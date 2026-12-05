"""Saarathi engine: the guarded RAG pipeline.

query -> privacy shield -> emergency triage -> Telugu expansion -> domain router -> hybrid retrieval
      -> confidence gate (abstain if weak) -> grounded generation -> sentence/number verifier
      -> trust score + citations + freshness warnings
"""
from __future__ import annotations

import re
import shutil
import time
from datetime import date
from pathlib import Path

import config
from core import privacy, safety
from core.embeddings import get_embedder
from core.glossary import expand_query, is_telugu
from core.ingest import chunk_document, load_corpus
from core.llm import SYSTEM_PROMPT, ExtractiveLLM, build_prompt, get_llm
from core.text_utils import sentences, tokenize
from core.vectorstore import HybridIndex
from core.verify import strip_unsupported, verify

FALLBACK_CONTACT = {
    "governance": "your Village/Ward Secretariat, or send 'Hi' to Mana Mitra WhatsApp 95523 00009",
    "healthcare": "the 104 health helpline or your nearest PHC (108 for emergencies)",
    "education": "your school headmaster / Mandal Education Officer",
}


class SaarathiEngine:
    def __init__(self, provider: str = config.LLM_PROVIDER, rebuild: bool = False):
        self.embedder = get_embedder()
        self.llm = get_llm(provider)
        self.index = None
        if not rebuild:
            try:
                self.index = HybridIndex.load(self.embedder)
            except Exception:
                self.index = None
        if self.index is None:
            self.rebuild()

    # ---------------- knowledge base ----------------
    def rebuild(self):
        self.index = HybridIndex(self.embedder).build(load_corpus())
        try:
            self.index.save()
        except Exception as e:  # read-only deploys still work in memory
            print(f"[saarathi] could not persist index: {e}")
        return len(self.index.chunks)

    def add_document(self, src_path: Path, domain: str) -> int:
        """Copy an uploaded PDF/TXT into the trusted store and re-index. Returns chunks added."""
        dest_dir = config.UPLOAD_DIR / domain
        dest_dir.mkdir(parents=True, exist_ok=True)
        dest = dest_dir / Path(src_path).name
        shutil.copy(src_path, dest)
        n = len(chunk_document(dest, domain))
        self.rebuild()
        return n

    def documents(self) -> list[dict]:
        docs = {}
        for c in self.index.chunks:
            d = docs.setdefault(c.doc, {"doc": c.doc, "title": c.title, "domain": c.domain, "chunks": 0,
                                        "effective_date": c.effective_date, "source": c.source,
                                        "department": c.department})
            d["chunks"] += 1
        return sorted(docs.values(), key=lambda d: (d["domain"], d["title"]))

    # ---------------- helpers ----------------
    def route(self, query: str) -> str:
        """Pick the domain whose own evidence answers the query most confidently."""
        qt = tokenize(query)
        conf = {d: self.index.confidence(qt, self.index.search(query, k=config.TOP_K, domain=d))
                for d in config.DOMAINS}
        return max(conf, key=conf.get)

    @staticmethod
    def _stale(hits) -> list[str]:
        warn = []
        for h in hits:
            ed = h["chunk"].effective_date
            try:
                age = (date.today() - date.fromisoformat(ed)).days
            except Exception:
                continue
            if age > config.STALE_DAYS and h["chunk"].title not in warn:
                warn.append(h["chunk"].title)
        return warn

    def _encoder(self):
        return lambda texts: self.index.encode(texts)

    # ---------------- main entry ----------------
    def ask(self, query: str, domain: str = "auto", style: str = "standard",
            telugu: bool | None = None, strict: bool = True, k: int = config.TOP_K) -> dict:
        t0 = time.perf_counter()
        clean, pii = privacy.redact(query)
        emergency = safety.triage(clean)
        expanded, gloss = expand_query(clean)
        dom = self.route(expanded) if domain in (None, "auto") else domain
        telugu = is_telugu(query) if telugu is None else telugu

        hits = self.index.search(expanded, k=k, domain=dom)
        conf = self.index.confidence(tokenize(expanded), hits)
        # Unknown proper nouns (Brazil, Singapore, a film name...) signal an out-of-scope question
        words = re.findall(r"\b[A-Z][a-z]{2,}\b", clean)[1:]  # skip the sentence-initial word
        unknown = [w for w in words if tokenize(w) and tokenize(w)[0] not in self.index.bm25.idf]
        if unknown:
            conf = round(conf * 0.75, 3)
        res = {"query": clean, "pii_redacted": pii, "emergency": emergency, "glossary": gloss,
               "domain": dom, "confidence": conf, "hits": hits, "llm": self.llm.label,
               "notice": safety.medical_notice(clean, dom), "stale": self._stale(hits),
               "abstained": False, "verification": None}

        answer = None
        if conf < config.MIN_CONFIDENCE:
            answer = "INSUFFICIENT_CONTEXT"
        elif isinstance(self.llm, ExtractiveLLM):
            answer = self.llm.answer(expanded, hits, max_sents=5 if style == "steps" else 3,
                                     idf=self.index.bm25.idf)
        else:
            try:
                answer = self.llm.chat(SYSTEM_PROMPT, build_prompt(clean, hits, style, telugu))
            except Exception as e:  # LLM down -> degrade gracefully, never fail the citizen
                res["llm"] = f"{self.llm.label} unavailable ({e.__class__.__name__}) → extractive"
                answer = ExtractiveLLM().answer(expanded, hits, idf=self.index.bm25.idf)

        if "INSUFFICIENT_CONTEXT" in answer:
            res.update(abstained=True, trust=0, answer=(
                f"I could not find a reliable answer to this in the trusted {dom} documents, so I will not guess. "
                f"Please contact {FALLBACK_CONTACT[dom]}."))
            res["hits"] = hits if conf >= config.MIN_CONFIDENCE * 0.5 else []
        else:
            rep = verify(answer, hits, encoder=None if telugu else self._encoder())
            if strict and not telugu and rep["score"] < 1.0 and rep["sentences"]:
                kept = strip_unsupported(answer, rep)
                if kept:
                    res["removed"] = [o for o in rep["sentences"] if not o["supported"]]
                    answer = kept
                    rep = verify(answer, hits, encoder=self._encoder())
            res["verification"] = rep
            grounding = rep["score"] if not telugu else 1.0
            res["trust"] = round(100 * (0.4 * conf + 0.6 * grounding))
            res["answer"] = answer
        res["cited"] = sorted({int(n) for n in re.findall(r"\[(\d+)\]", res["answer"])})
        res["latency_ms"] = round((time.perf_counter() - t0) * 1000)
        return res

    # ---------------- study mode ----------------
    def quiz(self, topic: str, n: int = 3) -> list[dict]:
        """Generate MCQs grounded in retrieved study material. LLM if available, else cloze questions."""
        hits = self.index.search(expand_query(topic)[0], k=3, domain="education")
        if not hits:
            return []
        if not isinstance(self.llm, ExtractiveLLM):
            import json
            prompt = (build_prompt(topic, hits) + f"\n\nCreate {n} multiple-choice questions ONLY from the context. "
                      'Return JSON list: [{"q":..., "options":[4 strings], "answer":index, "explain":..., "cite":n}]')
            try:
                raw = self.llm.chat(SYSTEM_PROMPT, prompt, temperature=0.3)
                return json.loads(raw[raw.find("["): raw.rfind("]") + 1])[:n]
            except Exception:
                pass
        return cloze_quiz(hits, n)


def cloze_quiz(hits: list[dict], n: int = 3) -> list[dict]:
    """LLM-free fallback: blank out a key term in a factual evidence sentence; distractors from same corpus."""
    import random
    rng = random.Random(42)
    pool_terms, cands = [], []
    for i, h in enumerate(hits, 1):
        for s in sentences(h["chunk"].text):
            toks = [t for t in re.findall(r"[A-Za-z][A-Za-z\-]{4,}", s)]
            pool_terms += toks
            if 8 <= len(s.split()) <= 35 and toks:
                cands.append((i, s, toks))
    qs = []
    rng.shuffle(cands)
    for cite, s, toks in cands:
        key = max(toks, key=len)
        uniq = {t.lower(): t for t in pool_terms if t.lower() != key.lower() and abs(len(t) - len(key)) < 5}
        distract = sorted(uniq.values())
        if len(distract) < 3:
            continue
        opts = rng.sample(distract, 3) + [key]
        rng.shuffle(opts)
        qs.append({"q": re.sub(rf"\b{re.escape(key)}\b", "_____", s, count=1), "options": opts,
                   "answer": opts.index(key), "explain": s, "cite": cite})
        if len(qs) == n:
            break
    return qs
