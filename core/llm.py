"""LLM providers behind one interface.

  * ollama     - fully local & free (e.g. `ollama pull qwen2.5:3b`), data never leaves the machine
  * groq       - free-tier hosted API, fast; set GROQ_API_KEY
  * extractive - zero-LLM mode: selects and cites the best evidence sentences. Cannot hallucinate,
                 runs on any laptop, and keeps the demo alive with no internet.
`auto` picks Ollama if it is running, else Groq if a key exists, else extractive.
"""
from __future__ import annotations

import json
import re
import urllib.request

import config
from core.text_utils import sentences, tokenize

SYSTEM_PROMPT = """You are Saarathi, a trusted public-service assistant for the Government of Andhra Pradesh.
Rules:
1. Answer ONLY using the numbered CONTEXT passages. Never use outside knowledge.
2. Cite the passage number after every fact, like [1] or [2].
3. Copy amounts, ages, percentages and phone numbers exactly as written in the context.
4. If the context does not contain the answer, reply exactly: INSUFFICIENT_CONTEXT
5. Use short, simple sentences a citizen with basic schooling can follow. Use steps for procedures.
6. Never diagnose disease or prescribe medicine doses."""

STYLE = {
    "standard": "Answer in 3-6 sentences.",
    "simple": "Explain like you are talking to a 12-year-old student, using one everyday example.",
    "steps": "Answer as a numbered step-by-step checklist.",
}


def build_prompt(query: str, hits: list[dict], style: str = "standard", telugu: bool = False) -> str:
    ctx = "\n\n".join(f"[{i}] ({h['chunk'].title} > {h['chunk'].section})\n{h['chunk'].text}"
                      for i, h in enumerate(hits, 1))
    lang = "Reply in Telugu (keep scheme names and numbers as in the context)." if telugu else "Reply in English."
    return f"CONTEXT:\n{ctx}\n\nQUESTION: {query}\n\n{STYLE.get(style, STYLE['standard'])} {lang}"


def _post(url: str, payload: dict, headers: dict) -> dict:
    req = urllib.request.Request(url, data=json.dumps(payload).encode(), headers=headers, method="POST")
    with urllib.request.urlopen(req, timeout=config.LLM_TIMEOUT) as r:
        return json.loads(r.read().decode())


class OllamaLLM:
    name = "ollama"

    def __init__(self, model=config.OLLAMA_MODEL):
        self.model = model
        self.label = f"Ollama · {model} (local)"

    @staticmethod
    def available() -> bool:
        try:
            urllib.request.urlopen(f"{config.OLLAMA_URL}/api/tags", timeout=2)
            return True
        except Exception:
            return False

    def chat(self, system: str, user: str, temperature: float = 0.1) -> str:
        d = _post(f"{config.OLLAMA_URL}/api/chat",
                  {"model": self.model, "stream": False, "options": {"temperature": temperature},
                   "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]},
                  {"Content-Type": "application/json"})
        return d["message"]["content"].strip()


class GroqLLM:
    name = "groq"

    def __init__(self, model=config.GROQ_MODEL):
        self.model = model
        self.label = f"Groq · {model} (API)"

    def chat(self, system: str, user: str, temperature: float = 0.1) -> str:
        d = _post("https://api.groq.com/openai/v1/chat/completions",
                  {"model": self.model, "temperature": temperature,
                   "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]},
                  {"Content-Type": "application/json", "Authorization": f"Bearer {config.GROQ_API_KEY}"})
        return d["choices"][0]["message"]["content"].strip()


class ExtractiveLLM:
    """Deterministic evidence selector. Picks query-relevant sentences and cites them."""
    name = "extractive"
    label = "Extractive (no LLM, offline)"

    def answer(self, query: str, hits: list[dict], max_sents: int = 3, idf: dict | None = None) -> str:
        idf = idf or {}
        w = lambda ts: sum(idf.get(t, 1.0) for t in ts)  # rare, specific words count more
        q = set(tokenize(query))
        wants_num = bool(re.search(r"how much|amount|rs\b|rupees|money|how many|age|percent|number|helpline|call",
                                   query.lower()))
        wants_phone = bool(re.search(r"number|helpline|call|contact|phone|whatsapp|toll", query.lower()))
        cands = []
        for rank, h in enumerate(hits):
            head = set(tokenize(h["chunk"].section))
            for pos, s in enumerate(sentences(h["chunk"].text)):
                st = set(tokenize(s))
                if not st or s[0].islower():  # skip empty lines and overlap fragments ("...certificate showing")
                    continue
                score = (w(q & st) + 0.4 * w((q & head) - st)) / (len(st) ** 0.2) - 0.25 * rank - 0.02 * pos
                if wants_num and re.search(r"rs\s?[\d,]+|\d+\s?(percent|years|lakh|month)|\d{3}", s.lower()):
                    score += 2.0
                elif wants_num and re.search(r"\d", s):
                    score += 0.4
                if wants_phone and re.search(r"\b1\d{2}\b|\b\d{5}\s?\d{5}\b|1-800|\b14416\b", s):
                    score += 3.0
                cands.append((score, rank, pos, s))
        cands.sort(key=lambda x: -x[0])
        chosen, seen = [], set()
        for score, rank, pos, s in cands:
            key = s.lower()[:60]
            if key in seen or score <= 0:
                continue
            seen.add(key)
            chosen.append((rank, pos, s))
            if len(chosen) == max_sents:
                break
        if not chosen:
            return "INSUFFICIENT_CONTEXT"
        chosen.sort()
        return " ".join(f"{s.rstrip('.')}. [{rank + 1}]" for rank, _, s in chosen)


def get_llm(provider: str = config.LLM_PROVIDER):
    if provider == "ollama" or (provider == "auto" and OllamaLLM.available()):
        return OllamaLLM()
    if provider == "groq" or (provider == "auto" and config.GROQ_API_KEY):
        return GroqLLM()
    return ExtractiveLLM()
