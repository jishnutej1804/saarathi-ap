"""Post-generation grounding verifier (the anti-hallucination layer).

Every sentence of the answer is checked against the retrieved evidence:
  * semantic/lexical support - the sentence must be close to some evidence sentence, and
  * numeric fidelity - every number in the sentence (amounts, ages, percentages, phone numbers)
    must literally appear in the evidence. A wrong rupee amount is the most harmful hallucination
    a welfare assistant can make, so this check is strict.
Unsupported sentences are flagged (or removed in strict mode) and a grounding score is reported.
"""
from __future__ import annotations

import re

import numpy as np

import config
from core.text_utils import numbers, sentences, tokenize

CITE_RE = re.compile(r"\[(\d+)\]")


def verify(answer: str, hits: list[dict], encoder=None) -> dict:
    evidence_text = "\n".join(h["chunk"].text for h in hits)
    ev_sents = sentences(evidence_text)
    ev_nums = numbers(evidence_text)
    ans_sents = [s for s in sentences(answer) if not s.lower().startswith(("sources", "source:"))]
    if not ans_sents or not ev_sents:
        return {"score": 0.0, "sentences": [], "bad_citations": []}

    sims = None
    if encoder is not None:
        try:
            a = encoder([CITE_RE.sub("", s) for s in ans_sents])
            e = encoder(ev_sents)
            sims = a @ e.T
        except Exception:
            sims = None

    ev_tok = [set(tokenize(s)) for s in ev_sents]
    out = []
    for i, s in enumerate(ans_sents):
        clean = CITE_RE.sub("", s)
        toks = set(tokenize(clean))
        lex = max((len(toks & et) / max(len(toks), 1) for et in ev_tok), default=0.0)
        sem = float(np.max(sims[i])) if sims is not None else 0.0
        missing_nums = sorted(n for n in numbers(clean) if n not in ev_nums)
        supported = (lex >= 0.6 or sem >= config.GROUNDING_SIM) and not missing_nums
        out.append({"sentence": s, "supported": supported, "lexical": round(lex, 2),
                    "semantic": round(sem, 2), "missing_numbers": missing_nums})

    bad = sorted({int(n) for n in CITE_RE.findall(answer) if not 1 <= int(n) <= len(hits)})
    score = sum(o["supported"] for o in out) / len(out)
    return {"score": round(score, 3), "sentences": out, "bad_citations": bad}


def strip_unsupported(answer: str, report: dict) -> str:
    keep = [o["sentence"] for o in report["sentences"] if o["supported"]]
    return " ".join(keep)
