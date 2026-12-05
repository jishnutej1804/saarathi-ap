"""Privacy shield: redact personal identifiers BEFORE a query touches the retriever, the LLM or any log.

Citizens routinely paste Aadhaar numbers, phone numbers and card numbers into chat. None of that is
needed to answer a policy question, so it is masked at the edge and never stored.
"""
import hashlib
import re

PATTERNS = [
    ("AADHAAR", re.compile(r"\b[2-9]\d{3}[\s-]?\d{4}[\s-]?\d{4}\b")),
    ("PAN", re.compile(r"\b[A-Z]{5}\d{4}[A-Z]\b", re.I)),
    ("PHONE", re.compile(r"(?<!\d)(?:\+91[\s-]?|0)?[6-9]\d{9}(?!\d)")),
    ("EMAIL", re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.]+\b")),
    ("BANK_AC", re.compile(r"\b(?:a/?c|account)\s*(?:no\.?|number)?\s*[:#]?\s*\d{9,18}\b", re.I)),
    ("RICE_CARD", re.compile(r"\b(?:rice|ration)\s*card\s*(?:no\.?|number)?\s*[:#]?\s*[A-Z]{0,3}\d{8,12}\b", re.I)),
]


def redact(text: str) -> tuple[str, list[str]]:
    found = []
    for label, pat in PATTERNS:
        if pat.search(text):
            found.append(label)
            text = pat.sub(f"[{label}]", text)
    return text, found


def anon_id(text: str) -> str:
    """Stable, non-reversible id for analytics (no raw text kept)."""
    return hashlib.sha256(text.encode()).hexdigest()[:10]
