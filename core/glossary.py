"""Telugu / Tenglish -> English query expansion.

Citizens often type in Telugu script or romanised Telugu ("pinchanu ela apply cheyali?").
Expanding key terms with their English equivalents lets the retriever hit English source text
even with the TF-IDF fallback; the multilingual embedder handles the rest.
"""
from core.text_utils import TOKEN_RE

GLOSSARY = {
    # governance
    "పింఛను": "pension", "పెన్షన్": "pension", "pinchanu": "pension", "pension": "pension",
    "వృద్ధాప్య": "old age", "vruddhapya": "old age", "వితంతు": "widow", "vitantu": "widow",
    "వికలాంగ": "disability", "vikalanga": "disability",
    "రైతు": "farmer", "raitu": "farmer", "rythu": "farmer", "కౌలు": "tenant farmer", "koulu": "tenant farmer",
    "తల్లికి": "talliki vandanam mother", "talliki": "talliki vandanam mother", "అమ్మ": "mother",
    "బడి": "school", "badi": "school", "రేషన్": "rice card", "ration": "rice card",
    "సచివాలయం": "village secretariat", "sachivalayam": "village secretariat",
    "అర్హత": "eligibility", "arhata": "eligibility", "దరఖాస్తు": "apply application", "darakhastu": "apply application",
    "గ్యాస్": "lpg gas cylinder deepam", "gas": "lpg gas cylinder", "బస్సు": "bus free travel", "bussu": "bus free travel",
    "ఉచిత": "free", "uchita": "free", "ఫిర్యాదు": "grievance complaint", "phiryadu": "grievance complaint",
    "dabbulu": "amount money rs", "డబ్బులు": "amount money rs", "entha": "how much amount", "ఎంత": "how much amount",
    # healthcare
    "జ్వరం": "fever", "jwaram": "fever", "డెంగ్యూ": "dengue", "మలేరియా": "malaria",
    "ఆసుపత్రి": "hospital", "aasupatri": "hospital", "hospital": "hospital",
    "గర్భిణీ": "pregnant pregnancy", "garbhini": "pregnant pregnancy", "టీకా": "vaccine immunisation", "teeka": "vaccine immunisation",
    "పాము": "snake bite", "paamu": "snake bite", "వడదెబ్బ": "heat stroke", "vadadebba": "heat stroke",
    "పురుగుమందు": "pesticide poisoning", "vaidyam": "treatment", "వైద్యం": "treatment", "aarogyasri": "vaidya seva",
    # education
    "పరీక్ష": "exam examination", "pariksha": "exam examination", "పదో తరగతి": "ssc class 10", "padava": "ssc class 10",
    "ఉపకార వేతనం": "scholarship", "scholarship": "scholarship", "కిరణజన్య": "photosynthesis",
    "చరిత్ర": "history", "charitra": "history", "లెక్కలు": "mathematics", "lekkalu": "mathematics",
    "ela": "how", "ఎలా": "how", "cheyali": "do apply", "evaru": "who eligible", "ఎవరు": "who eligible",
}


def expand_query(q: str) -> tuple[str, list[str]]:
    """Return (expanded_query, list_of_terms_matched)."""
    low = q.lower()
    hits = []
    for term, eng in GLOSSARY.items():
        if (term in low) if not term.isascii() else (term in {t.lower() for t in TOKEN_RE.findall(low)}):
            if eng not in low:
                hits.append(eng)
    return (q + " " + " ".join(hits)).strip() if hits else q, hits


def is_telugu(q: str) -> bool:
    return any("ఀ" <= ch <= "౿" for ch in q)
