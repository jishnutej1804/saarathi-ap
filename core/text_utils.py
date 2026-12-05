"""Shared tokenisation helpers (Unicode-aware so Telugu script works)."""
import re

STOPWORDS = set("""a an the and or of to in on for is are was were be been being by with as at from that this these those
it its into than then there their them they he she his her you your yours we our us i me my what which who whom whose
how when where why can could should would will shall may might do does did done have has had not no yes if so but
about any all each per also only more most such very just get got tell please give know want need am pm""".split())
# Romanised-Telugu (Tenglish) filler words: carry no retrieval signal
STOPWORDS |= set("ela emi enti unte ekkuva rojulu cheyali naku maa ki lo ga kosam entha evaru ante kavali undi ledu "
                 "nenu meeru mee okka chala".split())


def stem(t: str) -> str:
    """Tiny English plural stemmer (weavers->weaver, policies->policy); leaves Telugu script untouched."""
    if not t.isascii() or len(t) <= 4 or t.isdigit():
        return t
    if t.endswith("ies"):
        return t[:-3] + "y"
    if t.endswith("s") and not t.endswith(("ss", "us", "is")):
        return t[:-1]
    return t

TOKEN_RE = re.compile(r"[\wఀ-౿]+", re.UNICODE)


def tokenize(text: str, keep_stop: bool = False) -> list[str]:
    toks = [t.lower() for t in TOKEN_RE.findall(text)]
    if not keep_stop:
        toks = [t for t in toks if t not in STOPWORDS and (len(t) > 1 or t.isdigit())]
    return [stem(t) for t in toks]


def sentences(text: str) -> list[str]:
    parts = re.split(r"(?<=[.!?])\s+|\n+", text)
    return [p.strip() for p in parts if len(p.strip()) > 3]


NUM_RE = re.compile(r"\d[\d,]*(?:\.\d+)?")


def numbers(text: str) -> set[str]:
    return {n.replace(",", "").rstrip(".") for n in NUM_RE.findall(text)}
