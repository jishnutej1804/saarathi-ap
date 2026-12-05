"""Run:  pytest -q        (uses the offline TF-IDF + extractive configuration, so no downloads needed)"""
import os
import sys
from pathlib import Path

os.environ.setdefault("SAARATHI_FORCE_TFIDF", "1")
os.environ.setdefault("SAARATHI_LLM", "extractive")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pytest  # noqa: E402

import config  # noqa: E402
from core import privacy, safety  # noqa: E402
from core.eligibility import assess, summary  # noqa: E402
from core.glossary import expand_query  # noqa: E402
from core.ingest import chunk_document, parse_header  # noqa: E402
from core.rag import SaarathiEngine  # noqa: E402
from core.verify import verify  # noqa: E402


@pytest.fixture(scope="module")
def engine():
    return SaarathiEngine(provider="extractive", rebuild=True)


# ---------------- privacy ----------------
def test_redacts_aadhaar_phone_email_pan():
    txt, found = privacy.redact("Aadhaar 2345 6789 0123, call 9876543210, mail a.b@x.com, PAN ABCDE1234F")
    assert "2345" not in txt and "9876543210" not in txt and "a.b@x.com" not in txt and "ABCDE1234F" not in txt
    assert {"AADHAAR", "PHONE", "EMAIL", "PAN"} <= set(found)


def test_does_not_redact_amounts():
    txt, found = privacy.redact("Pension is Rs 4,000 per month and Rs 15,000 per year")
    assert found == [] and "4,000" in txt


# ---------------- safety ----------------
@pytest.mark.parametrize("q", ["my father was bitten by a snake", "he drank pesticide",
                               "chest pain and sweating", "I want to end my life"])
def test_emergency_triage(q):
    assert safety.triage(q) is not None


def test_no_false_emergency():
    assert safety.triage("how much is the old age pension") is None


def test_dosage_notice():
    assert "does not prescribe" in safety.medical_notice("what dose of paracetamol", "healthcare")


# ---------------- ingestion ----------------
def test_header_and_sections():
    p = config.DATA_DIR / "governance" / "ntr_bharosa_pensions.txt"
    meta, _ = parse_header(p.read_text())
    assert meta["domain"] == "governance" and meta["effective-date"] == "2024-07-01"
    chunks = chunk_document(p)
    assert {"Pension amounts", "Eligibility"} <= {c.section for c in chunks}
    assert all(c.doc == p.name and c.text for c in chunks)


def test_telugu_expansion():
    q, hits = expand_query("పింఛను ఎలా?")
    assert "pension" in q and hits
    assert "pension" in expand_query("pinchanu ela apply cheyali")[0]


# ---------------- retrieval + answering ----------------
@pytest.mark.parametrize("q,doc", [
    ("disability pension amount", "ntr_bharosa_pensions.txt"),
    ("free bus travel for women", "deepam2_stree_shakti.txt"),
    ("dengue painkillers", "fever_dengue_malaria.txt"),
    ("nature of roots discriminant", "math_quadratic_equations.txt"),
])
def test_retrieval_top3(engine, q, doc):
    assert doc in [h["chunk"].doc for h in engine.index.search(q, k=3)]


def test_answer_is_cited_and_grounded(engine):
    r = engine.ask("How much is the disability pension?")
    assert not r["abstained"] and "6,000" in r["answer"] and r["cited"]
    assert r["verification"]["score"] == 1.0 and r["trust"] >= 60


def test_routing(engine):
    assert engine.ask("What vaccines are given at birth?")["domain"] == "healthcare"
    assert engine.ask("When was Andhra State formed?")["domain"] == "education"


@pytest.mark.parametrize("q", ["Who won the cricket world cup in 2023?", "What is the capital of Brazil?",
                               "How to cook biryani?"])
def test_abstains_out_of_scope(engine, q):
    r = engine.ask(q)
    assert r["abstained"] and r["trust"] == 0


def test_pii_never_reaches_answer(engine):
    r = engine.ask("My Aadhaar is 2345 6789 0123. How much is old age pension?")
    assert "AADHAAR" in r["pii_redacted"] and "2345 6789 0123" not in r["query"]


# ---------------- verifier ----------------
def test_verifier_catches_wrong_number(engine):
    hits = engine.index.search("old age pension amount", k=3)
    good = verify("Old age pension for persons aged 60 years and above: Rs 4,000 per month. [1]", hits)
    bad = verify("Old age pension for persons aged 60 years and above: Rs 5,000 per month. [1]", hits)
    assert good["score"] == 1.0
    assert bad["score"] == 0.0 and bad["sentences"][0]["missing_numbers"] == ["5000"]


def test_verifier_flags_bad_citation(engine):
    hits = engine.index.search("old age pension", k=2)
    assert verify("Pension is paid monthly. [7]", hits)["bad_citations"] == [7]


# ---------------- eligibility ----------------
BASE = dict(age=62, gender="female", area="rural", monthly_household_income=8000, occupation="other",
            wet_land_acres=0, dry_land_acres=2, monthly_electricity_units=120, is_widow=True, disability_percent=0,
            children_in_school=2, category="BC", has_rice_card=True, has_lpg_connection=True,
            owns_four_wheeler=False, govt_employee_in_family=False, income_tax_payee_in_family=False,
            student_in_class8=False, post_matric_student=False)


def _status(res, sid):
    return next(r for r in res if r["id"] == sid)["status"]


def test_eligibility_widow_household():
    res = assess(BASE)
    assert _status(res, "ntr_old_age") == "eligible"
    assert _status(res, "talliki_vandanam") == "eligible"
    assert next(r for r in res if r["id"] == "talliki_vandanam")["benefit_annual"] == 30000
    assert _status(res, "ntr_disability") == "not_eligible"
    assert summary(res)["annual_value"] > 0


def test_six_step_excludes_taxpayer():
    res = assess({**BASE, "income_tax_payee_in_family": True})
    assert _status(res, "ntr_old_age") == "not_eligible"


def test_missing_field_needs_info():
    p = dict(BASE); p.pop("monthly_electricity_units")
    assert _status(assess(p), "ntr_old_age") == "needs_info"


def test_every_rule_cites_existing_document():
    for r in assess(BASE):
        assert list(config.DATA_DIR.rglob(r["source"])), r["source"]


# ---------------- study mode ----------------
def test_quiz_fallback(engine):
    qs = engine.quiz("photosynthesis")
    assert qs and all(0 <= q["answer"] < len(q["options"]) and "_____" in q["q"] for q in qs)


def test_pdf_reflow_keeps_headings_and_joins_wraps():
    from core.ingest import reflow
    out = reflow("## Timings\nSchools run from 7:30\nam to 11:30 am.\n## Water\nRing the bell.")
    assert out.splitlines() == ["## Timings", "Schools run from 7:30 am to 11:30 am.", "## Water", "Ring the bell."]


def test_only_one_pension_counted():
    res = assess(BASE)  # 62-year-old widow qualifies for both old-age and widow pension
    statuses = {_status(res, "ntr_old_age"), _status(res, "ntr_widow")}
    assert statuses == {"eligible", "alternative"}
    assert summary(res)["annual_value"] == 48000 + 30000 + 2500
