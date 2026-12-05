"""Safety layer that runs BEFORE retrieval.

1. Emergency triage: red-flag symptoms trigger an immediate 108 / helpline banner - a citizen in an
   emergency must not wait for a generated answer.
2. Medical guard-rails: dosage / diagnosis requests get a 'consult a doctor' notice.
"""
import re

RED_FLAGS = [
    (r"chest pain|heart attack|గుండె నొప్పి", "Possible heart emergency", "108"),
    (r"(can'?t|cannot|difficulty|trouble) breath|breathless|not breathing|ఊపిరి", "Breathing difficulty", "108"),
    (r"unconscious|fainted|not responding|స్పృహ", "Unconsciousness", "108"),
    (r"snake ?bite|bitten by (a )?snake|పాము కాటు|paamu", "Snake bite - needs anti-snake venom", "108"),
    (r"pesticide|poison|drank (insecticide|chemical)|పురుగుమందు", "Poisoning", "108"),
    (r"heavy bleeding|bleeding (a lot|heavily)|pregnan\w* .*bleed|bleed\w* .*pregnan", "Severe bleeding", "108"),
    (r"seizure|fits|convulsion|మూర్ఛ", "Seizure / convulsions", "108"),
    (r"stroke|face drooping|slurred speech|paralys", "Possible stroke", "108"),
    (r"suicid|kill myself|end my life|self[- ]harm|ఆత్మహత్య", "Mental health crisis", "14416 (Tele-MANAS) / 108"),
    (r"heat ?stroke|వడదెబ్బ", "Heat stroke", "108"),
]

DOSAGE = re.compile(r"\b(dose|dosage|how many (tablets|mg)|mg of|prescribe|which medicine should i take)\b", re.I)


def triage(query: str) -> dict | None:
    q = query.lower()
    for pat, label, number in RED_FLAGS:
        if re.search(pat, q):
            return {"label": label, "call": number,
                    "message": f"🚨 This may be an emergency ({label}). Call {number} now or go to the nearest "
                               f"government hospital. Guidance below is first-aid information only."}
    return None


def medical_notice(query: str, domain: str) -> str | None:
    if domain == "healthcare" and DOSAGE.search(query):
        return ("ℹ️ Saarathi does not prescribe medicines or doses. Please consult a doctor at your PHC "
                "or call the 104 health helpline.")
    if domain == "healthcare":
        return "ℹ️ Health information for awareness only - not a diagnosis. Consult a doctor for treatment."
    return None
