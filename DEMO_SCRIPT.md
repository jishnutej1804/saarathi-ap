# 5-minute demo script

**Setup before going on stage:** `streamlit run app.py`, Ollama running (or extractive mode), browser zoom 110%,
`demo_upload/AP_Heatwave_Advisory_2026.pdf` ready on the desktop, Trust Dashboard pre-computed (`python eval/evaluate.py`).

| Time | Persona & action | What judges see | Line to say |
|---|---|---|---|
| 0:00 | — | Hero banner | "62 lakh pensioners, 67 lakh students, 15,000 Secretariats. The information exists — it's just locked in PDFs. Generic chatbots still call these schemes by their 2023 names." |
| 0:30 | **Lakshmamma, 62, widow, Srikakulam.** Ask tab → type *"pinchanu ela apply cheyali?"* | Telugu terms understood chip, 5 steps, cited [1] | "She typed Tenglish. Saarathi understood and cited the exact section." |
| 1:00 | Type *"My Aadhaar is 2345 6789 0123, how much is the disability pension?"* | 🔒 masked chip, ₹6,000 with source, trust badge | "The Aadhaar number never reached the model. And every rupee figure is checked against the source." |
| 1:30 | **Benefit Navigator** → keep defaults → Discover | 4+ schemes, ₹ value/year, ❔ needs-info items, clause citations | "One form → every entitlement, each decision linked to the rule it came from. This is proactive governance — the citizen doesn't need to know scheme names." |
| 2:15 | **Ravi, farmer, pesticide exposure.** Ask *"my father drank pesticide what to do"* | 🚨 108 banner before the answer, first-aid steps, medical disclaimer | "Safety runs before AI. Emergencies get 108 first." |
| 2:45 | Ask *"Who won the cricket world cup?"* | Grey "Abstained — no guess" + correct helpline | "When the documents don't know, Saarathi says so. That's 100% out-of-scope abstention on our test set." |
| 3:10 | **Divya, Class 10.** Study Mode → photosynthesis → Explain simply → Quiz me | Grounded explanation, MCQs with source | "Questions are generated from the syllabus text itself, not the internet." |
| 3:45 | Knowledge Base → upload the heatwave circular PDF (education) → Ask *"What time do schools run during the heatwave?"* | Answer cites the new PDF, page 1 | "New GO issued this morning? Any officer uploads it — answers update in seconds. No retraining." |
| 4:20 | Trust Dashboard | Hit@3, fact recall, numeric fidelity, abstention | "We measure it: hybrid retrieval beats dense-only; 100% numeric fidelity." |
| 4:40 | Close | — | "Saarathi turns every Secretariat document into a trusted, Telugu-speaking assistant — the last-mile layer for Swarna Andhra @2047." |

**Backup plan:** if Wi-Fi or Ollama fails, switch the sidebar engine to *extractive* — every step above still works.

**Likely judge questions**
- *How is this different from Mana Mitra?* Mana Mitra transacts services; Saarathi explains eligibility and policy in
  plain language with citations, and could plug into Mana Mitra as its knowledge layer.
- *Why not just ChatGPT?* Scheme names and amounts changed in 2024-25 (YSR Pension Kanuka → NTR Bharosa, Amma Vodi →
  Talliki Vandanam). An LLM's memory is stale; RAG reads today's circular, and our verifier blocks invented numbers.
- *Hallucination?* Three layers: confidence gate → context-only prompt → sentence + number verifier.
- *Privacy?* PII is masked at the edge, nothing is logged, and it can run fully offline with Ollama.

**Held-out test (do before finals):** each team member writes 10 new questions (incl. 3 Tenglish, 2 out-of-scope)
without looking at the docs; add them to a second JSON and report those numbers separately.
