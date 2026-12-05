# Saarathi-AP — INNOVISION AP 2026 Registration

## 1. Project title
**Saarathi-AP: Evidence-Grounded Civic AI for Swarna Andhra**
*Tagline: "Every answer cited. Every rupee verified. Every citizen served — in Telugu."*

## 2. Problem statement
Andhra Pradesh runs some of India's largest welfare, health and education programmes. NTR Bharosa pensions reach
about 62 lakh beneficiaries, Talliki Vandanam covers about 67 lakh students, and over 15,000 Village/Ward
Secretariats deliver more than 500 services. Yet the information citizens need is locked in English-language GOs,
circulars and PDFs. It changes often, and it is spread across department portals.

- **Information gap:** a widow in Srikakulam or a tenant farmer in Kurnool cannot easily find out which schemes she
  qualifies for, how much she should get, or which document is missing. Benefits go unclaimed, and middlemen fill
  the gap.
- **Frontline overload:** Secretariat staff answer the same eligibility questions all day and give inconsistent
  answers.
- **Unsafe health information:** WhatsApp forwards spread myths (painkillers in dengue, cutting a snake-bite wound),
  and people often don't know their Vaidya Seva rights.
- **Uneven learning support:** government-school students, especially in Telugu medium, lack on-demand,
  syllabus-aligned doubt solving.

**Why existing solutions fall short**

| Existing option | Gap |
|---|---|
| Department portals / PDFs | Hard to search, English and legal language, no personalisation |
| Mana Mitra WhatsApp governance | Transactional (certificates, payments, status); doesn't explain eligibility or policy |
| Generic chatbots (ChatGPT etc.) | Stale memory: scheme names and amounts changed in 2024-25 (YSR Pension Kanuka → NTR Bharosa, Amma Vodi → Talliki Vandanam). They invent amounts, give no sources and don't know when to refuse |
| Basic RAG chatbots | Retrieve-and-hope: no check on generated numbers, no abstention, no Telugu handling, no proactive discovery |

## 3. Proposed solution
Saarathi-AP is one platform for three domains: Governance & Schemes, Healthcare, and Education. It answers only from
trusted documents that officials can upload, cites the exact section of every answer, checks each sentence and number
against the source, and refuses when the evidence is weak. On top of question answering, a **Benefit Navigator**
turns one household profile into every scheme the family may be entitled to, with an estimated annual value and the
rule clause behind each decision.

## 4. Innovation and unique features
1. **Trust-Verified RAG, a three-layer hallucination defence:** a retrieval-confidence gate (abstain + route to the
   right office), a context-only cited prompt, and a post-generation verifier that removes unsupported sentences and
   rejects any number not present in the source. Each answer gets a 0–100 trust score.
2. **Proactive Benefit Discovery:** citizens don't need to know scheme names. A rule engine distilled from the same
   documents evaluates 10 schemes plus the six-step validation, enforces "one pension per household", and marks
   missing information instead of guessing.
3. **Telugu / Tenglish understanding:** glossary expansion ("pinchanu ela apply cheyali" → pension application) plus
   a multilingual embedder; answers can be given in Telugu through the LLM.
4. **Safety-first health triage:** red-flag symptoms (snake bite, pesticide poisoning, chest pain, self-harm) show
   the 108 / Tele-MANAS 14416 banner *before* any AI answer. Dosage requests are deflected to a doctor.
5. **Privacy shield:** Aadhaar, phone, PAN, bank and card numbers are masked before retrieval, the LLM or any log.
   Nothing is stored, and the whole system can run offline.
6. **Hybrid retrieval:** FAISS semantic search plus BM25 exact-term search (SADAREM, CCRC, scheme names), fused with
   Reciprocal Rank Fusion. Domain auto-routing picks the domain whose evidence answers most confidently.
7. **Living knowledge base:** an officer uploads a new GO or PDF and answers update in seconds, with no retraining.
   Stale-document warnings use each source's effective date.
8. **Study Mode:** simplified explanations and auto-generated quizzes built from the syllabus text itself.
9. **Measured, not claimed:** a built-in evaluation harness and an in-app Trust Dashboard.

**Measured value of RAG (offline config, 40-question golden set):** Hit@3 = 1.00, key-fact recall 91%, numeric
fidelity 100%, out-of-scope abstention 100%, false abstention 0%, median latency ≈10 ms.

## 5. Technology stack
| Layer | Tools (all free / open source) |
|---|---|
| UI | Streamlit |
| Ingestion | pypdf, LangChain text splitters, section-aware chunking with provenance metadata |
| Embeddings | Sentence-Transformers `paraphrase-multilingual-MiniLM-L12-v2` (EN + Telugu); TF-IDF fallback |
| Vector store | FAISS (IndexFlatIP), BM25, Reciprocal Rank Fusion |
| LLM | Ollama (Qwen2.5-3B / Llama-3.2-3B, local) · Groq free tier · extractive zero-LLM mode |
| Safety & trust | Regex PII redaction, red-flag triage, sentence/number verifier, confidence gate |
| Rules | JSON eligibility rules with clause citations |
| QA | pytest (29 tests), custom evaluation harness |

## 6. Expected social and economic impact
- **Citizens:** fewer wasted trips to Secretariats and offices; unclaimed entitlements surfaced proactively; less
  dependence on middlemen.
- **Governance:** consistent, auditable answers across 15,000+ Secretariats; frontline staff freed from repetitive
  queries; anonymised question analytics show which schemes confuse people.
- **Health:** fewer dangerous home remedies, faster 108 escalation, better awareness of Vaidya Seva cashless rights
  (less out-of-pocket spending).
- **Education:** 24×7 syllabus-aligned doubt solving for government-school students, including in Telugu.
- **Swarna Andhra @2047 alignment:** Zero Poverty / P4 (benefit discovery), human resource development (learning
  support), deep tech (AI in governance), and data-driven governance.
- **Cost:** runs on a ₹40,000 laptop with no paid API, so a district pilot costs very little.

## 7. Architecture and workflow
```
             ┌──────────── Trusted Knowledge Base (PDF/TXT + metadata) ────────────┐
Officer ──► upload ─► parse ─► section chunks ─► embed (FAISS) + BM25 ─► index store
                                                                              │
Citizen ─► query ─► 1 PII shield ─► 2 Emergency triage ─► 3 Telugu expansion   │
                    ─► 4 Domain router ─► 5 Hybrid retrieval (RRF) ◄───────────┘
                    ─► 6 Confidence gate ──(low)──► Abstain + right office/helpline
                    ─► 7 LLM (context-only, cited) / extractive
                    ─► 8 Verifier (sentence support + numeric fidelity)
                    ─► 9 Answer + trust score + sources + freshness warning
Profile ─► Eligibility rule engine (six-step + scheme rules) ─► entitlements + ₹/year + clause citations
```

## 8. Scalability and future possibilities
- **Scale:** swap FAISS for Qdrant or Milvus, serve through FastAPI, deploy on the AP State Data Centre; add
  department-wise document ownership with version history.
- **Channels:** become the knowledge layer behind Mana Mitra WhatsApp, IVRS for feature phones, and Secretariat
  kiosks.
- **Voice and language:** Telugu speech-to-text and text-to-speech (AI4Bharat IndicTrans2 / IndicWhisper) for
  low-literacy users; Urdu and tribal languages for agency areas.
- **Integration:** with consent, connect to the RTGS / GSWS data lake so eligibility can be pre-filled, and send
  proactive "you may be eligible" alerts.
- **Health:** ANM and ASHA field mode, offline on tablets in agency areas; outbreak-question heat-maps for public
  health surveillance.
- **Education:** connect to the DIKSHA / SCERT textbook corpus, track student weak areas, and support teachers.
- **Governance analytics:** a dashboard of unanswered and abstained questions that flags policy-communication gaps
  for departments.
