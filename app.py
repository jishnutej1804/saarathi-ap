"""Saarathi-AP — Streamlit front-end.  Run:  streamlit run app.py"""
import json
import tempfile
from pathlib import Path

import streamlit as st

import config
from core.eligibility import assess, summary
from core.rag import SaarathiEngine

st.set_page_config(page_title="Saarathi-AP · Trusted Civic AI", page_icon="🪔", layout="wide")

# ---------------------------------------------------------------- styles
st.markdown("""
<style>
:root{--gold:#C8962E;--ink:#1E2A5A;--ok:#1F8A5B;--warn:#C77D12;--bad:#B3261E;}
.block-container{padding-top:1.2rem;}
.hero{background:linear-gradient(120deg,#1E2A5A 0%,#2E3F7F 60%,#C8962E 140%);color:#fff;border-radius:18px;
      padding:22px 28px;margin-bottom:14px;}
.hero h1{margin:0;font-size:2rem;letter-spacing:.3px;color:#fff}
.hero p{margin:.3rem 0 0;opacity:.9}
.chip{display:inline-block;padding:3px 10px;border-radius:999px;font-size:.78rem;margin:2px 4px 2px 0;
      background:rgba(30,42,90,.08);border:1px solid rgba(30,42,90,.15)}
.trust{display:inline-block;padding:4px 12px;border-radius:10px;font-weight:700;color:#fff}
.card{border:1px solid rgba(128,128,128,.25);border-radius:14px;padding:14px 16px;margin-bottom:10px}
.card h4{margin:0 0 4px}
.elig{border-left:6px solid var(--ok)} .need{border-left:6px solid var(--warn)} .nope{border-left:6px solid #999;opacity:.75}
.big{font-size:2.1rem;font-weight:800;color:var(--gold)}
</style>""", unsafe_allow_html=True)


@st.cache_resource(show_spinner="Loading trusted knowledge base…")
def get_engine(provider):
    return SaarathiEngine(provider=provider)


# ---------------------------------------------------------------- sidebar
with st.sidebar:
    st.markdown("## 🪔 Saarathi-AP")
    st.caption("Trusted, cited answers for every citizen of Andhra Pradesh")
    provider = st.selectbox("Answer engine", ["auto", "ollama", "groq", "extractive"],
                            help="auto = local Ollama if running → Groq if GROQ_API_KEY set → extractive (offline)")
    engine = get_engine(provider)
    domain = st.radio("Domain", ["auto"] + config.DOMAINS,
                      format_func=lambda d: "✨ Auto-detect" if d == "auto" else config.DOMAIN_LABELS[d])
    style = st.selectbox("Answer style", ["standard", "simple", "steps"],
                         format_func={"standard": "Standard", "simple": "Explain simply",
                                      "steps": "Step-by-step"}.get)
    telugu = st.toggle("Reply in Telugu (needs LLM)", value=False)
    strict = st.toggle("Strict verification", value=True,
                       help="Drop any sentence the verifier cannot match to the source documents")
    st.divider()
    st.markdown(f"**Engine:** {engine.llm.label}  \n**Embeddings:** {engine.embedder.name}  \n"
                f"**Chunks indexed:** {len(engine.index.chunks)}")
    st.caption("🔒 Aadhaar, phone, PAN, bank & card numbers are masked before processing. "
               "Nothing you type is stored.")

st.markdown("""<div class="hero"><h1>Saarathi-AP</h1>
<p>Evidence-grounded AI guide for Governance · Healthcare · Education — every answer cited, verified and
trust-scored. Aligned to Swarna Andhra @2047.</p></div>""", unsafe_allow_html=True)


def trust_color(t):
    return "#1F8A5B" if t >= 75 else "#C77D12" if t >= 50 else "#B3261E"


def render_answer(r: dict):
    if r.get("emergency"):
        st.error(r["emergency"]["message"])
    chips = [config.DOMAIN_LABELS[r["domain"]], f"confidence {r['confidence']:.2f}", f"{r['latency_ms']} ms",
             r["llm"]]
    if r["pii_redacted"]:
        chips.append("🔒 masked: " + ", ".join(r["pii_redacted"]))
    if r["glossary"]:
        chips.append("🌐 Telugu terms understood")
    badge = (f"<span class='trust' style='background:{trust_color(r['trust'])}'>Trust {r['trust']}/100</span>"
             if not r["abstained"] else "<span class='trust' style='background:#666'>Abstained — no guess</span>")
    st.markdown(badge + " " + "".join(f"<span class='chip'>{c}</span>" for c in chips), unsafe_allow_html=True)
    st.markdown(r["answer"])
    if r.get("notice"):
        st.info(r["notice"])
    if r.get("stale"):
        st.warning("⏳ Some sources may be outdated — verify at the Secretariat: " + "; ".join(r["stale"]))
    if r.get("removed"):
        with st.expander(f"🛡️ Verifier removed {len(r['removed'])} unsupported sentence(s)"):
            for o in r["removed"]:
                st.markdown(f"- ~~{o['sentence']}~~ " + (f"(numbers not in source: {o['missing_numbers']})"
                                                       if o["missing_numbers"] else ""))
    if r["hits"]:
        with st.expander(f"📚 Sources ({len(r['hits'])}) — cited: {r['cited'] or '—'}"):
            for i, h in enumerate(r["hits"], 1):
                c = h["chunk"]
                star = "⭐ " if i in r["cited"] else ""
                st.markdown(f"**{star}[{i}] {c.title}** › *{c.section}*" + (f" · page {c.page}" if c.page else ""))
                st.caption(f"{c.department or c.source} · effective {c.effective_date or 'n/a'} · "
                           f"dense {h['dense']:.2f} · bm25 {h['bm25']:.2f}")
                st.markdown(f"> {c.text[:600]}{'…' if len(c.text) > 600 else ''}")
    if r.get("verification") and r["verification"]["sentences"]:
        with st.expander(f"🔎 Grounding check — {int(100 * r['verification']['score'])}% sentences supported"):
            for o in r["verification"]["sentences"]:
                st.markdown(f"{'✅' if o['supported'] else '❌'} {o['sentence']}  "
                            f"<span class='chip'>lexical {o['lexical']}</span><span class='chip'>semantic "
                            f"{o['semantic']}</span>", unsafe_allow_html=True)


tab_ask, tab_nav, tab_study, tab_kb, tab_eval = st.tabs(
    ["💬 Ask Saarathi", "🎯 Benefit Navigator", "📚 Study Mode", "📂 Knowledge Base", "📊 Trust Dashboard"])

# ---------------------------------------------------------------- Ask
with tab_ask:
    st.session_state.setdefault("history", [])
    examples = ["How much is the disability pension and what certificate is needed?",
                "pinchanu ela apply cheyali?",
                "Is Garuda bus free for women under Stree Shakti?",
                "My father was bitten by a snake, what should we do?",
                "Can I take ibuprofen if I have dengue?",
                "Explain the discriminant of a quadratic equation",
                "Who won the cricket world cup?"]
    cols = st.columns(4)
    for i, ex in enumerate(examples):
        if cols[i % 4].button(ex, key=f"ex{i}", use_container_width=True):
            st.session_state["pending"] = ex
    for q, r in st.session_state["history"]:
        with st.chat_message("user"):
            st.markdown(r["query"])
        with st.chat_message("assistant", avatar="🪔"):
            render_answer(r)
    q = st.chat_input("Ask about schemes, health or studies — English, Telugu or Tenglish…")
    q = q or st.session_state.pop("pending", None)
    if q:
        with st.spinner("Retrieving trusted sources and verifying…"):
            r = engine.ask(q, domain=domain, style=style, telugu=telugu or None, strict=strict)
        st.session_state["history"].append((q, r))
        st.rerun()

# ---------------------------------------------------------------- Benefit Navigator
with tab_nav:
    st.subheader("One profile → every scheme you may be entitled to")
    st.caption("Answers stay in this browser session. Leave a field blank if unsure — Saarathi will tell you what "
               "information is missing instead of guessing.")
    with st.form("profile"):
        c1, c2, c3 = st.columns(3)
        age = c1.number_input("Age of applicant", 0, 120, 62)
        gender = c1.selectbox("Gender", ["female", "male", "transgender"])
        area = c1.selectbox("Area", ["rural", "urban"])
        income = c1.number_input("Household income (Rs / month)", 0, 1_000_000, 8000, step=500)
        occ = c2.selectbox("Occupation", ["other", "farmer", "tenant_farmer", "weaver", "fisherman", "toddy_tapper"])
        wet = c2.number_input("Wet land (acres)", 0.0, 100.0, 0.0, step=0.5)
        dry = c2.number_input("Dry land (acres)", 0.0, 200.0, 2.0, step=0.5)
        units = c2.number_input("Electricity (units / month)", 0, 2000, 120)
        widow = c3.checkbox("Widow", value=True)
        disab = c3.number_input("Disability % (SADAREM)", 0, 100, 0)
        kids = c3.number_input("Children in Class 1–12", 0, 10, 2)
        cat = c3.selectbox("Category", ["BC", "SC", "ST", "EWS", "Minority", "OC"])
        d1, d2, d3, d4 = st.columns(4)
        rice = d1.checkbox("Rice card", True); lpg = d1.checkbox("LPG connection", True)
        car = d2.checkbox("Owns car", False); gov = d2.checkbox("Govt employee in family", False)
        itp = d3.checkbox("Income-tax payee in family", False); c8 = d3.checkbox("Child in Class 8", True)
        pm = d4.checkbox("Member in Inter/degree", False)
        go = st.form_submit_button("🔍 Discover my benefits", type="primary", use_container_width=True)
    if go:
        profile = dict(age=age, gender=gender, area=area, monthly_household_income=income, occupation=occ,
                       wet_land_acres=wet, dry_land_acres=dry, monthly_electricity_units=units, is_widow=widow,
                       disability_percent=disab, children_in_school=kids, category=cat, has_rice_card=rice,
                       has_lpg_connection=lpg, owns_four_wheeler=car, govt_employee_in_family=gov,
                       income_tax_payee_in_family=itp, student_in_class8=c8, post_matric_student=pm)
        res = assess(profile)
        sm = summary(res)
        m1, m2, m3 = st.columns(3)
        m1.markdown(f"<div class='big'>{sm['eligible']}</div>schemes you likely qualify for", unsafe_allow_html=True)
        m2.markdown(f"<div class='big'>₹{sm['annual_value']:,}</div>estimated cash benefit / year",
                    unsafe_allow_html=True)
        m3.markdown(f"<div class='big'>{sm['needs_info']}</div>need more information", unsafe_allow_html=True)
        st.caption("Indicative only — final eligibility is decided by field verification at your Secretariat.")
        for r in res:
            cls = {"eligible": "elig", "alternative": "need", "needs_info": "need", "not_eligible": "nope"}[r["status"]]
            icon = {"eligible": "✅", "alternative": "🔁", "needs_info": "❔", "not_eligible": "⛔"}[r["status"]]
            reasons = "".join(f"<li>❌ {x['rule']}</li>" for x in r["failed"]) + \
                      "".join(f"<li>❔ {x['rule']}</li>" for x in r["unknown"])
            if r["status"] in ("eligible", "alternative"):
                reasons = "".join(f"<li>✔ {x['rule']}</li>" for x in r["passed"][:4])
            if r["note"]:
                reasons += f"<li>ℹ️ {r['note']}</li>"
            st.markdown(f"""<div class='card {cls}'><h4>{icon} {r['name']}</h4>
                <b>{r['benefit_text']}</b><ul style='margin:.3rem 0'>{reasons}</ul>
                <small>📄 {r['source']} › {r['section']}</small>
                {'<br><small>➡️ ' + r['apply'] + '</small>' if r['status'] != 'not_eligible' else ''}</div>""",
                        unsafe_allow_html=True)

# ---------------------------------------------------------------- Study
with tab_study:
    st.subheader("Learn from the syllabus, then test yourself")
    topic = st.text_input("Topic", "photosynthesis")
    a, b = st.columns(2)
    if a.button("📖 Explain simply", use_container_width=True):
        st.session_state["study"] = engine.ask(f"Explain {topic}", domain="education", style="simple",
                                               telugu=telugu or None)
    if b.button("📝 Quiz me", use_container_width=True):
        st.session_state["quiz"] = engine.quiz(topic)
        st.session_state.pop("study", None)
    if "study" in st.session_state:
        render_answer(st.session_state["study"])
    for i, qd in enumerate(st.session_state.get("quiz", [])):
        st.markdown(f"**Q{i + 1}. {qd['q']}**")
        pick = st.radio("Choose", qd["options"], key=f"qz{i}", index=None, label_visibility="collapsed")
        if pick is not None:
            ok = qd["options"].index(pick) == int(qd["answer"])
            (st.success if ok else st.error)(("Correct! " if ok else "Not quite. ") + f"{qd['explain']} "
                                                                                    f"(source [{qd.get('cite', 1)}])")

# ---------------------------------------------------------------- Knowledge base
with tab_kb:
    st.subheader("Trusted documents")
    up_dom = st.selectbox("Add document to domain", config.DOMAINS, format_func=config.DOMAIN_LABELS.get)
    files = st.file_uploader("Upload official PDF / TXT (circulars, GOs, health guidelines, textbooks)",
                             type=["pdf", "txt", "md"], accept_multiple_files=True)
    if files and st.button("➕ Add to knowledge base", type="primary"):
        for f in files:
            tmp = Path(tempfile.mkdtemp()) / f.name
            tmp.write_bytes(f.getbuffer())
            n = engine.add_document(tmp, up_dom)
            st.success(f"Indexed {f.name}: {n} chunks")
    docs = engine.documents()
    st.dataframe([{k: d[k] for k in ["domain", "title", "chunks", "effective_date", "department"]} for d in docs],
                 use_container_width=True, hide_index=True)
    if st.button("♻️ Rebuild index"):
        st.success(f"Rebuilt: {engine.rebuild()} chunks")

# ---------------------------------------------------------------- Evaluation
with tab_eval:
    st.subheader("Measured, not claimed")
    p = config.ROOT / "eval" / "results.json"
    if p.exists():
        res = json.loads(p.read_text())
        st.caption(f"Golden set: {res['n_questions']} questions · embedder {res['embedder']} · engine {res['engine']}")
        st.dataframe(res["retrieval_table"], use_container_width=True, hide_index=True)
        cols = st.columns(len(res["answer_metrics"]))
        for c, (k, v) in zip(cols, res["answer_metrics"].items()):
            c.metric(k, v)
    else:
        st.info("Run `python eval/evaluate.py` to generate metrics.")
    hist = st.session_state.get("history", [])
    if hist:
        st.markdown("**This session**")
        s1, s2, s3 = st.columns(3)
        s1.metric("Questions", len(hist))
        s2.metric("Avg trust", round(sum(r["trust"] for _, r in hist) / len(hist)))
        s3.metric("Abstained (no guess)", sum(r["abstained"] for _, r in hist))
