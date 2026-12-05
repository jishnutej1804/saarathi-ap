"""Evaluation harness.  Run:  python eval/evaluate.py   (writes eval/results.json + prints tables)

Retrieval:  Hit@1, Hit@3, MRR for dense-only vs BM25-only vs hybrid (+ Telugu glossary ablation)
Routing:    automatic domain-detection accuracy
Answers:    key-fact recall, grounding (verified-sentence) rate, numeric fidelity,
            abstention on out-of-scope questions, false-abstention rate, latency p50/p95
"""
import json
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import config  # noqa: E402
from core.glossary import expand_query  # noqa: E402
from core.rag import SaarathiEngine  # noqa: E402

GOLD = json.loads((Path(__file__).parent / "golden_set.json").read_text(encoding="utf-8"))


def retrieval_metrics(engine, mode, use_gloss=True, k=3):
    items = [g for g in GOLD if not g.get("unanswerable")]
    h1 = h3 = rr = 0.0
    for g in items:
        q = expand_query(g["q"])[0] if use_gloss else g["q"]
        docs = [h["chunk"].doc for h in engine.index.search(q, k=10, mode=mode)]
        rank = docs.index(g["doc"]) + 1 if g["doc"] in docs else None
        h1 += rank == 1
        h3 += bool(rank and rank <= k)
        rr += 1 / rank if rank else 0
    n = len(items)
    return {"Hit@1": round(h1 / n, 3), "Hit@3": round(h3 / n, 3), "MRR": round(rr / n, 3)}


def main():
    engine = SaarathiEngine()
    table = []
    for label, mode, gl in [("Dense only", "dense", True), ("BM25 only", "bm25", True),
                            ("Hybrid (RRF)", "hybrid", False), ("Hybrid + Telugu glossary", "hybrid", True)]:
        table.append({"Retriever": label, **retrieval_metrics(engine, mode, gl)})

    ans = [g for g in GOLD if not g.get("unanswerable")]
    oos = [g for g in GOLD if g.get("unanswerable")]
    fact_hits, routed, grounding, num_ok, false_abst, lat = 0, 0, [], [], 0, []
    for g in ans:
        r = engine.ask(g["q"])
        lat.append(r["latency_ms"])
        routed += r["domain"] == g["domain"]
        if r["abstained"]:
            false_abst += 1
            continue
        fact_hits += all(f.lower() in r["answer"].lower() for f in g["facts"])
        grounding.append(r["verification"]["score"])
        num_ok.append(all(not s["missing_numbers"] for s in r["verification"]["sentences"]))
    abst = 0
    for g in oos:
        r = engine.ask(g["q"])
        lat.append(r["latency_ms"])
        abst += r["abstained"]

    lat.sort()
    metrics = {
        "Key-fact recall": f"{100 * fact_hits / len(ans):.0f}%",
        "Grounded sentences": f"{100 * statistics.mean(grounding):.0f}%" if grounding else "n/a",
        "Numeric fidelity": f"{100 * sum(num_ok) / max(len(num_ok), 1):.0f}%",
        "Domain routing": f"{100 * routed / len(ans):.0f}%",
        "Out-of-scope abstention": f"{100 * abst / len(oos):.0f}%",
        "False abstention": f"{100 * false_abst / len(ans):.0f}%",
        "Latency p50/p95 (ms)": f"{lat[len(lat) // 2]}/{lat[int(len(lat) * .95) - 1]}",
    }
    out = {"n_questions": len(GOLD), "embedder": engine.embedder.name, "engine": engine.llm.label,
           "retrieval_table": table, "answer_metrics": metrics}
    (Path(__file__).parent / "results.json").write_text(json.dumps(out, indent=2))

    print(f"\nEmbedder: {engine.embedder.name} | Engine: {engine.llm.label} | {len(GOLD)} questions\n")
    print(f"{'Retriever':28}{'Hit@1':>8}{'Hit@3':>8}{'MRR':>8}")
    for row in table:
        print(f"{row['Retriever']:28}{row['Hit@1']:>8}{row['Hit@3']:>8}{row['MRR']:>8}")
    print()
    for k, v in metrics.items():
        print(f"{k:28}{v:>12}")


if __name__ == "__main__":
    main()
