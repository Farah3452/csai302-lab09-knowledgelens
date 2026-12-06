"""Run the five questions (rag_questions.json) and a k / chunk-size comparison. Writes results/rag_eval.{md,json}."""
import json
from pathlib import Path

import main

K = 4


def norm(t):
    return " ".join(t.lower().split())


def judge(item, ans):
    answer = norm(ans["answer"])
    context = norm(" ".join(h["text"] for h in ans["hits"]))
    if item["abstain"]:
        if ans["refused"]:
            return "correct abstention", True
        if any(norm(p) in answer for p in item.get("premise_fix", [])):
            return "premise corrected", True
        return ("answered although the premise is unsupported" if item.get("premise_fix") else "answered an unanswerable question"), False
    if ans["refused"]:
        return "wrong abstention", False
    if all(norm(f) in answer for f in item["facts"]):
        return "supported", True
    if all(norm(f) in context for f in item["facts"]):
        return "generation failure", False
    return "retrieval failure", False


def listing(ans):
    return "; ".join(f"{h['id']} ({h['score']:.2f})" for h in ans["hits"]) or "none"


def run():
    items = json.loads(Path("rag_questions.json").read_text(encoding="utf-8"))
    st = main.build()
    md = [f"# KnowledgeLens v4 - five questions (exact, k={K}, chunks 100/20, {len(st.chunks)} chunks)", ""]
    records = []
    for it in items:
        ans = main.ask(st, it["q"], K, "exact")
        verdict, ok = judge(it, ans)
        got = {h["source"] for h in ans["hits"]}
        rec = {"id": it["id"], "category": it["category"], "question": it["q"],
               "retrieved": [{"id": h["id"], "score": round(h["score"], 3)} for h in ans["hits"]],
               "expected_sources_retrieved": all(s in got for s in it["sources"]), "answer": ans["answer"],
               "citations": [c["chunk"] for c in ans["citations"]], "citations_valid": not main.verify_citations(ans),
               "reason": ans["reason"], "supported": ok, "verdict": verdict}
        records.append(rec)
        md += [f"## {it['id']}. {it['category']}", f"- Question: {it['q']}", f"- Retrieved: {listing(ans)}",
               f"- Expected sources retrieved: {rec['expected_sources_retrieved']}", f"- Answer: {ans['answer']}",
               f"- Citations: {rec['citations'] or 'none'}, valid: {rec['citations_valid']}",
               f"- Decision: {ans['reason']}", f"- Supported by the evidence: **{'yes' if ok else 'no'}** ({verdict})", ""]
    q2 = items[1]
    md += ["## Comparison on question 2", "", "| k | chunks | n | retrieved | fact found | answer (first 100 characters) |",
           "|---|---|---|---|---|---|"]
    table = []
    for size, ov in ((100, 20), (200, 40)):
        state = st if size == 100 else main.build(size=size, overlap=ov)
        for k in (2, 5):
            a = main.ask(state, q2["q"], k, "exact")
            found = all(norm(f) in norm(a["answer"]) for f in q2["facts"])
            md.append(f"| {k} | {size}/{ov} | {len(state.chunks)} | {listing(a)} | {'yes' if found else 'no'} | {a['answer'][:100]} |")
            table.append({"k": k, "size": size, "overlap": ov, "retrieved": [h["id"] for h in a["hits"]], "found": found})
    Path("results").mkdir(exist_ok=True)
    Path("results/rag_eval.json").write_text(json.dumps({"questions": records, "comparison": table}, indent=1), encoding="utf-8")
    Path("results/rag_eval.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    run()
