"""KnowledgeLens v4 - retrieval, prompt, extractive answer with sentence-start repair, diagnostics, CLI."""
import argparse
import re
from typing import NamedTuple

import numpy as np

from search import ArrayHNSW, ProjectedBM25, exact_knn, split_documents, stems

REFUSE = "INSUFFICIENT EVIDENCE - the lab guides do not answer this."
TERMINATORS = (".", "!", "?")


class State(NamedTuple):
    chunks: list
    model: ProjectedBM25
    matrix: np.ndarray
    graph: ArrayHNSW


def build(folder="docs", size=100, overlap=20, dim=512, M=16, ef_construction=100, seed=11):
    chunks = split_documents(folder, size, overlap)
    model = ProjectedBM25(dim=dim, seed=4).fit([c["text"] for c in chunks])
    matrix = model.matrix([c["text"] for c in chunks])
    return State(chunks, model, matrix, ArrayHNSW(matrix, M=M, ef_construction=ef_construction, seed=seed))


# ------------------------------------------------------------------ retrieval and prompt
def search_chunks(st, question, k=4, method="exact", ef=50):
    q = st.model.vector(question)
    if not q.any():
        return [], []
    if method == "hnsw":
        pairs, log = st.graph.search(q, k, ef), list(st.graph.path)
    else:
        pairs, log = exact_knn(st.matrix, q, k), []
    hits = []
    for rank, (i, s) in enumerate(pairs, 1):
        c = st.chunks[i]
        hits.append({"rank": rank, "index": i, "id": c["id"], "source": c["source"], "heading": c["heading"],
                     "text": c["text"], "shared": c["shared"], "score": s})
    return hits, log


def prompt_for(question, hits):
    lines = ["Rules: use only the numbered passages; cite every statement with its number such as [2]; if the passages "
             "do not contain the answer, say you cannot answer.", ""]
    lines += [f"Passage [{h['rank']}] - {h['source']} - {h['heading']}:\n{h['text']}\n" for h in hits]
    lines.append(f"Question: {question}\nAnswer:")
    return "\n".join(lines)


# ------------------------------------------------------------------ sentences
def sentences(text):
    guarded = re.sub(r"\b(e\.g|i\.e|vs|etc)\.", lambda m: m.group(0).replace(".", "․"), text)
    parts = re.split(r"(?<=[.!?])\s+", guarded)
    return [p.replace("․", ".").strip() for p in parts if p.strip() not in (".", "")]


def repair_edges(st, hit, sentence):
    """Complete a sentence that a chunk boundary cut: take the missing start from the previous chunk
    and the missing end from the next chunk (neighbouring chunks overlap, so the words are there)."""
    i, shown = hit["index"], sentence
    if hit["shared"] and i > 0 and sentence[:1].islower() and st.chunks[i - 1]["source"] == hit["source"]:
        prev = st.chunks[i - 1]["text"].split()
        cut = max((j for j, w in enumerate(prev) if w.endswith(TERMINATORS)), default=-1) + 1
        head = prev[cut:len(prev) - hit["shared"]]
        shown = " ".join(head + [shown])
    if not sentence.endswith(TERMINATORS) and i + 1 < len(st.chunks) and st.chunks[i + 1]["source"] == hit["source"]:
        nxt = st.chunks[i + 1]
        tail = []
        for w in nxt["text"].split()[nxt["shared"]:]:
            tail.append(w)
            if w.endswith(TERMINATORS):
                break
        shown = " ".join([shown] + tail)
    return shown


def choose(st, question, hits):
    qvec = st.model.vector(question)
    qstems = set(stems(question)) & set(st.model.col)
    rare = set(sorted(qstems, key=lambda w: -st.model.idf[st.model.col[w]])[:2])      # the two most distinctive words
    cands = []
    for h in hits:
        for n, s in enumerate(sentences(h["text"])):
            if len(s.split()) < 4:
                continue
            dense = float(st.model.vector(s) @ qvec)
            shared = qstems & set(stems(s))
            cands.append({"hit": h, "raw": s, "dense": dense, "shared": shared, "rare": rare & shared,
                          "score": dense + 0.15 * len(shared), "first": n == 0})
    cands.sort(key=lambda c: (not c["rare"], -c["score"]))      # sentences with a distinctive word come first
    return cands


# ------------------------------------------------------------------ pipeline
def ask(st, question, k=4, method="exact", ef=50, min_score=0.12, min_sentence=0.15):
    ans = {"question": question, "method": method, "k": k, "hits": [], "prompt": "", "log": [], "answer": REFUSE,
           "citations": [], "refused": True, "reason": "", "best_sentence": 0.0}
    ans["hits"], ans["log"] = search_chunks(st, question, k, method, ef)
    if not ans["hits"]:
        ans["reason"] = "no usable embedding: none of the question's words is in the index"
        return ans
    ans["prompt"] = prompt_for(question, ans["hits"])
    if ans["hits"][0]["score"] < min_score:
        ans["reason"] = f"rule A: best passage cosine {ans['hits'][0]['score']:.3f} < {min_score}"
        return ans
    q_stems = stems(question)
    unknown = [w for w in q_stems if w not in st.model.col]
    if q_stems and len(unknown) > 0.5 * len(q_stems):
        ans["reason"] = f"rule D: {len(unknown)} of {len(q_stems)} question words never occur in the guides ({', '.join(unknown)})"
        return ans
    cands = choose(st, question, ans["hits"])
    if cands:
        ans["best_sentence"] = cands[0]["dense"]
    if not cands or cands[0]["dense"] < min_sentence:
        ans["reason"] = f"rule B: best sentence cosine {ans['best_sentence']:.3f} < {min_sentence}"
        return ans
    if not cands[0]["rare"]:
        ans["reason"] = "rule C: the best sentence shares no distinctive word with the question"
        return ans
    picked = [cands[0]]
    for c in cands[1:]:
        same = c["raw"] in picked[0]["raw"] or picked[0]["raw"] in c["raw"]       # overlap repeats a sentence
        if len(picked) < 2 and not same and len(c["shared"]) >= 2 and c["dense"] >= min_sentence and c["score"] >= 0.8 * cands[0]["score"]:
            picked.append(c)
    picked.sort(key=lambda c: c["hit"]["rank"])
    parts, cites = [], []
    for c in picked:
        shown = repair_edges(st, c["hit"], c["raw"])
        parts.append(f"{shown} [{c['hit']['rank']}]")
        cites.append({"ref": c["hit"]["rank"], "chunk": c["hit"]["id"], "sentence": c["raw"], "shown": shown})
    ans.update(answer=" ".join(parts), citations=cites, refused=False, reason="accepted")
    return ans


def verify_citations(ans):
    """Return a list of problems; [] means every citation is valid."""
    texts = {h["rank"]: h["text"] for h in ans["hits"]}
    bad = []
    for c in ans["citations"]:
        if c["ref"] not in texts:
            bad.append(f"[{c['ref']}] is not a retrieved passage")
        elif c["sentence"] not in texts[c["ref"]]:
            bad.append(f"[{c['ref']}] does not contain the cited sentence")
        if f"[{c['ref']}]" not in ans["answer"]:
            bad.append(f"[{c['ref']}] is not shown in the answer")
    if not ans["refused"] and not ans["citations"]:
        bad.append("no citations for an answer")
    return bad


def report(ans):
    rows = ["METHOD: " + ans["method"] + f" (k={ans['k']})", "RESULTS:"]
    rows += [f"  {h['rank']}. {h['id']:<10} score={h['score']:.3f}  {h['heading']}" for h in ans["hits"]] or ["  none"]
    if ans["log"]:
        rows += ["HNSW LOG:"] + ["  " + x for x in ans["log"]]
    rows += ["PROMPT:", ans["prompt"] or "  (not built)", "ANSWER: " + ans["answer"], "CITATIONS:"]
    rows += [f"  [{c['ref']}] {c['chunk']}: {c['sentence']}" for c in ans["citations"]] or ["  none"]
    problems = verify_citations(ans)
    rows += ["CITATION CHECK: " + ("all valid" if not problems else "; ".join(problems)), "DECISION: " + ans["reason"],
             "WHERE IT FAILED: " + ("nothing was generated; inspect RESULTS - missing evidence there means retrieval" if ans["refused"]
             else "compare ANSWER with RESULTS: needed text present but not used = generation; absent = retrieval")]
    return "\n".join(rows)


def cli():
    ap = argparse.ArgumentParser(description="KnowledgeLens v4")
    ap.add_argument("question")
    ap.add_argument("--docs", default="docs")
    ap.add_argument("--method", choices=["exact", "hnsw"], default="exact")
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--size", type=int, default=100)
    ap.add_argument("--overlap", type=int, default=20)
    ap.add_argument("--dim", type=int, default=512)
    ap.add_argument("--M", type=int, default=16)
    ap.add_argument("--ef", type=int, default=50)
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--min-score", type=float, default=0.12)
    ap.add_argument("--min-sentence", type=float, default=0.15)
    ap.add_argument("--prompt", action="store_true", help="print the full prompt")
    ap.add_argument("--diagnose", action="store_true", help="print every stage")
    a = ap.parse_args()
    st = build(a.docs, a.size, a.overlap, a.dim, a.M, seed=a.seed)
    ans = ask(st, a.question, a.k, a.method, a.ef, a.min_score, a.min_sentence)
    if a.diagnose:
        print(report(ans))
        return
    if a.prompt and ans["prompt"]:
        print(ans["prompt"], "\n")
    print(ans["answer"])
    for c in ans["citations"]:
        print(f"  [{c['ref']}] {c['chunk']}")


if __name__ == "__main__":
    cli()
