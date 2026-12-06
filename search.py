"""KnowledgeLens v4 - random-projection BM25 embeddings, exact k-NN, array-based HNSW.

Only NumPy and the standard library are used.
"""
import heapq
import re
from pathlib import Path

import numpy as np


# ================================================================ chunking
def read_words(path):
    """Return (words, heading_per_word) for one Markdown file. Code blocks and Markdown marks are dropped."""
    text = re.sub(r"```.*?```", " ", Path(path).read_text(encoding="utf-8"), flags=re.S)
    words, heads, heading = [], [], Path(path).stem
    for line in text.splitlines():
        line = re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", line)
        line = re.sub(r"[`*]", "", line).strip()
        if line.startswith("#"):
            heading = line.lstrip("#").strip()
            continue
        if line.startswith("|"):
            cells = [c.strip() for c in line.strip("|").split("|")]
            if set("".join(cells)) <= set("-: "):
                continue
            line = " ; ".join(c for c in cells if c) + " ."
        line = re.sub(r"^([-+]|\d+\.)\s+", "", line)
        for w in line.split():
            words.append(w)
            heads.append(heading)
    return words, heads


def split_documents(folder="docs", size=100, overlap=20):
    """Windows of `size` words over the whole file (they may cross headings); step = size - overlap.

    A chunk takes the heading in force at its first word, and records how many of its words
    were already in the previous chunk (`shared`).
    """
    if size <= 0 or overlap < 0 or overlap >= size:
        raise ValueError("size must be > 0 and 0 <= overlap < size")
    out = []
    for path in sorted(Path(folder).glob("lab*.md")):
        words, heads = read_words(path)
        step = size - overlap
        for start in range(0, max(len(words) - overlap, 1), step):
            piece = words[start:start + size]
            if not piece:
                continue
            out.append({"id": f"{path.stem}/{start // step}", "source": path.as_posix(), "heading": heads[start],
                        "text": " ".join(piece), "shared": overlap if start else 0})
    return out


# ================================================================ embeddings
STOP = set("a an and are as at be been by can do does for from has have how in is it of on or that the this to was "
           "were what when where which who why will with you your not if into than then there their its each also".split())


def stems(text):
    out = []
    for w in re.findall(r"[a-z0-9]+", text.lower()):
        if w in STOP or len(w) < 2:
            continue
        for suf in ("ization", "ations", "ation", "ments", "ment", "ing", "ies", "ed", "es", "s"):
            if w.endswith(suf) and len(w) - len(suf) >= 4:
                w = w[:-len(suf)]
                break
        out.append(w)
    return out


class ProjectedBM25:
    """BM25-weighted term vectors compressed by a fixed random Gaussian projection.

    The sparse vector has one weight per vocabulary stem; multiplying by a seeded
    (vocabulary x dim) Gaussian matrix keeps cosine similarity approximately (Johnson-Lindenstrauss)
    while giving short dense vectors. Passages and questions use the same vocabulary, idf and matrix.
    """

    def __init__(self, dim=256, seed=4, k1=1.2, b=0.75):
        self.dim, self.seed, self.k1, self.b = dim, seed, k1, b

    def fit(self, texts):
        docs = [stems(t) for t in texts]
        vocab = sorted({w for d in docs for w in d})
        self.col = {w: i for i, w in enumerate(vocab)}
        df = np.zeros(len(vocab))
        for d in docs:
            for w in set(d):
                df[self.col[w]] += 1
        n = len(docs)
        self.idf = np.log(1 + (n - df + 0.5) / (df + 0.5))
        self.avg = float(np.mean([len(d) for d in docs]))
        rng = np.random.default_rng(self.seed)
        self.proj = rng.normal(size=(len(vocab), self.dim)) / np.sqrt(self.dim)
        return self

    def sparse(self, text):
        toks = [w for w in stems(text) if w in self.col]
        v = np.zeros(len(self.col))
        if not toks:
            return v
        for w in toks:
            v[self.col[w]] += 1
        norm = 1 - self.b + self.b * len(toks) / self.avg
        return (v * (self.k1 + 1) / (v + self.k1 * norm)) * self.idf

    def vector(self, text):
        s = self.sparse(text)
        if not s.any():
            return np.zeros(self.dim)
        d = s @ self.proj
        n = np.linalg.norm(d)
        return d / n if n else d

    def matrix(self, texts):
        return np.vstack([self.vector(t) for t in texts])


# ================================================================ exact search
def exact_knn(matrix, query, k):
    """Exact cosine k-NN; returns (row, score) best first, equal scores in row order."""
    m = np.asarray(matrix, dtype=float)
    q = np.asarray(query, dtype=float)
    n = np.linalg.norm(m, axis=1) * np.linalg.norm(q)
    s = np.where(n > 0, (m @ q) / np.where(n > 0, n, 1.0), 0.0)
    order = np.lexsort((np.arange(len(s)), -s))[:k]
    return [(int(i), float(s[i])) for i in order]


# ================================================================ HNSW
class ArrayHNSW:
    """Simplified HNSW whose neighbour lists are padded integer arrays (-1 = empty slot).

    nbrs[l] has shape (n, cap_l). Similarities to all neighbours of a node are computed with one
    matrix product, which keeps the Python loop short. Level of node i = floor(-ln(u_i) / ln(M)),
    u_i drawn from numpy.random.default_rng(seed).
    """

    def __init__(self, vectors, M=16, ef_construction=100, seed=11):
        x = np.asarray(vectors, dtype=float)
        self.x = x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)
        n = len(self.x)
        self.M, self.efc = M, ef_construction
        u = np.random.default_rng(seed).random(n)
        self.level = np.floor(-np.log(1.0 - u) / np.log(M)).astype(int)
        self.top = int(self.level.max()) if n else 0
        self.nbrs = [np.full((n, 2 * M if l == 0 else M), -1, dtype=int) for l in range(self.top + 1)]
        self.present = [set() for _ in range(self.top + 1)]
        self.entry = -1
        self.path = []
        for i in range(n):
            self._insert(i)

    def _neighbours(self, layer, node):
        row = self.nbrs[layer][node]
        return row[row >= 0]

    def _search(self, q, starts, ef, layer):
        seen = set(int(s) for s in starts)
        todo, best = [], []
        for s in seen:
            sim = float(self.x[s] @ q)
            heapq.heappush(todo, (-sim, s))
            heapq.heappush(best, (sim, s))
        while todo:
            negsim, node = heapq.heappop(todo)
            if len(best) >= ef and -negsim < best[0][0]:
                break
            nb = [int(j) for j in self._neighbours(layer, node) if int(j) not in seen]
            if not nb:
                continue
            seen.update(nb)
            sims = self.x[nb] @ q                       # all new neighbours at once
            for j, s in zip(nb, sims):
                if len(best) < ef or s > best[0][0]:
                    heapq.heappush(todo, (-float(s), j))
                    heapq.heappush(best, (float(s), j))
                    if len(best) > ef:
                        heapq.heappop(best)
        return sorted(best, reverse=True)

    def _link(self, layer, a, b):
        """Add the edge a->b, dropping a's weakest link when the row is full."""
        row = self.nbrs[layer][a]
        free = np.flatnonzero(row < 0)
        if len(free):
            row[free[0]] = b
            return
        cand = np.append(row, b)
        keep = cand[np.argsort(-(self.x[cand] @ self.x[a]), kind="stable")[:len(row)]]
        self.nbrs[layer][a] = keep

    def _insert(self, i):
        lvl = int(self.level[i])
        for l in range(lvl + 1):
            self.present[l].add(i)
        if self.entry < 0:
            self.entry = i
            return
        q, eps = self.x[i], [self.entry]
        for l in range(int(self.level[self.entry]), lvl, -1):
            eps = [self._search(q, eps, 1, l)[0][1]]
        for l in range(min(lvl, int(self.level[self.entry])), -1, -1):
            pool = self._search(q, eps, self.efc, l)
            for _, j in pool[:self.M]:
                self._link(l, i, j)
                self._link(l, j, i)
            eps = [j for _, j in pool]
        if lvl > self.level[self.entry]:
            self.entry = i

    def search(self, query, k=10, ef=50):
        """k distinct (node, cosine) pairs, best first; self.path holds the traversal log."""
        q = np.asarray(query, dtype=float)
        nq = np.linalg.norm(q)
        self.path = []
        if nq == 0 or self.entry < 0:
            return []
        q = q / nq
        cur = self.entry
        self.path.append(f"entry node {cur} (level {int(self.level[cur])}), {len(self.x)} vectors")
        for l in range(int(self.level[self.entry]), 0, -1):
            nxt = self._search(q, [cur], 1, l)[0][1]
            self.path.append(f"level {l}: move {cur} -> {nxt}")
            cur = nxt
        beam = max(ef, k)
        found = self._search(q, [cur], beam, 0)
        self.path.append(f"level 0: beam search from {cur}, ef={beam}, {len(found)} nodes kept")
        top = [(j, s) for s, j in found[:k]]
        self.path.append("answer nodes: " + " ".join(str(j) for j, _ in top))
        return top
