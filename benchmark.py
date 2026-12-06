"""Exact vs HNSW benchmark -> results/benchmark.md. Data: 8-dimensional latent structure plus noise (sigma 1.0) in 32 dims."""
import time
from pathlib import Path

import numpy as np

from search import ArrayHNSW, exact_knn

N, DIM, NQ, K, M, SEED = 1200, 32, 10, 10, 8, 11


def unit(a):
    return a / np.linalg.norm(a, axis=1, keepdims=True)


def main():
    rng = np.random.default_rng(SEED)
    mix = rng.normal(size=(8, DIM))
    make = lambda n: unit(rng.normal(size=(n, 8)) @ mix + 1.0 * rng.normal(size=(n, DIM)))
    data, queries = make(N), make(NQ)
    graph = ArrayHNSW(data, M=M, ef_construction=40, seed=SEED)
    layer_sizes = [len(s) for s in graph.present]
    t0 = time.perf_counter()
    truth = [exact_knn(data, q, K) for q in queries]
    t_exact = (time.perf_counter() - t0) / NQ * 1e3
    rows = [("exact", "-", 1.0, t_exact)]
    for ef in (10, 50):
        t0 = time.perf_counter()
        got = [graph.search(q, K, ef) for q in queries]
        t = (time.perf_counter() - t0) / NQ * 1e3
        rec = float(np.mean([len({a for a, _ in g} & {a for a, _ in tr}) / K for g, tr in zip(got, truth)]))
        rows.append(("hnsw", ef, rec, t))
    graph.search(queries[0], K, 50)
    out = [f"N={N}, dim={DIM}, queries={NQ}, k={K}, M={M}, ef_construction=40, seed={SEED}",
           f"vectors per level (0..top): {layer_sizes}", "",
           "| method | ef | mean recall@10 | mean time per query (ms) |", "|---|---|---|---|"]
    out += [f"| {m} | {ef} | {r:.3f} | {t:.3f} |" for m, ef, r, t in rows]
    out += ["", "Trace of query 0 (ef=50):"] + [f"    {p}" for p in graph.path]
    out.append("    exact neighbours: " + " ".join(str(a) for a, _ in truth[0]))
    Path("results").mkdir(exist_ok=True)
    Path("results/benchmark.md").write_text("\n".join(out) + "\n", encoding="utf-8")
    print("\n".join(out))


if __name__ == "__main__":
    main()
