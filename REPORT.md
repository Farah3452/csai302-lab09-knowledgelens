# KnowledgeLens - Lab 9 report (version 4)

All numbers are copied from `results/benchmark.md` and `results/rag_eval.md` (created by `benchmark.py` and `evaluate_rag.py`).

## 1. Design choices
- **Chunking.** Each guide is turned into one word stream (code blocks removed, table rows turned into `cell ; cell .`). Windows of `size` words move forward by `size - overlap`, so neighbouring chunks share exactly `overlap` words. Windows may cross a heading; a chunk takes the heading in force at its first word. Fields: `id` (`lab06/5`), `source`, `heading`, `text`, `shared`. 100/20 gives 152 chunks, 200/40 gives 76. Empty chunks are never created; `overlap >= size` raises `ValueError`.
- **Embedding.** BM25-weighted stem counts (k1 = 1.2, b = 0.75, idf from the chunks) multiplied by a fixed seeded Gaussian random projection to 512 dimensions, then normalised. Passages and questions use the same vocabulary, idf and projection matrix. A question with no known stem gives a zero vector. The projection only approximates the sparse cosine, so the cosines are small (a good match is 0.2-0.3).
- **Exact search.** NumPy cosine with `lexsort` tie-breaking.
- **HNSW.** Levels from `numpy.random.default_rng(seed)`; neighbour lists are padded integer arrays (`-1` = empty), capacity `M` (`2M` on layer 0), the `M` best candidates are linked in both directions and a full row drops its weakest link. Layer 0 holds every vector, one entry point. Search: greedy descent, then best-first on layer 0 with a visited set and a heap; the beam is `max(ef, k)` so `k` distinct results are returned. The similarities of all new neighbours of a node are computed with one matrix product.
- **Prompt.** Rules (use only the numbered passages, cite `[n]`, say you cannot answer otherwise), then numbered passages with source and heading, then the question. Printed by `--prompt` and `--diagnose`.
- **Answer.** Extractive: every sentence of the retrieved passages gets `dense cosine to the question + 0.15 * shared stems`; sentences containing one of the question's two most distinctive stems come first. The best sentence is returned, plus a second one from the other passages if it shares at least two question stems and passes the sentence threshold. A sentence cut by a chunk boundary is completed from the neighbouring chunk (their overlap guarantees the words are there); the citation check still uses the uncompleted text that lies inside the cited chunk.
- **Insufficient evidence.** Abstain when (A) best passage cosine < 0.12, (B) best sentence cosine < 0.15, (C) the best sentence shares no distinctive question word, or (D) more than half of the question's stems never occur in the guides (also covers "no usable embedding"). The thresholds were chosen by looking at these five questions.
- **Diagnostics (`--diagnose`).** Method, ranked results, HNSW log, prompt, answer, citations, citation check, decision rule, and a hint on whether a failure is in retrieval or generation.

## 2. Benchmark
1200 unit vectors, 32 dimensions (8-dimensional latent structure plus noise, sigma 1.0), 10 queries, k = 10, M = 8, ef_construction = 40, seed 11. Vectors per level: 1200, 139, 12, 2.

| method | ef | mean recall@10 | mean time per query (ms) |
|---|---|---|---|
| exact | - | 1.000 | 0.173 |
| hnsw | 10 | 0.930 | 0.148 |
| hnsw | 50 | 0.990 | 0.364 |

A wider beam raised recall from 0.93 to 0.99 and cost about 2.5x the time. At n = 1200 a vectorised exact scan is as fast as the pure-Python graph walk, so HNSW shows no speed-up here; the benefit would appear with far more vectors. (An earlier run with M = 16 and low noise gave recall 1.0 for every ef, so I made the data harder to show the trade-off.) Ten queries and one seed are a small sample.

Trace of query 0 (ef = 50):
```
entry node 108 (level 3), 1200 vectors
level 3: move 108 -> 881
level 2: move 881 -> 1008
level 1: move 1008 -> 281
level 0: beam search from 281, ef=50, 50 nodes kept
answer nodes:      426 352 797 868 1075 1191 362 1057 281 1157
exact neighbours:  426 352 797 868 1075 1191 362 1057 281 1157
```
For this query HNSW returned the same ten vectors in the same order as the exact search.

## 3. Five RAG cases (exact search, k = 4, chunks 100/20)
| # | type | question | retrieved (cosine) | answer | evidence check | verdict |
|---|---|---|---|---|---|---|
| 1 | direct factual | What does flushed_lsn mean? | lab08/8 (0.23), lab08/9 (0.19), lab05/6, lab08/14 | "flushed_lsn ; log manager ; everything up to here is on stable storage . [2]" | fact "stable storage" in answer; citation lab08/9 valid | supported |
| 2 | paraphrase | Which statistics list the most frequent column values? | lab06/6 (0.24), 06/5 (0.19), lab07/24, lab06/0 | "MCVs (most-common values) record frequent values and their frequencies over all rows. [2]" | fact in answer; citation lab06/5 valid (sentence completed from the next chunk) | supported |
| 3 | two passages | What are MCVs, and what does the master record store? | lab08/13 (0.14), lab02/5, lab06/17, lab06/7 | sentence about starting analysis at the master record's checkpoint [1] | neither "most-common values" nor "last complete checkpoint" in the answer; the MCV and master-record definition chunks are not retrieved | not supported (retrieval failure) |
| 4 | unrelated | What is the boiling point of water at sea level? | lab07/11 (0.17), ... | refusal | rule D: 3 of 5 question words (boil, water, sea) never occur in the guides | correct abstention |
| 5 | misleading premise | Why is the Lab 4 B+ tree stored on disk pages with a write-ahead log? | lab04/23 (0.22), lab03/7, lab07/3, lab04/22 | "The LSM tree has no write-ahead log, so the memtable is lost on a crash; ... [1]" + an unrelated R-tree sentence [4] | Lab 4 says the B+ tree is in memory only; the answer neither says so nor rejects the premise | answered although the premise is unsupported |

Cases 1, 2 and 4 behave as intended. The sentence in case 5 is real text from the guide, so the citation check passes, but the answer is misleading: it talks about the LSM tree and implies a WAL discussion that does not match the question. Citation validity is not the same as an answer being supported.

## 4. k and chunk-size comparison (question 2)
| k | chunks | n | retrieved | fact found |
|---|---|---|---|---|
| 2 | 100/20 | 152 | lab06/6 (0.24), lab06/5 (0.19) | yes |
| 5 | 100/20 | 152 | + lab07/24, lab06/0, lab07/16 (0.15-0.17) | yes |
| 2 | 200/40 | 76 | lab06/3 (0.18), lab07/12 (0.17) | yes |
| 5 | 200/40 | 76 | + lab06/2, lab06/6 (0.12), lab08/10 (0.11) | yes |

The answer sentence is the same in all four settings. With 200/40 the best cosine drops from 0.24 to 0.18 (more unrelated words per chunk), which is close to the thresholds, so larger chunks make the abstention rules more fragile. In both configurations extra passages at larger k are not used by the answer.

## 5. Failure analysis (case 3)
This is a **retrieval** failure: a question with two topics yields one vector, the best passages (cosine 0.14, all four nearly equal) are generic and none holds the MCV definition or the master-record table row, so the generator cannot answer. `--diagnose` shows the flat score list (0.14, 0.14, 0.14, 0.14), a sign that retrieval is unreliable for this query. Splitting multi-part questions into sub-queries would be the natural fix; it is not implemented.

## 6. Limitations
- Cosines of the projected BM25 vectors are low and close together, so thresholds are fragile and were tuned on five questions.
- Extractive answers can attach an irrelevant sentence (case 5) and cannot combine facts.
- Rule D handles totally unrelated questions, but a question that reuses words from the guides can still pass (case 5).
- HNSW gives no speed-up at this size; benchmark = one seed, 10 queries.
- Only my own 15 unit tests were run.
