N=1200, dim=32, queries=10, k=10, M=8, ef_construction=40, seed=11
vectors per level (0..top): [1200, 139, 12, 2]

| method | ef | mean recall@10 | mean time per query (ms) |
|---|---|---|---|
| exact | - | 1.000 | 0.173 |
| hnsw | 10 | 0.930 | 0.148 |
| hnsw | 50 | 0.990 | 0.364 |

Trace of query 0 (ef=50):
    entry node 108 (level 3), 1200 vectors
    level 3: move 108 -> 881
    level 2: move 881 -> 1008
    level 1: move 1008 -> 281
    level 0: beam search from 281, ef=50, 50 nodes kept
    answer nodes: 426 352 797 868 1075 1191 362 1057 281 1157
    exact neighbours: 426 352 797 868 1075 1191 362 1057 281 1157
