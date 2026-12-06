# KnowledgeLens - Lab 9 (version 4: random-projection BM25 vectors)

Semantic search and an extractive question-answering assistant over `docs/labNN.md`.
NumPy only; no FAISS, hnswlib, vector database or RAG framework.

## Run
```
pip install -r requirements.txt
python main.py "Which statistics list the most frequent column values?"
python main.py "..." --method hnsw --k 5 --ef 50
python main.py "..." --prompt          # show the full prompt
python main.py "..." --diagnose        # every stage: results, HNSW log, prompt, answer, citations, decision
python main.py "..." --size 200 --overlap 40
python benchmark.py                    # results/benchmark.md
python evaluate_rag.py                 # results/rag_eval.md / .json
python -m unittest -v                  # 15 tests
```

## Files
`search.py` - chunking (`split_documents`), `ProjectedBM25`, `exact_knn`, `ArrayHNSW`
`main.py` - `build`, `ask`, `verify_citations`, `report`, CLI
`benchmark.py`, `evaluate_rag.py`, `rag_questions.json`, `test_search.py`, `results/`, `REPORT.md`
