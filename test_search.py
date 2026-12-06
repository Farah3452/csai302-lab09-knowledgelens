"""Tests for KnowledgeLens v4. Run: python -m unittest -v"""
import unittest

import numpy as np

import main
from search import ArrayHNSW, ProjectedBM25, exact_knn, split_documents


class ExactKnnTest(unittest.TestCase):
    def test_orders_by_cosine_then_row(self):
        got = exact_knn([[0, 2], [4, 0], [1, 1], [2, 0]], [1, 0], 4)
        self.assertEqual([i for i, _ in got], [1, 3, 2, 0])
        self.assertAlmostEqual(got[2][1], 2 ** -0.5)

    def test_zero_rows_and_zero_query_score_zero(self):
        self.assertEqual([s for _, s in exact_knn([[0, 0], [1, 0]], [1, 0], 2)], [1.0, 0.0])
        self.assertEqual({s for _, s in exact_knn([[1, 2]], [0, 0], 1)}, {0.0})


class HnswTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.x = np.random.default_rng(8).normal(size=(350, 16))
        cls.g = ArrayHNSW(cls.x, M=6, ef_construction=50, seed=5)
        cls.u = cls.x / np.linalg.norm(cls.x, axis=1, keepdims=True)

    def test_structure(self):
        self.assertEqual(len(self.g.present[0]), 350)
        self.assertTrue(all(self.g.present[l + 1] <= self.g.present[l] for l in range(self.g.top)))
        for l, table in enumerate(self.g.nbrs):
            for node in self.g.present[l]:
                row = [int(j) for j in table[node] if j >= 0]
                self.assertEqual(len(row), len(set(row)))
                self.assertNotIn(node, row)

    def test_returns_k_distinct_even_if_ef_is_smaller(self):
        for ef in (1, 4, 40):
            res = self.g.search(self.u[11], k=7, ef=ef)
            self.assertEqual(len({i for i, _ in res}), 7)
            self.assertEqual(res[0][0], 11)

    def test_recall_with_large_ef(self):
        qs = np.random.default_rng(1).normal(size=(20, 16))
        ok = sum(len({i for i, _ in self.g.search(q, 10, 120)} & {i for i, _ in exact_knn(self.u, q, 10)}) for q in qs)
        self.assertGreaterEqual(ok / 200, 0.9)

    def test_seeded_levels_and_zero_query(self):
        again = ArrayHNSW(self.x, M=6, ef_construction=50, seed=5)
        self.assertTrue((again.level == self.g.level).all())
        self.assertEqual(self.g.search(np.zeros(16), 3, 10), [])


class ChunkTest(unittest.TestCase):
    def test_windows_overlap_by_exactly_the_requested_words(self):
        chunks = [c for c in split_documents("docs", 50, 10) if c["source"] == "docs/lab02.md"]
        for a, b in zip(chunks, chunks[1:]):
            self.assertEqual(a["text"].split()[-10:], b["text"].split()[:10])
        self.assertTrue(all(0 < len(c["text"].split()) <= 50 for c in chunks))

    def test_fields_unique_ids_and_validation(self):
        chunks = split_documents("docs", 100, 20)
        self.assertEqual(len({c["id"] for c in chunks}), len(chunks))
        self.assertTrue(all(c["source"] and c["heading"] and c["text"].strip() for c in chunks))
        for size, ov in ((10, 10), (0, 0), (10, -2)):
            with self.assertRaises(ValueError):
                split_documents("docs", size, ov)

    def test_chunk_size_changes_chunk_count(self):
        self.assertLess(len(split_documents("docs", 200, 40)), len(split_documents("docs", 100, 20)))


class RagTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.st = main.build()

    def test_citations_are_valid_and_cover_the_answer(self):
        for method in ("exact", "hnsw"):
            a = main.ask(self.st, "Which statistics list the most frequent column values?", 4, method)
            self.assertFalse(a["refused"])
            self.assertEqual(main.verify_citations(a), [])
            self.assertIn("most-common values", a["answer"])

    def test_broken_citation_is_caught(self):
        a = main.ask(self.st, "Which statistics list the most frequent column values?")
        a["citations"][0]["ref"] = 12
        self.assertTrue(main.verify_citations(a))

    def test_sentence_edges_are_repaired_but_citation_stays_in_chunk(self):
        a = main.ask(self.st, "Which statistics list the most frequent column values?")
        self.assertTrue(a["answer"].split(" [")[0].endswith("."))
        self.assertIn(a["citations"][0]["sentence"], next(h["text"] for h in a["hits"] if h["rank"] == a["citations"][0]["ref"]))

    def test_abstains_for_unrelated_and_for_each_threshold(self):
        self.assertTrue(main.ask(self.st, "What is the boiling point of water at sea level?")["refused"])
        q = "Which statistics list the most frequent column values?"
        self.assertTrue(main.ask(self.st, q, min_score=0.9)["refused"])
        self.assertTrue(main.ask(self.st, q, min_sentence=0.99)["refused"])

    def test_unusable_question_diagnose_mode(self):
        a = main.ask(self.st, "xqz qqq")
        self.assertTrue(a["refused"] and a["hits"] == [])
        self.assertIn("no usable embedding", main.report(a))

    def test_projection_keeps_related_texts_closer(self):
        m = ProjectedBM25(dim=128).fit(["buffer pool hit ratio", "page encryption nonce tag", "buffer hit ratio policy"])
        a, b, c = (m.vector(t) for t in ("buffer hit ratio", "buffer pool hit ratio", "page encryption nonce tag"))
        self.assertGreater(a @ b, a @ c)


if __name__ == "__main__":
    unittest.main()
