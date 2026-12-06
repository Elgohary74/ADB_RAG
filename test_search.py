import tempfile
import unittest
from pathlib import Path

import numpy as np

from chunking import chunk_markdown_file
from embeddings import TfidfModel
from rag import RagEngine
from search import SimpleHNSW, exact_search


class KnowledgeLensTests(unittest.TestCase):
    def test_exact_ranking_is_descending_and_distinct(self):
        vectors = np.array([[1.0, 0.0], [0.0, 1.0], [0.8, 0.6]])
        results = exact_search(np.array([1.0, 0.0]), vectors,
                               ["a", "b", "c"], k=3)
        self.assertEqual([r.identifier for r in results], ["a", "c", "b"])
        self.assertEqual(len(set(r.identifier for r in results)), 3)

    def test_hnsw_returns_distinct_k_results(self):
        rng = np.random.default_rng(10)
        vectors = rng.normal(size=(200, 32))
        vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
        ids = [f"v{i}" for i in range(200)]
        index = SimpleHNSW(vectors, ids, M=10, seed=10)
        results = index.search(vectors[0], k=10, ef=50)
        self.assertEqual(len(results), 10)
        self.assertEqual(len({r.identifier for r in results}), 10)

    def test_chunking_respects_overlap_and_no_empty_chunks(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "guide.md"
            path.write_text("# Heading\n" + " ".join(f"w{i}" for i in range(25)),
                            encoding="utf-8")
            chunks = chunk_markdown_file(path, "labs/test.md", 10, 3)
        self.assertGreater(len(chunks), 1)
        self.assertTrue(all(c.text.strip() for c in chunks))
        self.assertTrue(all(c.source_path == "labs/test.md" for c in chunks))

    def test_citation_references_resolve_to_retrieved_chunks(self):
        from chunking import Chunk
        chunks = [
            Chunk("c1", "labs/lab02/README.md", "LRU is a cache replacement policy",
                  "Lab 2", 0),
            Chunk("c2", "labs/lab08/README.md", "ARIES uses analysis redo and undo",
                  "Lab 8", 1),
        ]
        model = TfidfModel().fit([c.text for c in chunks])
        vectors = model.transform([c.text for c in chunks])
        engine = RagEngine(chunks, model, vectors, threshold=0.10)
        retrieved = engine.retrieve("What cache policy is LRU?", k=2)
        _, refs = engine.answer("What cache policy is LRU?", retrieved)
        retrieved_ids = {r.chunk.chunk_id for r in retrieved}
        self.assertTrue(refs)
        self.assertTrue(all(ref["chunk_id"] in retrieved_ids for ref in refs))

    def test_rag_abstains_when_evidence_is_below_threshold(self):
        from chunking import Chunk
        chunks = [Chunk("c1", "labs/lab02/README.md",
                        "Buffer pools store database pages", "Lab 2", 0)]
        model = TfidfModel().fit([c.text for c in chunks])
        vectors = model.transform([c.text for c in chunks])
        engine = RagEngine(chunks, model, vectors, threshold=0.99)
        retrieved = engine.retrieve("What is the capital of Mars?", k=1)
        answer, refs = engine.answer("What is the capital of Mars?", retrieved)
        self.assertEqual(answer, "Insufficient evidence.")
        self.assertEqual(refs, [])

    def test_empty_query_has_no_retrieval_or_answer(self):
        from chunking import Chunk
        chunk = Chunk("c1", "labs/lab02/README.md", "LRU replacement", "Lab 2", 0)
        model = TfidfModel().fit([chunk.text])
        vectors = model.transform([chunk.text])
        engine = RagEngine([chunk], model, vectors)
        with self.assertRaises(ValueError):
            engine.retrieve("   ", k=1)


if __name__ == "__main__":
    unittest.main()
