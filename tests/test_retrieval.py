import json
import tempfile
import unittest

from pathlib import Path

from app.retrieval.index_builder import HybridIndexBuilder
from app.retrieval.retriever import HybridRetriever
from app.retrieval.text_tokenizer import tokenize_text


class TestHybridRetrieval(unittest.TestCase):

    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.root = Path(self.temp_dir.name)

        self.chunks_file = self.root / "chunks.jsonl"
        self.index_file = self.root / "hybrid_index.joblib"

        self.chunks = [
            {
                "chunk_id": "chunk_1",
                "doc_id": "doc_1",
                "text": "Machine learning is a branch of artificial intelligence.",
                "metadata": {"filename": "ml.txt"}
            },
            {
                "chunk_id": "chunk_2",
                "doc_id": "doc_2",
                "text": "Deep learning uses neural networks for complex tasks.",
                "metadata": {"filename": "dl.txt"}
            },
            {
                "chunk_id": "chunk_3",
                "doc_id": "doc_3",
                "text": "Python is a programming language used in data science.",
                "metadata": {"filename": "python.txt"}
            }
        ]

        with self.chunks_file.open("w", encoding="utf-8") as file:
            for chunk in self.chunks:
                file.write(json.dumps(chunk) + "\n")

        builder = HybridIndexBuilder()
        builder.build_index(self.chunks_file, self.index_file)

        self.retriever = HybridRetriever(self.index_file)

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_tokenization(self):
        self.assertEqual(
            tokenize_text("Machine Learning 2026"),
            ["machine", "learning", "2026"]
        )

    def test_index_creation(self):
        self.assertTrue(self.index_file.exists())

    def test_relevant_retrieval(self):
        results = self.retriever.search(
            "machine learning",
            top_k=3
        )

        self.assertGreater(len(results), 0)
        self.assertEqual(results[0].chunk_id, "chunk_1")

    def test_top_k_limit(self):
        results = self.retriever.search(
            "learning",
            top_k=1
        )

        self.assertLessEqual(len(results), 1)

    def test_metadata_retrieval(self):
        results = self.retriever.search("machine learning")

        self.assertEqual(
            results[0].metadata["filename"],
            "ml.txt"
        )

    def test_empty_query(self):
        results = self.retriever.search("   ")
        self.assertEqual(results, [])

    def test_unmatched_query(self):
        results = self.retriever.search(
            "xyzqwerty123"
        )

        self.assertEqual(results, [])

    def test_invalid_top_k(self):
        with self.assertRaises(ValueError):
            self.retriever.search("machine learning", top_k=0)

    def test_invalid_query(self):
        with self.assertRaises(TypeError):
            self.retriever.search(None)

    def test_missing_index(self):
        with self.assertRaises(FileNotFoundError):
            HybridRetriever(self.root / "missing.joblib")

    def test_invalid_chunk_file(self):
        invalid_file = self.root / "invalid.jsonl"
        invalid_file.write_text("{invalid json}\n", encoding="utf-8")

        with self.assertRaises(ValueError):
            HybridIndexBuilder.load_chunks(invalid_file)


if __name__ == "__main__":
    unittest.main(verbosity=2)