import unittest
from types import SimpleNamespace

from app.answer_generation.sentence_ranker import SentenceRanker


class TestSentenceRanker(unittest.TestCase):

    def setUp(self):
        self.ranker = SentenceRanker()

        self.context = SimpleNamespace(
            chunks=[
                SimpleNamespace(
                    chunk_id="chunk_001",
                    text=(
                        "Artificial Intelligence is a branch "
                        "of computer science. "
                        "Machine Learning is a subset of "
                        "Artificial Intelligence. "
                        "It allows computers to learn patterns "
                        "from data. "
                        "Deep Learning uses artificial "
                        "neural networks."
                    ),
                    relevance_score=1.0,
                    metadata={"filename": "sample.txt"}
                )
            ]
        )

    def test_relevant_sentence_ranking(self):
        results = self.ranker.rank(
            "What is machine learning?",
            self.context
        )

        self.assertGreater(len(results), 0)

        self.assertIn(
            "Machine Learning is a subset",
            results[0].text
        )

    def test_query_coverage(self):
        results = self.ranker.rank(
            "machine learning",
            self.context
        )

        self.assertEqual(
            results[0].query_coverage,
            1.0
        )

    def test_top_k_limit(self):
        results = self.ranker.rank(
            "machine learning",
            self.context,
            top_k=1
        )

        self.assertLessEqual(len(results), 1)

    def test_empty_query(self):
        with self.assertRaises(ValueError):
            self.ranker.rank("", self.context)

    def test_invalid_query(self):
        with self.assertRaises(TypeError):
            self.ranker.rank(None, self.context)

    def test_invalid_top_k(self):
        with self.assertRaises(ValueError):
            self.ranker.rank(
                "machine learning",
                self.context,
                top_k=0
            )

    def test_no_matching_context(self):
        results = self.ranker.rank(
            "quantum computing",
            self.context
        )

        self.assertEqual(results, [])

    def test_empty_context(self):
        empty_context = SimpleNamespace(chunks=[])

        results = self.ranker.rank(
            "machine learning",
            empty_context
        )

        self.assertEqual(results, [])


if __name__ == "__main__":
    unittest.main()