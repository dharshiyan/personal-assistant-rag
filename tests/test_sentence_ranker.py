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


    def test_ai_abbreviation_matching(self):
        results = self.ranker.rank(
            "Explain AI",
            self.context
        )
        self.assertTrue(results)
        self.assertIn(
            "Artificial Intelligence",
            results[0].text
        )

    def test_ml_abbreviation_matching(self):
        results = self.ranker.rank(
            "Explain ML",
            self.context
        )
        self.assertTrue(results)
        self.assertIn(
            "Machine Learning",
            results[0].text
        )

    def test_multi_concept_incomplete_sentence_rejected(self):
        results = self.ranker.rank(
            "AI and ML",
            self.context
        )

        # Partial matches may exist, but the complete match
        # must rank above them.
        self.assertGreaterEqual(len(results), 2)

        self.assertEqual(
            results[0].query_coverage,
            1.0
        )

        self.assertEqual(
            results[1].query_coverage,
            0.5
        )


   
    def test_multi_concept_complete_sentence_ranked_first(self):
        results = self.ranker.rank(
            "AI and ML",
            self.context
        )

        self.assertGreater(len(results), 0)

        # The sentence mentioning both concepts must rank first.
        self.assertEqual(
            results[0].query_coverage,
            1.0
        )

        self.assertIn(
            "Machine Learning",
            results[0].text
        )


    def test_cnn_expansion_matching(self):
        context = SimpleNamespace(
            chunks=[
                SimpleNamespace(
                    chunk_id="chunk_cnn",
                    text=(
                        "A convolutional neural network "
                        "is used in image recognition."
                    ),
                    relevance_score=1.0,
                    metadata={}
                )
            ]
        )

        results = self.ranker.rank("Explain CNN", context)

        self.assertTrue(results)
        self.assertEqual(results[0].query_coverage, 1.0)

    def test_nlp_expansion_matching(self):
        context = SimpleNamespace(
            chunks=[
                SimpleNamespace(
                    chunk_id="chunk_nlp",
                    text=(
                        "Natural language processing "
                        "enables computers to process human language."
                    ),
                    relevance_score=1.0,
                    metadata={}
                )
            ]
        )

        results = self.ranker.rank("Explain NLP", context)

        self.assertTrue(results)
        self.assertEqual(results[0].query_coverage, 1.0)


    def test_duplicate_sentences_across_chunks_removed(self):
        sentence = "Machine Learning is a subset of Artificial Intelligence."

        context = SimpleNamespace(
            chunks=[
                SimpleNamespace(
                    chunk_id="chunk_001",
                    text=sentence,
                    relevance_score=0.8,
                    metadata={"filename": "first.txt"}
                ),
                SimpleNamespace(
                    chunk_id="chunk_002",
                    text=sentence,
                    relevance_score=1.0,
                    metadata={"filename": "second.txt"}
                ),
            ]
        )

        results = self.ranker.rank("machine learning", context)

        self.assertEqual(len(results), 1)
        self.assertEqual(results[0].chunk_id, "chunk_002")

    def test_duplicate_sentences_with_different_punctuation_removed(self):
        context = SimpleNamespace(
            chunks=[
                SimpleNamespace(
                    chunk_id="chunk_001",
                    text="Machine Learning is useful for prediction.",
                    relevance_score=0.9,
                    metadata={}
                ),
                SimpleNamespace(
                    chunk_id="chunk_002",
                    text="MACHINE LEARNING is useful for prediction!",
                    relevance_score=0.8,
                    metadata={}
                ),
            ]
        )

        results = self.ranker.rank("machine learning", context)

        self.assertEqual(len(results), 1)
        self.assertEqual(results[0].chunk_id, "chunk_001")

    def test_distinct_sentences_are_preserved(self):
        context = SimpleNamespace(
            chunks=[
                SimpleNamespace(
                    chunk_id="chunk_001",
                    text="Machine Learning is a subset of AI.",
                    relevance_score=1.0,
                    metadata={}
                ),
                SimpleNamespace(
                    chunk_id="chunk_002",
                    text="Machine Learning identifies patterns in data.",
                    relevance_score=0.9,
                    metadata={}
                ),
            ]
        )

        results = self.ranker.rank("machine learning", context)

        self.assertEqual(len(results), 2)

    def test_invalid_min_score_rejected(self):
        for value in (True, -0.1, 1.1, float("nan"), float("inf")):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    SentenceRanker(min_score=value)

    def test_invalid_min_query_coverage_rejected(self):
        for value in (True, -0.1, 1.1, float("nan"), float("inf")):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    SentenceRanker(min_query_coverage=value)


if __name__ == "__main__":
    unittest.main()