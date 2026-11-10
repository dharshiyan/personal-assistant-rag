import unittest

from app.answer_generation.models import SentenceCandidate
from app.answer_generation.answer_generator import AnswerGenerator


class TestAnswerGenerator(unittest.TestCase):

    def setUp(self):
        self.generator = AnswerGenerator()

        self.candidates = [
            SentenceCandidate(
                text="Machine Learning is a subset of Artificial Intelligence.",
                score=1.0,
                query_coverage=1.0,
                chunk_id="chunk_001",
                metadata={"filename": "sample.txt"}
            ),
            SentenceCandidate(
                text="It allows computers to learn patterns from data.",
                score=0.85,
                query_coverage=1.0,
                chunk_id="chunk_001",
                metadata={"filename": "sample.txt"}
            ),
            SentenceCandidate(
                text="Deep Learning uses artificial neural networks.",
                score=0.70,
                query_coverage=0.5,
                chunk_id="chunk_001",
                metadata={"filename": "sample.txt"}
            )
        ]

    def test_generate_answer(self):
        result = self.generator.generate(
            "What is machine learning?",
            self.candidates
        )

        self.assertTrue(result.has_answer)
        self.assertGreater(len(result.answer), 0)

    def test_answer_uses_ranked_sentences(self):
        result = self.generator.generate(
            "What is machine learning?",
            self.candidates
        )

        self.assertEqual(
            result.sentences[0],
            self.candidates[0].text
        )

    def test_max_sentence_limit(self):
        generator = AnswerGenerator(max_sentences=2)

        result = generator.generate(
            "What is machine learning?",
            self.candidates
        )

        self.assertEqual(len(result.sentences), 2)

    def test_empty_candidates(self):
        result = self.generator.generate(
            "What is machine learning?",
            []
        )

        self.assertFalse(result.has_answer)
        self.assertEqual(result.sentences, [])
        self.assertEqual(
            result.answer,
            self.generator.fallback_message
        )

    def test_duplicate_removal(self):
        candidates = [
            self.candidates[0],
            SentenceCandidate(
                text="machine learning is a subset of artificial intelligence!",
                score=0.8,
                query_coverage=1.0,
                chunk_id="chunk_002",
                metadata={}
            )
        ]

        result = self.generator.generate(
            "What is machine learning?",
            candidates
        )

        self.assertEqual(len(result.sentences), 1)

    def test_invalid_query(self):
        with self.assertRaises(TypeError):
            self.generator.generate(None, [])

    def test_empty_query(self):
        with self.assertRaises(ValueError):
            self.generator.generate("", [])

    def test_invalid_candidates(self):
        with self.assertRaises(TypeError):
            self.generator.generate(
                "What is machine learning?",
                "invalid"
            )

    def test_invalid_candidate_type(self):
        with self.assertRaises(TypeError):
            self.generator.generate(
                "What is machine learning?",
                ["invalid candidate"]
            )

    def test_invalid_configuration(self):
        with self.assertRaises(ValueError):
            AnswerGenerator(max_sentences=0)


if __name__ == "__main__":
    unittest.main()