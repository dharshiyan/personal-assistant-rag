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



    def test_answer_matches_selected_sentences_exactly(self):
        result = self.generator.generate(
            "What is machine learning?",
            self.candidates,
        )

        self.assertEqual(
            result.answer,
            " ".join(result.sentences),
        )

    def test_candidate_text_must_be_string(self):
        candidate = SentenceCandidate(
            text=123,
            score=0.9,
            query_coverage=1.0,
            chunk_id="chunk_001",
            metadata={},
        )

        with self.assertRaises(TypeError):
            self.generator.generate("Test query", [candidate])

    def test_empty_candidate_text(self):
        candidate = SentenceCandidate(
            text="   ",
            score=0.9,
            query_coverage=1.0,
            chunk_id="chunk_001",
            metadata={},
        )

        with self.assertRaises(ValueError):
            self.generator.generate("Test query", [candidate])

    def test_invalid_candidate_score(self):
        candidate = SentenceCandidate(
            text="Machine learning is useful.",
            score=float("nan"),
            query_coverage=1.0,
            chunk_id="chunk_001",
            metadata={},
        )

        with self.assertRaises(ValueError):
            self.generator.generate("Test query", [candidate])

    def test_invalid_candidate_query_coverage(self):
        candidate = SentenceCandidate(
            text="Machine learning is useful.",
            score=0.9,
            query_coverage=1.5,
            chunk_id="chunk_001",
            metadata={},
        )

        with self.assertRaises(ValueError):
            self.generator.generate("Test query", [candidate])

    def test_candidate_metadata_must_be_dictionary(self):
        candidate = SentenceCandidate(
            text="Machine learning is useful.",
            score=0.9,
            query_coverage=1.0,
            chunk_id="chunk_001",
            metadata=[],
        )

        with self.assertRaises(TypeError):
            self.generator.generate("Test query", [candidate])

    def test_candidate_chunk_id_cannot_be_empty(self):
        candidate = SentenceCandidate(
            text="Machine learning is useful.",
            score=0.9,
            query_coverage=1.0,
            chunk_id=" ",
            metadata={},
        )

        with self.assertRaises(ValueError):
            self.generator.generate("Test query", [candidate])

    def test_boolean_candidate_score_is_rejected(self):
        candidate = SentenceCandidate(
            text="Machine learning is useful.",
            score=True,
            query_coverage=1.0,
            chunk_id="chunk_001",
            metadata={},
        )

        with self.assertRaises(TypeError):
            self.generator.generate("Test query", [candidate])

    def test_custom_fallback_message(self):
        generator = AnswerGenerator(
            fallback_message="No supporting evidence found."
        )

        result = generator.generate("Unknown query", [])

        self.assertEqual(
            result.answer,
            "No supporting evidence found.",
        )
        self.assertFalse(result.has_answer)

    def test_case_insensitive_duplicate_removal(self):
        candidates = [
            self.candidates[0],
            SentenceCandidate(
                text="MACHINE LEARNING IS A SUBSET OF ARTIFICIAL INTELLIGENCE.",
                score=0.8,
                query_coverage=1.0,
                chunk_id="chunk_002",
                metadata={},
            ),
        ]

        result = self.generator.generate(
            "What is machine learning?",
            candidates,
        )

        self.assertEqual(len(result.sentences), 1)


if __name__ == "__main__":
    unittest.main()