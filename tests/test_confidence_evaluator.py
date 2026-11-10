import unittest

from app.answer_generation.models import (
    AnswerResult,
    SentenceCandidate
)

from app.answer_generation.confidence_evaluator import (
    ConfidenceEvaluator
)


class TestConfidenceEvaluator(unittest.TestCase):

    def setUp(self):
        self.evaluator = ConfidenceEvaluator()

        self.candidate = SentenceCandidate(
            text="Machine Learning is a subset of Artificial Intelligence.",
            score=0.90,
            query_coverage=1.0,
            chunk_id="chunk_001",
            metadata={"filename": "sample.txt"}
        )

        self.answer = AnswerResult(
            query="What is machine learning?",
            answer=(
                "Machine Learning is a subset of Artificial Intelligence."
            ),
            sentences=[
                "Machine Learning is a subset of Artificial Intelligence."
            ],
            has_answer=True
        )

    def test_high_confidence(self):
        result = self.evaluator.evaluate(
            self.answer,
            [self.candidate]
        )

        self.assertTrue(result.is_confident)
        self.assertAlmostEqual(result.confidence_score, 0.93)

    def test_low_confidence(self):
        candidate = SentenceCandidate(
            text=self.candidate.text,
            score=0.20,
            query_coverage=0.20,
            chunk_id="chunk_001",
            metadata={}
        )

        result = self.evaluator.evaluate(
            self.answer,
            [candidate]
        )

        self.assertFalse(result.is_confident)

    def test_confidence_calculation(self):
        result = self.evaluator.evaluate(
            self.answer,
            [self.candidate]
        )

        self.assertEqual(result.confidence_score, 0.93)

    def test_empty_answer(self):
        answer = AnswerResult(
            query="Unknown question",
            answer="",
            sentences=[],
            has_answer=False
        )

        result = self.evaluator.evaluate(answer, [])

        self.assertFalse(result.is_confident)
        self.assertEqual(result.confidence_score, 0.0)

    def test_unmatched_evidence(self):
        result = self.evaluator.evaluate(
            self.answer,
            []
        )

        self.assertFalse(result.is_confident)
        self.assertEqual(result.confidence_score, 0.0)

    def test_unmatched_answer_sentence(self):
        answer = AnswerResult(
            query="What is machine learning?",
            answer="Unsupported information.",
            sentences=["Unsupported information."],
            has_answer=True
        )

        result = self.evaluator.evaluate(
            answer,
            [self.candidate]
        )

        self.assertFalse(result.is_confident)

    def test_apply_fallback_for_low_confidence(self):
        low_confidence = ConfidenceEvaluator(
            confidence_threshold=0.99
        )

        result = low_confidence.evaluate(
            self.answer,
            [self.candidate]
        )

        final_answer = low_confidence.apply_fallback(
            self.answer,
            result
        )

        self.assertFalse(final_answer.has_answer)
        self.assertEqual(final_answer.sentences, [])
        self.assertEqual(
            final_answer.answer,
            low_confidence.fallback_message
        )

    def test_preserve_confident_answer(self):
        result = self.evaluator.evaluate(
            self.answer,
            [self.candidate]
        )

        final_answer = self.evaluator.apply_fallback(
            self.answer,
            result
        )

        self.assertTrue(final_answer.has_answer)
        self.assertEqual(
            final_answer.answer,
            self.answer.answer
        )

    def test_invalid_threshold(self):
        with self.assertRaises(ValueError):
            ConfidenceEvaluator(confidence_threshold=1.5)

    def test_invalid_candidate_type(self):
        with self.assertRaises(TypeError):
            self.evaluator.evaluate(
                self.answer,
                ["invalid"]
            )

    def test_invalid_candidate_score(self):
        invalid_candidate = SentenceCandidate(
            text=self.candidate.text,
            score=1.5,
            query_coverage=1.0,
            chunk_id="chunk_001",
            metadata={}
        )

        with self.assertRaises(ValueError):
            self.evaluator.evaluate(
                self.answer,
                [invalid_candidate]
            )

    def test_invalid_answer_result(self):
        with self.assertRaises(TypeError):
            self.evaluator.evaluate(
                "invalid",
                [self.candidate]
            )


if __name__ == "__main__":
    unittest.main()