import unittest
from unittest.mock import Mock

from app.answer_generation.answer_pipeline import AnswerPipeline
from app.answer_generation.models import (
    AnswerResult,
    ConfidenceResult,
    SentenceCandidate,
    SourceAttribution,
)
from app.retrieval.context_selector import ContextSelection


class TestAnswerPipeline(unittest.TestCase):

    def setUp(self):
        self.context = ContextSelection(
            query="What is machine learning?",
            chunks=[],
            total_words=0,
            rejected_count=0,
        )

        self.candidate = SentenceCandidate(
            text="Machine learning is a branch of artificial intelligence.",
            score=0.90,
            query_coverage=1.0,
            chunk_id="chunk-001",
            metadata={"filename": "sample.txt"},
        )

        self.answer = AnswerResult(
            query="What is machine learning?",
            answer="Machine learning is a branch of artificial intelligence.",
            sentences=[
                "Machine learning is a branch of artificial intelligence."
            ],
            has_answer=True,
        )

        self.source = SourceAttribution(
            chunk_id="chunk-001",
            filename="sample.txt",
            metadata={"filename": "sample.txt"},
        )

        self.ranker = Mock()
        self.generator = Mock()
        self.attributor = Mock()
        self.evaluator = Mock()

        self.ranker.rank.return_value = [self.candidate]
        self.generator.generate.return_value = self.answer
        self.evaluator.evaluate.return_value = ConfidenceResult(
            confidence_score=0.93,
            is_confident=True,
            reason="Sufficient supporting evidence.",
        )
        self.evaluator.apply_fallback.return_value = self.answer
        self.attributor.attribute.return_value = [self.source]

        self.pipeline = AnswerPipeline(
            sentence_ranker=self.ranker,
            answer_generator=self.generator,
            source_attributor=self.attributor,
            confidence_evaluator=self.evaluator,
        )

    def test_successful_pipeline(self):
        result = self.pipeline.generate(
            "What is machine learning?",
            self.context,
        )

        self.assertEqual(result.answer_result, self.answer)
        self.assertTrue(result.confidence_result.is_confident)
        self.assertEqual(result.sources, [self.source])
        self.assertEqual(result.candidates, [self.candidate])

    def test_all_stages_are_called(self):
        self.pipeline.generate(
            "What is machine learning?",
            self.context,
        )

        self.ranker.rank.assert_called_once()
        self.generator.generate.assert_called_once()
        self.evaluator.evaluate.assert_called_once()
        self.evaluator.apply_fallback.assert_called_once()
        self.attributor.attribute.assert_called_once()

    def test_fallback_answer_has_no_sources(self):
        fallback = AnswerResult(
            query="Unknown question",
            answer="I couldn't find enough relevant information.",
            sentences=[],
            has_answer=False,
        )

        self.evaluator.evaluate.return_value = ConfidenceResult(
            confidence_score=0.0,
            is_confident=False,
            reason="No answer sentences were generated.",
        )
        self.evaluator.apply_fallback.return_value = fallback
        self.attributor.attribute.return_value = []

        result = self.pipeline.generate(
            "Unknown question",
            self.context,
        )

        self.assertFalse(result.answer_result.has_answer)
        self.assertEqual(result.sources, [])

    def test_empty_query(self):
        with self.assertRaises(ValueError):
            self.pipeline.generate("", self.context)

    def test_invalid_query_type(self):
        with self.assertRaises(TypeError):
            self.pipeline.generate(123, self.context)

    def test_invalid_context(self):
        with self.assertRaises(TypeError):
            self.pipeline.generate(
                "What is machine learning?",
                [],
            )

    def test_invalid_top_k(self):
        with self.assertRaises(ValueError):
            AnswerPipeline(top_k=0)


if __name__ == "__main__":
    unittest.main()