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


    def test_low_score_candidate_is_rejected(self):
        low_score_candidate = SentenceCandidate(
            text="Unrelated information.",
            score=0.20,
            query_coverage=1.0,
            chunk_id="chunk-low-score",
            metadata={"filename": "unrelated.txt"},
        )

        self.ranker.rank.return_value = [
            self.candidate,
            low_score_candidate,
        ]

        result = self.pipeline.generate(
            "What is machine learning?",
            self.context,
        )

        self.assertEqual(result.candidates, [self.candidate])
        self.generator.generate.assert_called_once_with(
            "What is machine learning?",
            [self.candidate],
        )

    def test_low_query_coverage_candidate_is_rejected(self):
        low_coverage_candidate = SentenceCandidate(
            text="Partially related information.",
            score=0.90,
            query_coverage=0.30,
            chunk_id="chunk-low-coverage",
            metadata={"filename": "partial.txt"},
        )

        self.ranker.rank.return_value = [
            self.candidate,
            low_coverage_candidate,
        ]

        result = self.pipeline.generate(
            "What is machine learning?",
            self.context,
        )

        self.assertEqual(result.candidates, [self.candidate])

    def test_all_irrelevant_candidates_are_rejected(self):
        self.ranker.rank.return_value = [
            SentenceCandidate(
                text="Unrelated information.",
                score=0.20,
                query_coverage=0.20,
                chunk_id="chunk-irrelevant",
                metadata={"filename": "unrelated.txt"},
            )
        ]

        result = self.pipeline.generate(
            "What is machine learning?",
            self.context,
        )

        self.assertEqual(result.candidates, [])

        self.generator.generate.assert_called_once_with(
            "What is machine learning?",
            [],
        )

    def test_invalid_candidate_type(self):
        self.ranker.rank.return_value = ["invalid candidate"]

        with self.assertRaises(TypeError):
            self.pipeline.generate(
                "What is machine learning?",
                self.context,
            )

    def test_invalid_candidate_score(self):
        invalid_candidate = SentenceCandidate(
            text="Machine learning information.",
            score=float("nan"),
            query_coverage=1.0,
            chunk_id="chunk-invalid",
            metadata={"filename": "sample.txt"},
        )

        self.ranker.rank.return_value = [invalid_candidate]

        with self.assertRaises(ValueError):
            self.pipeline.generate(
                "What is machine learning?",
                self.context,
            )

    def test_invalid_candidate_query_coverage(self):
        invalid_candidate = SentenceCandidate(
            text="Machine learning information.",
            score=0.90,
            query_coverage=1.5,
            chunk_id="chunk-invalid",
            metadata={"filename": "sample.txt"},
        )

        self.ranker.rank.return_value = [invalid_candidate]

        with self.assertRaises(ValueError):
            self.pipeline.generate(
                "What is machine learning?",
                self.context,
            )

    def test_invalid_candidate_metadata(self):
        invalid_candidate = SentenceCandidate(
            text="Machine learning information.",
            score=0.90,
            query_coverage=1.0,
            chunk_id="chunk-invalid",
            metadata=[],
        )

        self.ranker.rank.return_value = [invalid_candidate]

        with self.assertRaises(TypeError):
            self.pipeline.generate(
                "What is machine learning?",
                self.context,
            )

    def test_invalid_relevance_threshold(self):
        with self.assertRaises(ValueError):
            AnswerPipeline(min_candidate_score=1.5)

    def test_boolean_relevance_threshold(self):
        with self.assertRaises(TypeError):
            AnswerPipeline(min_query_coverage=True)


    def test_missing_attribution_returns_fallback(self):
        self.attributor.attribute.return_value = []

        result = self.pipeline.generate(
            "What is machine learning?",
            self.context,
        )

        self.assertFalse(result.answer_result.has_answer)
        self.assertEqual(result.answer_result.sentences, [])
        self.assertEqual(result.sources, [])
        self.assertFalse(result.confidence_result.is_confident)
        self.assertEqual(result.confidence_result.confidence_score, 0.0)

    def test_attribution_must_cover_every_answer_sentence(self):
        second_candidate = SentenceCandidate(
            text="It allows computers to learn patterns from data.",
            score=0.85,
            query_coverage=1.0,
            chunk_id="chunk-002",
            metadata={"filename": "notes.pdf"},
        )

        two_sentence_answer = AnswerResult(
            query="What is machine learning?",
            answer=(
                "Machine learning is a branch of artificial intelligence. "
                "It allows computers to learn patterns from data."
            ),
            sentences=[
                "Machine learning is a branch of artificial intelligence.",
                "It allows computers to learn patterns from data.",
            ],
            has_answer=True,
        )

        self.ranker.rank.return_value = [
            self.candidate,
            second_candidate,
        ]
        self.generator.generate.return_value = two_sentence_answer
        self.evaluator.apply_fallback.return_value = two_sentence_answer

        # Only the first sentence receives a source.
        self.attributor.attribute.return_value = [self.source]

        result = self.pipeline.generate(
            "What is machine learning?",
            self.context,
        )

        self.assertFalse(result.answer_result.has_answer)
        self.assertEqual(result.sources, [])
        self.assertFalse(result.confidence_result.is_confident)
        

    def test_source_must_match_answer_sentence_candidate(self):
        unrelated_source = SourceAttribution(
            chunk_id="unrelated-chunk",
            filename="unrelated.txt",
            metadata={"filename": "unrelated.txt"},
        )

        self.attributor.attribute.return_value = [unrelated_source]

        result = self.pipeline.generate(
            "What is machine learning?",
            self.context,
        )

        self.assertFalse(result.answer_result.has_answer)
        self.assertEqual(result.sources, [])
        self.assertFalse(result.confidence_result.is_confident)

    def test_complete_attribution_preserves_answer_and_sources(self):
        result = self.pipeline.generate(
            "What is machine learning?",
            self.context,
        )

        self.assertTrue(result.answer_result.has_answer)
        self.assertEqual(result.sources, [self.source])
        self.assertTrue(result.confidence_result.is_confident)


    def test_explicit_contradiction_returns_fallback(self):
        contradictory_candidate = SentenceCandidate(
            text="Machine learning is not a branch of artificial intelligence.",
            score=0.88,
            query_coverage=1.0,
            chunk_id="chunk-002",
            metadata={"filename": "notes.txt"},
        )

        self.ranker.rank.return_value = [
            self.candidate,
            contradictory_candidate,
        ]

        result = self.pipeline.generate(
            "What is machine learning?",
            self.context,
        )

        self.assertFalse(result.answer_result.has_answer)
        self.assertEqual(result.answer_result.sentences, [])
        self.assertEqual(result.sources, [])
        self.assertFalse(result.confidence_result.is_confident)
        self.assertEqual(result.confidence_result.confidence_score, 0.0)
        self.assertIn(
            "Conflicting evidence",
            result.confidence_result.reason,
        )

        # Generation must stop before selecting one side.
        self.generator.generate.assert_not_called()
        self.attributor.attribute.assert_not_called()

    def test_positive_and_negative_claims_detected(self):
        candidates = [
            SentenceCandidate(
                text="The system supports offline processing.",
                score=0.9,
                query_coverage=1.0,
                chunk_id="chunk-001",
                metadata={},
            ),
            SentenceCandidate(
                text="The system does not support offline processing.",
                score=0.85,
                query_coverage=1.0,
                chunk_id="chunk-002",
                metadata={},
            ),
        ]

        self.assertTrue(
            self.pipeline._has_contradictory_evidence(candidates)
        )

    def test_different_claims_are_not_contradictions(self):
        candidates = [
            SentenceCandidate(
                text="The system supports offline processing.",
                score=0.9,
                query_coverage=1.0,
                chunk_id="chunk-001",
                metadata={},
            ),
            SentenceCandidate(
                text="The system supports online processing.",
                score=0.85,
                query_coverage=1.0,
                chunk_id="chunk-002",
                metadata={},
            ),
        ]

        self.assertFalse(
            self.pipeline._has_contradictory_evidence(candidates)
        )

    def test_same_polarity_claims_are_not_contradictions(self):
        candidates = [
            SentenceCandidate(
                text="The system supports offline processing.",
                score=0.9,
                query_coverage=1.0,
                chunk_id="chunk-001",
                metadata={},
            ),
            SentenceCandidate(
                text="The system does support offline processing.",
                score=0.85,
                query_coverage=1.0,
                chunk_id="chunk-002",
                metadata={},
            ),
        ]

        self.assertFalse(
            self.pipeline._has_contradictory_evidence(candidates)
        )

    def test_not_only_is_not_treated_as_negative_claim(self):
        candidates = [
            SentenceCandidate(
                text="The system is not only fast.",
                score=0.9,
                query_coverage=1.0,
                chunk_id="chunk-001",
                metadata={},
            ),
            SentenceCandidate(
                text="The system is fast.",
                score=0.85,
                query_coverage=1.0,
                chunk_id="chunk-002",
                metadata={},
            ),
        ]

        self.assertFalse(
            self.pipeline._has_contradictory_evidence(candidates)
        )


if __name__ == "__main__":
    unittest.main()