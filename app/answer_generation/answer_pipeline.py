import math
import re
from dataclasses import dataclass


from app.retrieval.context_selector import ContextSelection
from app.answer_generation.models import (
    AnswerResult,
    ConfidenceResult,
    SentenceCandidate,
    SourceAttribution,
)
from app.answer_generation.sentence_ranker import SentenceRanker
from app.answer_generation.answer_generator import AnswerGenerator
from app.answer_generation.source_attributor import SourceAttributor
from app.answer_generation.confidence_evaluator import ConfidenceEvaluator


@dataclass
class AnswerPipelineResult:
    answer_result: AnswerResult
    confidence_result: ConfidenceResult
    sources: list[SourceAttribution]
    candidates: list[SentenceCandidate]


class AnswerPipeline:
    NEGATION_WORDS = {
        "not", "never", "no", "cannot", "can't",
        "won't", "don't", "doesn't", "didn't",
        "isn't", "aren't", "wasn't", "weren't",
        "hasn't", "haven't", "hadn't", "without",
    }

    AUXILIARY_WORDS = {
        "do", "does", "did",
        "is", "are", "was", "were",
        "be", "been", "being",
        "has", "have", "had",
        "can", "could", "will", "would",
        "should", "must",
    }
    def __init__(
        self,
        sentence_ranker=None,
        answer_generator=None,
        source_attributor=None,
        confidence_evaluator=None,
        top_k: int = 5,
        min_candidate_score: float = 0.35,
        min_query_coverage: float = 0.50,
    ):
        if (
            not isinstance(top_k, int)
            or isinstance(top_k, bool)
            or top_k < 1
        ):
            raise ValueError("top_k must be a positive integer")

        self._validate_threshold(
            min_candidate_score,
            "min_candidate_score",
        )
        self._validate_threshold(
            min_query_coverage,
            "min_query_coverage",
        )

        self.sentence_ranker = (
            sentence_ranker
            if sentence_ranker is not None
            else SentenceRanker()
        )
        self.answer_generator = (
            answer_generator
            if answer_generator is not None
            else AnswerGenerator()
        )
        self.source_attributor = (
            source_attributor
            if source_attributor is not None
            else SourceAttributor()
        )
        self.confidence_evaluator = (
            confidence_evaluator
            if confidence_evaluator is not None
            else ConfidenceEvaluator()
        )

        self.top_k = top_k
        self.min_candidate_score = min_candidate_score
        self.min_query_coverage = min_query_coverage

    @staticmethod
    def _validate_threshold(value: float, name: str) -> None:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise TypeError(f"{name} must be a numeric value")

        if not math.isfinite(value) or not 0.0 <= value <= 1.0:
            raise ValueError(f"{name} must be between 0.0 and 1.0")

    @staticmethod
    def _normalize_evidence_text(text: str) -> str:
        return " ".join(
            text.casefold().split()
        ).strip().rstrip(".,!?;:")

    @staticmethod
    def _validate_candidate(candidate: SentenceCandidate) -> None:
        if not isinstance(candidate, SentenceCandidate):
            raise TypeError(
                "Every ranked candidate must be a SentenceCandidate"
            )

        if not isinstance(candidate.text, str):
            raise TypeError("Candidate text must be a string")

        if not candidate.text.strip():
            raise ValueError("Candidate text cannot be empty")

        if not isinstance(candidate.chunk_id, str):
            raise TypeError("Candidate chunk_id must be a string")

        if not candidate.chunk_id.strip():
            raise ValueError("Candidate chunk_id cannot be empty")

        if not isinstance(candidate.metadata, dict):
            raise TypeError("Candidate metadata must be a dictionary")

        for field_name, value in (
            ("score", candidate.score),
            ("query_coverage", candidate.query_coverage),
        ):
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise TypeError(
                    f"Candidate {field_name} must be numeric"
                )

            if not math.isfinite(value) or not 0.0 <= value <= 1.0:
                raise ValueError(
                    f"Candidate {field_name} must be between 0.0 and 1.0"
                )

    def _filter_relevant_candidates(
        self,
        candidates: list[SentenceCandidate],
    ) -> list[SentenceCandidate]:
        if not isinstance(candidates, list):
            raise TypeError("Ranker must return a list of candidates")

        relevant_candidates = []

        for candidate in candidates:
            self._validate_candidate(candidate)

            if candidate.score < self.min_candidate_score:
                continue

            if candidate.query_coverage < self.min_query_coverage:
                continue

            relevant_candidates.append(candidate)

        return relevant_candidates


    def _has_complete_attribution(
        self,
        answer_result: AnswerResult,
        candidates: list[SentenceCandidate],
        sources: list[SourceAttribution],
    ) -> bool:
        if not isinstance(answer_result, AnswerResult):
            return False

        if not answer_result.has_answer:
            return not sources and not answer_result.sentences

        if not answer_result.sentences:
            return False

        if not isinstance(sources, list) or not sources:
            return False

        attributed_chunk_ids = set()

        for source in sources:
            if not isinstance(source, SourceAttribution):
                return False

            if (
                not isinstance(source.chunk_id, str)
                or not source.chunk_id.strip()
            ):
                return False

            attributed_chunk_ids.add(source.chunk_id.strip())

        for sentence in answer_result.sentences:
            if not isinstance(sentence, str) or not sentence.strip():
                return False

            normalized_sentence = self._normalize_evidence_text(sentence)

            if not normalized_sentence:
                return False

            matching_chunk_ids = {
                candidate.chunk_id.strip()
                for candidate in candidates
                if self._normalize_evidence_text(candidate.text)
                == normalized_sentence
            }

            if not matching_chunk_ids:
                return False

            if not matching_chunk_ids.intersection(attributed_chunk_ids):
                return False

        return True

    def _create_attribution_fallback(
        self,
        query: str,
    ) -> tuple[AnswerResult, ConfidenceResult]:
        fallback_message = getattr(
            self.answer_generator,
            "fallback_message",
            AnswerGenerator.DEFAULT_FALLBACK,
        )

        if not isinstance(fallback_message, str) or not fallback_message.strip():
            fallback_message = AnswerGenerator.DEFAULT_FALLBACK

        fallback_result = AnswerResult(
            query=query.strip(),
            answer=fallback_message,
            sentences=[],
            has_answer=False,
        )

        confidence_result = ConfidenceResult(
            confidence_score=0.0,
            is_confident=False,
            reason="Answer evidence has incomplete source attribution.",
        )

        return fallback_result, confidence_result


    def generate(
        self,
        query: str,
        context_selection: ContextSelection,
    ) -> AnswerPipelineResult:

        if not isinstance(query, str):
            raise TypeError("Query must be a string")

        if not query.strip():
            raise ValueError("Query cannot be empty")

        if not isinstance(context_selection, ContextSelection):
            raise TypeError("context_selection must be a ContextSelection")

        ranked_candidates = self.sentence_ranker.rank(
            query,
            context_selection,
            top_k=self.top_k,
        )

        candidates = self._filter_relevant_candidates(
            ranked_candidates
        )

        # Reject answers when retrieved evidence contains
        # an explicit positive/negative contradiction.
        if self._has_contradictory_evidence(candidates):
            answer_result, confidence_result = (
                self._create_evidence_conflict_fallback(query)
            )

            return AnswerPipelineResult(
                answer_result=answer_result,
                confidence_result=confidence_result,
                sources=[],
                candidates=candidates,
            )
        
        answer_result = self.answer_generator.generate(
            query,
            candidates,
        )

        confidence_result = self.confidence_evaluator.evaluate(
            answer_result,
            candidates,
        )

        final_answer = self.confidence_evaluator.apply_fallback(
            answer_result,
            confidence_result,
        )

        sources = self.source_attributor.attribute(
            final_answer,
            candidates,
        )

        if not self._has_complete_attribution(
            final_answer,
            candidates,
            sources,
        ):
            final_answer, confidence_result = (
                self._create_attribution_fallback(query)
            )
            sources = []

        return AnswerPipelineResult(
            answer_result=final_answer,
            confidence_result=confidence_result,
            sources=sources,
            candidates=candidates,
        )

    @classmethod
    def _normalize_claim(
        cls,
        sentence: str,
    ) -> tuple[bool, tuple[str, ...]] | None:
        """
        Extract explicit polarity and a conservative normalized claim.

        Returns:
            (is_negative, normalized_claim_tokens)

        Returns None when the statement has insufficient content.
        """

        if not isinstance(sentence, str) or not sentence.strip():
            return None

        text = sentence.casefold()

        # "Not only" does not express a negative claim.
        text = re.sub(r"\bnot\s+only\b", "only", text)

        tokens = re.findall(r"[a-z0-9']+", text)

        is_negative = any(
            token in cls.NEGATION_WORDS
            for token in tokens
        )

        normalized_tokens = []

        for token in tokens:
            if token in cls.NEGATION_WORDS:
                continue

            if token in cls.AUXILIARY_WORDS:
                continue

            # Conservative singular/plural normalization.
            if len(token) > 3 and token.endswith("s"):
                token = token[:-1]

            normalized_tokens.append(token)

        if len(normalized_tokens) < 2:
            return None

        return is_negative, tuple(normalized_tokens)

    @classmethod
    def _has_contradictory_evidence(
        cls,
        candidates: list[SentenceCandidate],
    ) -> bool:
        """
        Detect explicit positive/negative conflicts.

        A conflict is reported only when two statements have
        identical normalized claim tokens and opposite polarity.
        """

        claims = {}

        for candidate in candidates:
            normalized = cls._normalize_claim(candidate.text)

            if normalized is None:
                continue

            is_negative, claim_tokens = normalized

            previous_polarity = claims.get(claim_tokens)

            if (
                previous_polarity is not None
                and previous_polarity != is_negative
            ):
                return True

            claims[claim_tokens] = is_negative

        return False

    def _create_evidence_conflict_fallback(
        self,
        query: str,
    ) -> tuple[AnswerResult, ConfidenceResult]:

        fallback_message = getattr(
            self.answer_generator,
            "fallback_message",
            AnswerGenerator.DEFAULT_FALLBACK,
        )

        if (
            not isinstance(fallback_message, str)
            or not fallback_message.strip()
        ):
            fallback_message = AnswerGenerator.DEFAULT_FALLBACK

        answer_result = AnswerResult(
            query=query.strip(),
            answer=fallback_message,
            sentences=[],
            has_answer=False,
        )

        confidence_result = ConfidenceResult(
            confidence_score=0.0,
            is_confident=False,
            reason=(
                "Conflicting evidence was found in the retrieved "
                "knowledge base."
            ),
        )

        return answer_result, confidence_result