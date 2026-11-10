import math
import re

from app.answer_generation.models import (
    AnswerResult,
    SentenceCandidate,
    ConfidenceResult
)


class ConfidenceEvaluator:

    DEFAULT_FALLBACK = (
        "I couldn't find enough relevant information "
        "in the available knowledge base to answer this question."
    )

    def __init__(
        self,
        confidence_threshold: float = 0.55,
        fallback_message: str = DEFAULT_FALLBACK
    ):
        if not isinstance(confidence_threshold, (int, float)):
            raise TypeError("confidence_threshold must be numeric")

        if (
            not math.isfinite(confidence_threshold)
            or not 0 <= confidence_threshold <= 1
        ):
            raise ValueError(
                "confidence_threshold must be between 0 and 1"
            )

        if not isinstance(fallback_message, str) or not fallback_message.strip():
            raise ValueError("fallback_message cannot be empty")

        self.confidence_threshold = float(confidence_threshold)
        self.fallback_message = fallback_message.strip()

    @staticmethod
    def _normalize(text: str) -> str:
        return re.sub(r"\W+", " ", text.lower()).strip()

    def evaluate(
        self,
        answer_result: AnswerResult,
        candidates: list[SentenceCandidate]
    ) -> ConfidenceResult:

        if not isinstance(answer_result, AnswerResult):
            raise TypeError("answer_result must be an AnswerResult")

        if not isinstance(candidates, list):
            raise TypeError("Candidates must be a list")

        for candidate in candidates:
            if not isinstance(candidate, SentenceCandidate):
                raise TypeError(
                    "Every candidate must be a SentenceCandidate"
                )

            if (
                not isinstance(candidate.score, (int, float))
                or not math.isfinite(candidate.score)
                or not 0 <= candidate.score <= 1
            ):
                raise ValueError("Candidate score must be between 0 and 1")

            if (
                not isinstance(candidate.query_coverage, (int, float))
                or not math.isfinite(candidate.query_coverage)
                or not 0 <= candidate.query_coverage <= 1
            ):
                raise ValueError(
                    "Candidate query coverage must be between 0 and 1"
                )

        if not answer_result.has_answer or not answer_result.sentences:
            return ConfidenceResult(
                confidence_score=0.0,
                is_confident=False,
                reason="No answer sentences were generated."
            )

        # Match generated sentences with their ranked candidates.
        candidate_lookup = {
            self._normalize(candidate.text): candidate
            for candidate in candidates
        }

        matched_candidates = []

        for sentence in answer_result.sentences:
            candidate = candidate_lookup.get(
                self._normalize(sentence)
            )

            if candidate is None:
                return ConfidenceResult(
                    confidence_score=0.0,
                    is_confident=False,
                    reason="An answer sentence has no matching evidence."
                )

            matched_candidates.append(candidate)

        if not matched_candidates:
            return ConfidenceResult(
                confidence_score=0.0,
                is_confident=False,
                reason="No supporting evidence was found."
            )

        average_score = sum(
            candidate.score for candidate in matched_candidates
        ) / len(matched_candidates)

        average_coverage = sum(
            candidate.query_coverage
            for candidate in matched_candidates
        ) / len(matched_candidates)

        confidence = (
            0.70 * average_score
            + 0.30 * average_coverage
        )

        confidence = round(confidence, 6)

        is_confident = confidence >= self.confidence_threshold

        reason = (
            "Sufficient supporting evidence."
            if is_confident
            else "Retrieved evidence is insufficient."
        )

        return ConfidenceResult(
            confidence_score=confidence,
            is_confident=is_confident,
            reason=reason
        )

    def apply_fallback(
        self,
        answer_result: AnswerResult,
        confidence_result: ConfidenceResult
    ) -> AnswerResult:

        if not isinstance(answer_result, AnswerResult):
            raise TypeError("answer_result must be an AnswerResult")

        if not isinstance(confidence_result, ConfidenceResult):
            raise TypeError(
                "confidence_result must be a ConfidenceResult"
            )

        if confidence_result.is_confident and answer_result.has_answer:
            return answer_result

        return AnswerResult(
            query=answer_result.query,
            answer=self.fallback_message,
            sentences=[],
            has_answer=False
        )