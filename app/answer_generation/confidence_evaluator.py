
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
        if (
            isinstance(confidence_threshold, bool)
            or not isinstance(confidence_threshold, (int, float))
        ):
            raise TypeError("confidence_threshold must be numeric")

        if (
            not math.isfinite(confidence_threshold)
            or not 0 <= confidence_threshold <= 1
        ):
            raise ValueError(
                "confidence_threshold must be between 0 and 1"
            )

        if (
            not isinstance(fallback_message, str)
            or not fallback_message.strip()
        ):
            raise ValueError("fallback_message cannot be empty")

        self.confidence_threshold = float(confidence_threshold)
        self.fallback_message = fallback_message.strip()

    @staticmethod
    def _normalize(text: str) -> str:
        return re.sub(r"\W+", " ", text.casefold()).strip()

    @staticmethod
    def _validate_unit_score(value, field_name: str) -> None:
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
        ):
            raise TypeError(f"{field_name} must be numeric")

        if (
            not math.isfinite(value)
            or not 0 <= value <= 1
        ):
            raise ValueError(
                f"{field_name} must be between 0 and 1"
            )

    def _validate_inputs(
        self,
        answer_result: AnswerResult,
        candidates: list[SentenceCandidate]
    ) -> None:

        if not isinstance(answer_result, AnswerResult):
            raise TypeError(
                "answer_result must be an AnswerResult"
            )

        if not isinstance(candidates, list):
            raise TypeError("Candidates must be a list")

        if not isinstance(answer_result.query, str):
            raise TypeError("Answer query must be a string")

        if not isinstance(answer_result.answer, str):
            raise TypeError("Answer must be a string")

        if not isinstance(answer_result.sentences, list):
            raise TypeError("Answer sentences must be a list")

        if not isinstance(answer_result.has_answer, bool):
            raise TypeError("has_answer must be a boolean")

        for sentence in answer_result.sentences:
            if not isinstance(sentence, str):
                raise TypeError(
                    "Every answer sentence must be a string"
                )

            if not sentence.strip():
                raise ValueError(
                    "Answer sentences cannot be empty"
                )

        for candidate in candidates:
            if not isinstance(candidate, SentenceCandidate):
                raise TypeError(
                    "Every candidate must be a SentenceCandidate"
                )

            if not isinstance(candidate.text, str) or not candidate.text.strip():
                raise ValueError(
                    "Candidate text cannot be empty"
                )

            self._validate_unit_score(
                candidate.score,
                "Candidate score"
            )

            self._validate_unit_score(
                candidate.query_coverage,
                "Candidate query coverage"
            )

    def _validate_answer_integrity(
        self,
        answer_result: AnswerResult
    ) -> bool:
        """
        Ensure the complete answer matches its evidence sentences.
        Normalization ignores differences in case and punctuation.
        """

        if not answer_result.answer.strip():
            return False

        if not answer_result.sentences:
            return False

        expected_answer = " ".join(
            sentence.strip()
            for sentence in answer_result.sentences
        )

        return (
            self._normalize(answer_result.answer)
            == self._normalize(expected_answer)
        )

    def evaluate(
        self,
        answer_result: AnswerResult,
        candidates: list[SentenceCandidate]
    ) -> ConfidenceResult:

        self._validate_inputs(answer_result, candidates)

        if not answer_result.has_answer:
            return ConfidenceResult(
                confidence_score=0.0,
                is_confident=False,
                reason="No answer was generated."
            )

        if not answer_result.sentences:
            return ConfidenceResult(
                confidence_score=0.0,
                is_confident=False,
                reason="No answer sentences were generated."
            )

        if not self._validate_answer_integrity(answer_result):
            return ConfidenceResult(
                confidence_score=0.0,
                is_confident=False,
                reason="Answer content does not match its evidence sentences."
            )

        # Preserve the first occurrence because candidates are ranked.
        candidate_lookup = {}

        for candidate in candidates:
            normalized_text = self._normalize(candidate.text)

            if normalized_text:
                candidate_lookup.setdefault(
                    normalized_text,
                    candidate
                )

        matched_candidates = []

        for sentence in answer_result.sentences:
            normalized_sentence = self._normalize(sentence)

            candidate = candidate_lookup.get(
                normalized_sentence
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

        count = len(matched_candidates)

        average_score = sum(
            candidate.score
            for candidate in matched_candidates
        ) / count

        average_coverage = sum(
            candidate.query_coverage
            for candidate in matched_candidates
        ) / count

        confidence = round(
            0.70 * average_score
            + 0.30 * average_coverage,
            6
        )

        is_confident = (
            confidence >= self.confidence_threshold
        )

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
            raise TypeError(
                "answer_result must be an AnswerResult"
            )

        if not isinstance(confidence_result, ConfidenceResult):
            raise TypeError(
                "confidence_result must be a ConfidenceResult"
            )

        self._validate_unit_score(
            confidence_result.confidence_score,
            "Confidence score"
        )

        if not isinstance(confidence_result.is_confident, bool):
            raise TypeError(
                "is_confident must be a boolean"
            )

        if (
            confidence_result.is_confident
            and confidence_result.confidence_score >= self.confidence_threshold
            and answer_result.has_answer
        ):
            return answer_result

        return AnswerResult(
            query=answer_result.query,
            answer=self.fallback_message,
            sentences=[],
            has_answer=False
        )
