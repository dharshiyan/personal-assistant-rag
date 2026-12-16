
import math
import re

from app.answer_generation.models import (
    AnswerResult,
    SentenceCandidate,
)


class AnswerGenerator:

    DEFAULT_FALLBACK = (
        "I couldn't find enough relevant information "
        "in the available knowledge base to answer this question."
    )

    def __init__(
        self,
        max_sentences: int = 3,
        fallback_message: str = DEFAULT_FALLBACK,
    ):
        if (
            not isinstance(max_sentences, int)
            or isinstance(max_sentences, bool)
            or max_sentences < 1
        ):
            raise ValueError(
                "max_sentences must be a positive integer"
            )

        if not isinstance(fallback_message, str):
            raise ValueError("fallback_message must be a string")

        if not fallback_message.strip():
            raise ValueError("fallback_message cannot be empty")

        self.max_sentences = max_sentences
        self.fallback_message = fallback_message.strip()

    @staticmethod
    def _normalize_sentence(sentence: str) -> str:
        return re.sub(
            r"\W+",
            " ",
            sentence.casefold(),
        ).strip()

    @staticmethod
    def _validate_candidate(candidate: SentenceCandidate) -> None:
        if not isinstance(candidate, SentenceCandidate):
            raise TypeError(
                "Every candidate must be a SentenceCandidate"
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

    def generate(
        self,
        query: str,
        candidates: list[SentenceCandidate],
    ) -> AnswerResult:

        if not isinstance(query, str):
            raise TypeError("Query must be a string")

        if not query.strip():
            raise ValueError("Query cannot be empty")

        if not isinstance(candidates, list):
            raise TypeError("Candidates must be a list")

        selected_sentences = []
        seen_sentences = set()

        # Validate candidates and preserve their existing ranking order.
        for candidate in candidates:

            self._validate_candidate(candidate)

            sentence = candidate.text.strip()
            normalized = self._normalize_sentence(sentence)

            if not normalized or normalized in seen_sentences:
                continue

            seen_sentences.add(normalized)
            selected_sentences.append(sentence)

            if len(selected_sentences) >= self.max_sentences:
                break

        if not selected_sentences:
            return AnswerResult(
                query=query.strip(),
                answer=self.fallback_message,
                sentences=[],
                has_answer=False,
            )

        # The answer is constructed exclusively from selected evidence.
        answer = " ".join(selected_sentences)

        return AnswerResult(
            query=query.strip(),
            answer=answer,
            sentences=selected_sentences,
            has_answer=True,
        )
