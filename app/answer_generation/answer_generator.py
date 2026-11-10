import re

from app.answer_generation.models import (
    AnswerResult,
    SentenceCandidate
)


class AnswerGenerator:

    DEFAULT_FALLBACK = (
        "I couldn't find enough relevant information "
        "in the available knowledge base to answer this question."
    )

    def __init__(
        self,
        max_sentences: int = 3,
        fallback_message: str = DEFAULT_FALLBACK
    ):
        if (
            not isinstance(max_sentences, int)
            or isinstance(max_sentences, bool)
            or max_sentences < 1
        ):
            raise ValueError(
                "max_sentences must be a positive integer"
            )

        if not isinstance(fallback_message, str) or not fallback_message.strip():
            raise ValueError("fallback_message cannot be empty")

        self.max_sentences = max_sentences
        self.fallback_message = fallback_message.strip()

    @staticmethod
    def _normalize_sentence(sentence: str) -> str:
        return re.sub(
            r"\W+",
            " ",
            sentence.lower()
        ).strip()

    def generate(
        self,
        query: str,
        candidates: list[SentenceCandidate]
    ) -> AnswerResult:

        if not isinstance(query, str):
            raise TypeError("Query must be a string")

        if not query.strip():
            raise ValueError("Query cannot be empty")

        if not isinstance(candidates, list):
            raise TypeError("Candidates must be a list")

        for candidate in candidates:
            if not isinstance(candidate, SentenceCandidate):
                raise TypeError(
                    "Every candidate must be a SentenceCandidate"
                )

        selected_sentences = []
        seen_sentences = set()

        # Candidates are already ranked by Stage 6.1.
        for candidate in candidates:

            sentence = candidate.text.strip()

            if not sentence:
                continue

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
                has_answer=False
            )

        answer = " ".join(selected_sentences)

        return AnswerResult(
            query=query.strip(),
            answer=answer,
            sentences=selected_sentences,
            has_answer=True
        )