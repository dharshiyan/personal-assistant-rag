import re

from app.answer_generation.models import (
    AnswerResult,
    SentenceCandidate,
    SourceAttribution
)


class SourceAttributor:

    @staticmethod
    def _normalize(text: str) -> str:
        return re.sub(
            r"\W+",
            " ",
            text.lower()
        ).strip()

    def attribute(
        self,
        answer_result: AnswerResult,
        candidates: list[SentenceCandidate]
    ) -> list[SourceAttribution]:

        if not isinstance(answer_result, AnswerResult):
            raise TypeError(
                "answer_result must be an AnswerResult"
            )

        if not isinstance(candidates, list):
            raise TypeError("Candidates must be a list")

        for candidate in candidates:
            if not isinstance(candidate, SentenceCandidate):
                raise TypeError(
                    "Every candidate must be a SentenceCandidate"
                )

        if not answer_result.has_answer:
            return []

        attributed_sources = {}
        answer_sentences = {
            self._normalize(sentence)
            for sentence in answer_result.sentences
        }

        for candidate in candidates:

            normalized_candidate = self._normalize(
                candidate.text
            )

            if normalized_candidate not in answer_sentences:
                continue

            if candidate.chunk_id in attributed_sources:
                continue

            metadata = dict(candidate.metadata)

            filename = (
                metadata.get("filename")
                or metadata.get("source")
                or "Unknown source"
            )

            attributed_sources[candidate.chunk_id] = (
                SourceAttribution(
                    chunk_id=candidate.chunk_id,
                    filename=str(filename),
                    metadata=metadata
                )
            )

        return list(attributed_sources.values())