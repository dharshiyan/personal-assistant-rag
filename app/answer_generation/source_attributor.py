
from app.answer_generation.models import (
    AnswerResult,
    SentenceCandidate,
    SourceAttribution
)


class SourceAttributor:

    @staticmethod
    def _normalize(text: str) -> str:
        return " ".join(text.casefold().split()).strip().rstrip(".,!?;:")

    @staticmethod
    def _validate_inputs(
        answer_result: AnswerResult,
        candidates: list[SentenceCandidate]
    ) -> None:

        if not isinstance(answer_result, AnswerResult):
            raise TypeError(
                "answer_result must be an AnswerResult"
            )

        if not isinstance(candidates, list):
            raise TypeError("Candidates must be a list")

        if not isinstance(answer_result.has_answer, bool):
            raise TypeError("has_answer must be a boolean")

        if not isinstance(answer_result.sentences, list):
            raise TypeError("Answer sentences must be a list")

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

            if (
                not isinstance(candidate.text, str)
                or not candidate.text.strip()
            ):
                raise ValueError(
                    "Candidate text cannot be empty"
                )

            if (
                not isinstance(candidate.chunk_id, str)
                or not candidate.chunk_id.strip()
            ):
                raise ValueError(
                    "Candidate chunk_id cannot be empty"
                )

            if not isinstance(candidate.metadata, dict):
                raise TypeError(
                    "Candidate metadata must be a dictionary"
                )

    def attribute(
        self,
        answer_result: AnswerResult,
        candidates: list[SentenceCandidate]
    ) -> list[SourceAttribution]:

        self._validate_inputs(answer_result, candidates)

        if not answer_result.has_answer or not answer_result.sentences:
            return []

        # Normalize answer sentences once.
        answer_sentences = {
            self._normalize(sentence)
            for sentence in answer_result.sentences
        }

        answer_sentences.discard("")

        if not answer_sentences:
            return []

        attributed_sources = {}
        
        for candidate in candidates:

            # Skip candidates that do not support the answer.
            normalized_text = self._normalize(candidate.text)

            if normalized_text not in answer_sentences:
                continue

            chunk_id = candidate.chunk_id.strip()

            # One source entry per chunk.
            if chunk_id in attributed_sources:
                continue

            metadata = dict(candidate.metadata)

            filename = (
                metadata.get("filename")
                or metadata.get("source")
                or "Unknown source"
            )

            if not isinstance(filename, str):
                raise TypeError(
                    "Source filename must be a string"
                )

            filename = filename.strip() or "Unknown source"

            attributed_sources[chunk_id] = SourceAttribution(
                chunk_id=chunk_id,
                filename=filename,
                metadata=metadata
            )

        return list(attributed_sources.values())
