
import math
import re

from app.answer_generation.models import SentenceCandidate
from app.preprocessing.query_normalizer import ABBREVIATIONS


class SentenceRanker:

    STOP_WORDS = {
        "a", "an", "the", "is", "are", "was", "were",
        "what", "who", "when", "where", "why", "how",
        "does", "do", "did", "can", "could", "would",
        "should", "will", "to", "of", "in", "on", "at",
        "for", "and", "or", "it", "this", "that",
        "explain", "describe", "define", "tell", "me",
        "about", "please"
    }

    def __init__(
        self,
        min_score: float = 0.35,
        min_query_coverage: float = 0.5
    ):
        for name, value in (
            ("min_score", min_score),
            ("min_query_coverage", min_query_coverage),
        ):
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
                or not 0 <= value <= 1
            ):
                raise ValueError(
                    f"{name} must be a finite number between 0 and 1"
                )

        self.min_score = float(min_score)
        self.min_query_coverage = float(min_query_coverage)

        self.abbreviations = {
            key.casefold(): value.casefold()
            for key, value in ABBREVIATIONS.items()
        }

    @staticmethod
    def _tokenize(text: str) -> list[str]:
        return re.findall(r"\b[a-z0-9]+\b", text.casefold())

    @staticmethod
    def _normalize_sentence(sentence: str) -> str:
        """Normalize sentence text for duplicate detection."""
        return " ".join(
            re.findall(r"\b[a-z0-9]+\b", sentence.casefold())
        )

    def _get_query_groups(self, query: str) -> list[tuple[str, ...]]:
        tokens = self._tokenize(query)
        groups = []

        for token in tokens:
            if token in self.STOP_WORDS:
                continue

            expansion = self.abbreviations.get(token)

            if expansion:
                groups.append(
                    (token, *self._tokenize(expansion))
                )
            else:
                groups.append((token,))

        return groups

    @staticmethod
    def _contains_phrase(
        phrase_tokens: tuple[str, ...],
        sentence_tokens: list[str]
    ) -> bool:
        if not phrase_tokens:
            return False

        size = len(phrase_tokens)

        return any(
            tuple(sentence_tokens[index:index + size]) == phrase_tokens
            for index in range(len(sentence_tokens) - size + 1)
        )

    def _calculate_coverage(
        self,
        sentence_tokens: list[str],
        query_groups: list[tuple[str, ...]]
    ) -> float:

        if not query_groups:
            return 0.0

        document_tokens = set(sentence_tokens)
        matched_groups = 0

        for group in query_groups:
            original_token = group[0]
            expansion_tokens = group[1:]

            if original_token in document_tokens:
                matched_groups += 1
                continue

            if (
                expansion_tokens
                and self._contains_phrase(
                    expansion_tokens,
                    sentence_tokens
                )
            ):
                matched_groups += 1

        return matched_groups / len(query_groups)

    def _calculate_score(
        self,
        sentence: str,
        query_groups: list[tuple[str, ...]],
        chunk_relevance: float
    ) -> tuple[float, float]:

        sentence_tokens = self._tokenize(sentence)

        if not query_groups:
            return 0.0, 0.0

        coverage = self._calculate_coverage(
            sentence_tokens,
            query_groups
        )

        original_query_tokens = tuple(
            group[0] for group in query_groups
        )

        phrase_match = (
            1.0
            if self._contains_phrase(
                original_query_tokens,
                sentence_tokens
            )
            else 0.0
        )

        chunk_score = max(
            0.0,
            min(float(chunk_relevance), 1.0)
        )

        score = (
            0.65 * coverage
            + 0.20 * phrase_match
            + 0.15 * chunk_score
        )

        return round(score, 6), round(coverage, 6)

    @staticmethod
    def _split_sentences(text: str) -> list[str]:
        sentences = re.split(
            r"(?<=[.!?])\s+",
            text.strip()
        )

        return [
            sentence.strip()
            for sentence in sentences
            if sentence.strip()
        ]

    @staticmethod
    def _deduplicate_candidates(
        candidates: list[SentenceCandidate]
    ) -> list[SentenceCandidate]:
        """
        Remove repeated sentence evidence.

        Candidates must already be sorted by descending score.
        The highest-ranked occurrence is retained.
        """
        unique_candidates = []
        seen_sentences = set()

        for candidate in candidates:
            normalized = SentenceRanker._normalize_sentence(
                candidate.text
            )

            if not normalized or normalized in seen_sentences:
                continue

            seen_sentences.add(normalized)
            unique_candidates.append(candidate)

        return unique_candidates

    def rank(
        self,
        query: str,
        context_selection,
        top_k: int = 5
    ) -> list[SentenceCandidate]:

        if not isinstance(query, str):
            raise TypeError("Query must be a string")

        if not query.strip():
            raise ValueError("Query cannot be empty")

        if (
            not isinstance(top_k, int)
            or isinstance(top_k, bool)
            or top_k < 1
        ):
            raise ValueError("top_k must be a positive integer")

        query_groups = self._get_query_groups(query)

        if not query_groups:
            return []

        candidates = []

        for chunk in context_selection.chunks:
            sentences = self._split_sentences(chunk.text)

            for sentence in sentences:
                score, coverage = self._calculate_score(
                    sentence=sentence,
                    query_groups=query_groups,
                    chunk_relevance=chunk.relevance_score
                )

                if coverage < self.min_query_coverage:
                    continue

                if score < self.min_score:
                    continue

                candidates.append(
                    SentenceCandidate(
                        text=sentence,
                        score=score,
                        query_coverage=coverage,
                        chunk_id=chunk.chunk_id,
                        metadata=chunk.metadata
                    )
                )

        candidates.sort(
            key=lambda item: item.score,
            reverse=True
        )

        candidates = self._deduplicate_candidates(candidates)

        return candidates[:top_k]
