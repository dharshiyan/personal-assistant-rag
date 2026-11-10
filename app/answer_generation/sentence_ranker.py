import re
from app.answer_generation.models import SentenceCandidate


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
        if not 0 <= min_score <= 1:
            raise ValueError("min_score must be between 0 and 1")

        if not 0 <= min_query_coverage <= 1:
            raise ValueError(
                "min_query_coverage must be between 0 and 1"
            )

        self.min_score = min_score
        self.min_query_coverage = min_query_coverage

    @staticmethod
    def _tokenize(text: str) -> list[str]:
        return re.findall(r"\b[a-z0-9]+\b", text.lower())

    def _get_query_keywords(self, query: str) -> set[str]:
        tokens = self._tokenize(query)

        return {
            token for token in tokens
            if token not in self.STOP_WORDS
        }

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

    def _calculate_score(
        self,
        sentence: str,
        query_keywords: set[str],
        chunk_relevance: float
    ) -> tuple[float, float]:

        sentence_tokens = set(self._tokenize(sentence))

        if not query_keywords:
            return 0.0, 0.0

        matched = query_keywords.intersection(sentence_tokens)

        coverage = len(matched) / len(query_keywords)

        # Exact phrase matching
        normalized_sentence = " ".join(
            self._tokenize(sentence)
        )

        normalized_query = " ".join(
            self._tokenize(" ".join(sorted(query_keywords)))
        )

        phrase_match = (
            1.0
            if normalized_query in normalized_sentence
            else 0.0
        )

        # Normalize chunk relevance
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

        if not isinstance(top_k, int) or isinstance(top_k, bool) or top_k < 1:
            raise ValueError("top_k must be a positive integer")

        query_keywords = self._get_query_keywords(query)

        if not query_keywords:
            return []

        candidates = []

        for chunk in context_selection.chunks:

            sentences = self._split_sentences(chunk.text)

            for sentence in sentences:

                score, coverage = self._calculate_score(
                    sentence=sentence,
                    query_keywords=query_keywords,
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

        # Highest relevance first.
        candidates.sort(
            key=lambda item: item.score,
            reverse=True
        )

        return candidates[:top_k]