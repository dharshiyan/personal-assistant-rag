
from dataclasses import dataclass
from typing import Any

from app.retrieval.text_tokenizer import tokenize_text


@dataclass
class SelectedContext:
    chunk_id: str
    text: str
    metadata: dict[str, Any]
    relevance_score: float
    retrieval_score: float
    word_count: int


@dataclass
class ContextSelection:
    query: str
    chunks: list[SelectedContext]
    total_words: int
    rejected_count: int


class ContextSelector:

    DEFAULT_STOP_WORDS = {
        "a", "an", "the", "is", "are", "was", "were",
        "what", "who", "where", "when", "why", "how",
        "which", "do", "does", "did", "can", "could",
        "would", "should", "and", "or", "of", "in",
        "on", "to", "for", "with", "about", "me",
        "my", "i", "it", "this", "that", "explain"
    }

    def __init__(
        self,
        max_chunks: int = 5,
        max_words: int = 1800,
        min_score_ratio: float = 0.35,
        duplicate_threshold: float = 0.85,
        min_query_coverage: float = 0.75
    ):
        if max_chunks <= 0:
            raise ValueError("max_chunks must be greater than zero")

        if max_words <= 0:
            raise ValueError("max_words must be greater than zero")

        if not 0 <= min_score_ratio <= 1:
            raise ValueError("min_score_ratio must be between 0 and 1")

        if not 0 <= duplicate_threshold <= 1:
            raise ValueError("duplicate_threshold must be between 0 and 1")
        
        if not 0 <= min_query_coverage <= 1:
            raise ValueError(
                "min_query_coverage must be between 0 and 1"
            )
        
        self.max_chunks = max_chunks
        self.max_words = max_words
        self.min_score_ratio = min_score_ratio
        self.duplicate_threshold = duplicate_threshold
        self.min_query_coverage = min_query_coverage

    @staticmethod
    def _normalize_score(value: float, maximum: float) -> float:
        if maximum <= 0:
            return 0.0

        return max(0.0, float(value)) / maximum

    def _query_coverage(
        self,
        query_tokens: set[str],
        text: str
    ) -> float:

        if not query_tokens:
            return 0.0

        document_tokens = set(tokenize_text(text))

        matched = query_tokens.intersection(document_tokens)

        return len(matched) / len(query_tokens)

    @staticmethod
    def _jaccard_similarity(text_a: str, text_b: str) -> float:

        tokens_a = set(tokenize_text(text_a))
        tokens_b = set(tokenize_text(text_b))

        if not tokens_a or not tokens_b:
            return 0.0

        intersection = len(tokens_a.intersection(tokens_b))
        union = len(tokens_a.union(tokens_b))

        return intersection / union if union else 0.0

    def _calculate_relevance(
        self,
        result,
        max_rrf: float,
        max_tfidf: float,
        max_bm25: float,
        query_tokens: set[str]
    ) -> float:

        rrf_score = self._normalize_score(
            result.score, max_rrf
        )

        tfidf_score = self._normalize_score(
            result.tfidf_score, max_tfidf
        )

        bm25_score = self._normalize_score(
            result.bm25_score, max_bm25
        )

        coverage = self._query_coverage(
            query_tokens, result.text
        )

        relevance = (
            0.45 * rrf_score
            + 0.30 * tfidf_score
            + 0.15 * bm25_score
            + 0.10 * coverage
        )

        return relevance

    def select(
        self,
        query: str,
        results: list
    ) -> ContextSelection:

        if not isinstance(query, str):
            raise TypeError("Query must be a string")

        if not isinstance(results, list):
            raise TypeError("Results must be a list")

        if not query.strip() or not results:
            return ContextSelection(
                query=query,
                chunks=[],
                total_words=0,
                rejected_count=len(results)
            )

        query_tokens = {
            token
            for token in tokenize_text(query)
            if token not in self.DEFAULT_STOP_WORDS
        }

        if not query_tokens:
            return ContextSelection(
                query=query,
                chunks=[],
                total_words=0,
                rejected_count=len(results)
            )

        max_rrf = max(
            max(0.0, float(result.score))
            for result in results
        )

        max_tfidf = max(
            max(0.0, float(result.tfidf_score))
            for result in results
        )

        max_bm25 = max(
            max(0.0, float(result.bm25_score))
            for result in results
        )

        scored_results = []

        for result in results:

            relevance = self._calculate_relevance(
                result,
                max_rrf,
                max_tfidf,
                max_bm25,
                query_tokens
            )

            scored_results.append((result, relevance))

        scored_results.sort(
            key=lambda item: (
                -item[1],
                item[0].chunk_id
            )
        )

        best_score = scored_results[0][1]

        minimum_score = (
            best_score * self.min_score_ratio
        )

        selected = []
        total_words = 0
        rejected_count = 0

        selected = []
        total_words = 0
        rejected_count = 0

        for position, (result, relevance) in enumerate(scored_results):

            # Stop when the maximum chunk limit is reached
            if len(selected) >= self.max_chunks:
                rejected_count += len(scored_results) - position
                break

            # Calculate query-term coverage
            coverage = self._query_coverage(
                query_tokens,
                result.text
            )

            # Reject insufficient query coverage
            if coverage < self.min_query_coverage:
                rejected_count += 1
                continue

            # Reject weak relevance scores
            if relevance < minimum_score:
                rejected_count += 1
                continue

            word_count = len(result.text.split())

            # Check remaining word budget
            if word_count > self.max_words - total_words:
                rejected_count += 1
                continue

            # Check duplicate content
            is_duplicate = any(
                self._jaccard_similarity(
                    result.text,
                    existing.text
                ) >= self.duplicate_threshold
                for existing in selected
            )

            if is_duplicate:
                rejected_count += 1
                continue

            selected.append(
                SelectedContext(
                    chunk_id=result.chunk_id,
                    text=result.text,
                    metadata=result.metadata,
                    relevance_score=round(relevance, 6),
                    retrieval_score=float(result.score),
                    word_count=word_count
                )
            )

            total_words += word_count

        return ContextSelection(
            query=query,
            chunks=selected,
            total_words=total_words,
            rejected_count=rejected_count
        )

        # Count remaining candidates when the chunk limit is reached
        rejected_count += ( len(scored_results) - 
            len(selected) + rejected_count
        )

        return ContextSelection(
            query=query,
            chunks=selected,
            total_words=total_words,
            rejected_count=rejected_count
        )
