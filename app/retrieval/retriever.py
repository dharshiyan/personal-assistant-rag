from dataclasses import dataclass
from pathlib import Path

import joblib

from app.retrieval.text_tokenizer import tokenize_text


@dataclass(frozen=True)
class RetrievalResult:
    chunk_id: str
    text: str
    metadata: dict
    score: float
    tfidf_score: float
    bm25_score: float


class HybridRetriever:

    def __init__(
        self,
        index_path: str | Path,
        rrf_k: int = 60
    ):
        if rrf_k <= 0:
            raise ValueError("rrf_k must be greater than zero")

        index_path = Path(index_path)

        if not index_path.exists():
            raise FileNotFoundError(
                f"Index not found: {index_path}"
            )

        artifact = joblib.load(index_path)

        if artifact.get("version") != 1:
            raise ValueError("Unsupported index version")

        self.chunks = artifact["chunks"]
        self.vectorizer = artifact["vectorizer"]
        self.tfidf_matrix = artifact["tfidf_matrix"]
        self.bm25_model = artifact["bm25_model"]
        self.rrf_k = rrf_k

    def search(
        self,
        query: str,
        top_k: int = 5
    ) -> list[RetrievalResult]:

        if not isinstance(query, str):
            raise TypeError("Query must be a string")

        if top_k <= 0:
            raise ValueError("top_k must be greater than zero")

        query_tokens = tokenize_text(query)

        if not query_tokens:
            return []

        query_vector = self.vectorizer.transform([query])

        tfidf_scores = (
            self.tfidf_matrix @ query_vector.T
        ).toarray().ravel()

        bm25_scores = self.bm25_model.get_scores(query_tokens)

        # Step 1: Check whether either retrieval method found a match
        if not any(score > 0 for score in tfidf_scores) and not any(
            score != 0 for score in bm25_scores
        ):
            return []

        # Step 2: Identify matching chunks
        candidate_indices = [
            index
            for index in range(len(self.chunks))
            if tfidf_scores[index] > 0 or bm25_scores[index] != 0
        ]

        if not candidate_indices:
            return []

        # Step 3: Rank matching chunks using TF-IDF
        tfidf_ranking = sorted(
            candidate_indices,
            key=lambda index: (-float(tfidf_scores[index]), index)
        )

        # Step 4: Rank matching chunks using BM25
        bm25_ranking = sorted(
            candidate_indices,
            key=lambda index: (-float(bm25_scores[index]), index)
        )

        rrf_scores = {}

        tfidf_ranks = {}
        bm25_ranks = {}

        for rank, index in enumerate(tfidf_ranking, start=1):
            tfidf_ranks[index] = rank
            rrf_scores[index] = (
                1 / (self.rrf_k + rank)
            )

        for rank, index in enumerate(bm25_ranking, start=1):
            bm25_ranks[index] = rank
            rrf_scores[index] = (
                rrf_scores[index]
                + 1 / (self.rrf_k + rank)
            )

        ranked_indices = sorted(
            rrf_scores,
            key=lambda index: (
                -rrf_scores[index],
                index
            )
        )

        results = []

        for index in ranked_indices[:top_k]:

            chunk = self.chunks[index]

            results.append(
                RetrievalResult(
                    chunk_id=chunk["chunk_id"],
                    text=chunk["text"],
                    metadata=chunk.get("metadata", {}),
                    score=rrf_scores[index],
                    tfidf_score=float(tfidf_scores[index]),
                    bm25_score=float(bm25_scores[index])
                )
            )

        return results