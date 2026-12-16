
import json
import os
from pathlib import Path

import joblib
import numpy as np
from rank_bm25 import BM25Okapi
from sklearn.feature_extraction.text import TfidfVectorizer

from app.retrieval.text_tokenizer import tokenize_text


class HybridIndexBuilder:

    def __init__(self):
        self.vectorizer = TfidfVectorizer(
            tokenizer=tokenize_text,
            token_pattern=None,
            lowercase=False,
            ngram_range=(1, 2),
            sublinear_tf=True,
            dtype=np.float32
        )

    @staticmethod
    def load_chunks(chunks_path: str | Path) -> list[dict]:
        chunks_path = Path(chunks_path)

        if not chunks_path.exists():
            raise FileNotFoundError(
                f"Chunks file not found: {chunks_path}"
            )

        chunks = []

        with chunks_path.open("r", encoding="utf-8") as file:
            for line_number, line in enumerate(file, start=1):

                if not line.strip():
                    continue

                try:
                    chunk = json.loads(line)
                except json.JSONDecodeError as error:
                    raise ValueError(
                        f"Invalid JSON at line {line_number}"
                    ) from error

                if not isinstance(chunk, dict):
                    raise ValueError(
                        f"Invalid chunk structure at line {line_number}"
                    )

                if not isinstance(chunk.get("chunk_id"), str):
                    raise ValueError(
                        f"Missing chunk_id at line {line_number}"
                    )

                if not isinstance(chunk.get("text"), str):
                    raise ValueError(
                        f"Missing or invalid text at line {line_number}"
                    )

                if not chunk["chunk_id"].strip():
                    raise ValueError(
                        f"Empty chunk_id at line {line_number}"
                    )

                if not chunk["text"].strip():
                    continue

                chunks.append(chunk)

        if not chunks:
            raise ValueError("No valid text chunks found")

        chunk_ids = [chunk["chunk_id"] for chunk in chunks]

        if len(chunk_ids) != len(set(chunk_ids)):
            raise ValueError("Duplicate chunk IDs found")

        return chunks

    def build_index(
        self,
        chunks_path: str | Path,
        index_path: str | Path
    ) -> dict:

        chunks = self.load_chunks(chunks_path)

        # Headings are already preserved in chunk text.
        # Index the complete text without changing answer content.
        texts = [chunk["text"] for chunk in chunks]

        tokenized_corpus = [
            tokenize_text(text)
            for text in texts
        ]

        valid_indices = [
            index
            for index, tokens in enumerate(tokenized_corpus)
            if tokens
        ]

        if not valid_indices:
            raise ValueError("No searchable tokens found in chunks")

        chunks = [chunks[index] for index in valid_indices]
        texts = [texts[index] for index in valid_indices]
        tokenized_corpus = [
            tokenized_corpus[index]
            for index in valid_indices
        ]

        tfidf_matrix = self.vectorizer.fit_transform(texts)

        bm25_model = BM25Okapi(tokenized_corpus)

        artifact = {
            "version": 1,
            "chunks": chunks,
            "vectorizer": self.vectorizer,
            "tfidf_matrix": tfidf_matrix,
            "bm25_model": bm25_model,
            "document_count": len(chunks)
        }

        index_path = Path(index_path)
        index_path.parent.mkdir(parents=True, exist_ok=True)

        temporary_path = index_path.with_suffix(
            index_path.suffix + ".tmp"
        )

        try:
            joblib.dump(artifact, temporary_path)
            os.replace(temporary_path, index_path)
        finally:
            if temporary_path.exists():
                temporary_path.unlink()

        return {
            "total_chunks_indexed": len(chunks),
            "tfidf_features": len(
                self.vectorizer.get_feature_names_out()
            ),
            "index_path": str(index_path.resolve())
        }


if __name__ == "__main__":

    project_root = Path(__file__).resolve().parents[2]

    chunks_file = (
        project_root / "data" / "processed" / "chunks.jsonl"
    )

    index_file = (
        project_root / "data" / "indexes" / "hybrid_index.joblib"
    )

    builder = HybridIndexBuilder()

    report = builder.build_index(
        chunks_path=chunks_file,
        index_path=index_file
    )

    print("\nHybrid Index Building Report")
    print("-" * 40)

    for key, value in report.items():
        print(f"{key}: {value}")
