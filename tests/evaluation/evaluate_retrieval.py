
import json
from pathlib import Path

from app.retrieval.retriever import HybridRetriever


PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATASET_PATH = (
    PROJECT_ROOT
    / "tests"
    / "evaluation"
    / "retrieval_dataset.json"
)

INDEX_PATH = (
    PROJECT_ROOT
    / "data"
    / "indexes"
    / "hybrid_index.joblib"
)


def evaluate():
    with DATASET_PATH.open("r", encoding="utf-8") as file:
        dataset = json.load(file)

    retriever = HybridRetriever(INDEX_PATH)

    total = 0
    successful = 0
    reciprocal_rank_sum = 0.0

    for case in dataset["cases"]:
        total += 1

        results = retriever.search(
            case["query"],
            top_k=5
        )

        expected_keywords = [
            keyword.casefold()
            for keyword in case["expected_keywords"]
        ]

        matched_rank = None

        for rank, result in enumerate(results, start=1):
            text = result.text.casefold()

            if all(
                keyword in text
                for keyword in expected_keywords
            ):
                matched_rank = rank
                break

        if matched_rank is not None:
            successful += 1
            reciprocal_rank_sum += 1 / matched_rank

        print(f"\nQuery: {case['query']}")
        print(f"Category: {case['category']}")
        print(f"Expected match rank: {matched_rank}")

        if results:
            print("Top result:", results[0].chunk_id)
        else:
            print("No results returned")

    recall_at_5 = successful / total if total else 0.0
    mrr = reciprocal_rank_sum / total if total else 0.0

    print("\n========== EVALUATION ==========")
    print(f"Total queries: {total}")
    print(f"Successful queries: {successful}")
    print(f"Recall@5: {recall_at_5:.4f}")
    print(f"MRR@5: {mrr:.4f}")


if __name__ == "__main__":
    evaluate()
