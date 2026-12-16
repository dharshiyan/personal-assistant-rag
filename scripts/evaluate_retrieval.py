import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from app.retrieval.retriever import HybridRetriever

INDEX_PATH = "data/indexes/hybrid_index.joblib"
TOP_K = 5

# Expected relevant (filename, chunk_index) pairs.
EVALUATION_SET = [
    ("What is artificial intelligence?", {("ai_ml_data_science_knowledge.txt", 0), ("sample.txt", 0)}),
    ("How is machine learning related to artificial intelligence?", {("ai_ml_data_science_knowledge.txt", 0), ("sample.txt", 0)}),
    ("Explain the data science lifecycle.", {("ai_ml_data_science_knowledge.txt", 0)}),
    ("How does supervised learning use labeled data?", {("ai_ml_data_science_knowledge.txt", 1)}),
    ("What is the difference between classification and regression?", {("ai_ml_data_science_knowledge.txt", 1), ("ai_ml_data_science_knowledge.txt", 2)}),
    ("Explain clustering and its major algorithms.", {("ai_ml_data_science_knowledge.txt", 2), ("ai_ml_data_science_knowledge.txt", 3)}),
    ("What are PCA and t-SNE used for?", {("ai_ml_data_science_knowledge.txt", 3)}),
    ("Explain reinforcement learning components and Q-learning.", {("ai_ml_data_science_knowledge.txt", 3), ("ai_ml_data_science_knowledge.txt", 4)}),
    ("What are CNN, RNN and LSTM?", {("ai_ml_data_science_knowledge.txt", 4)}),
    ("How does transformer self-attention work?", {("ai_ml_data_science_knowledge.txt", 4), ("ai_ml_data_science_knowledge.txt", 5)}),
    ("Explain the three stages of retrieval augmented generation.", {("ai_ml_data_science_knowledge.txt", 5)}),
    ("Explain precision, recall, F1 score and confusion matrix.", {("ai_ml_data_science_knowledge.txt", 7)}),
]


def evaluate():
    retriever = HybridRetriever(INDEX_PATH)

    total_precision = 0.0
    total_recall = 0.0
    total_reciprocal_rank = 0.0
    successful_queries = 0

    print("\nRAG RETRIEVAL EVALUATION")
    print("=" * 65)

    for query, expected in EVALUATION_SET:
        results = retriever.search(query, top_k=TOP_K)

        retrieved = []
        for result in results:
            metadata = result.metadata
            retrieved.append((
                metadata["filename"],
                metadata["chunk_index"]
            ))

        relevant_count = sum(item in expected for item in retrieved)
        precision = relevant_count / max(len(retrieved), 1)
        recall = relevant_count / len(expected)

        reciprocal_rank = 0.0
        for rank, item in enumerate(retrieved, start=1):
            if item in expected:
                reciprocal_rank = 1 / rank
                break

        if relevant_count:
            successful_queries += 1

        total_precision += precision
        total_recall += recall
        total_reciprocal_rank += reciprocal_rank

        print(f"\nQuery: {query}")
        print(f"Precision@5: {precision:.3f} | Recall@5: {recall:.3f}")
        print(f"Reciprocal Rank: {reciprocal_rank:.3f}")
        print(f"Relevant chunks found: {relevant_count}/{len(expected)}")

    count = len(EVALUATION_SET)

    print("\n" + "=" * 65)
    print("FINAL RESULTS")
    print("=" * 65)
    print(f"Queries evaluated:       {count}")
    print(f"Precision@5:             {total_precision / count:.4f}")
    print(f"Recall@5:                {total_recall / count:.4f}")
    print(f"MRR:                     {total_reciprocal_rank / count:.4f}")
    print(f"Retrieval success rate:  {successful_queries / count:.2%}")


if __name__ == "__main__":
    evaluate()
