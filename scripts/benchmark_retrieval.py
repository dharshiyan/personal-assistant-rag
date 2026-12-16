import sys
import time
import statistics
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from app.retrieval.retriever import HybridRetriever

INDEX_PATH = PROJECT_ROOT / "data" / "indexes" / "hybrid_index.joblib"

QUERIES = [
    "What is artificial intelligence?",
    "Explain the data science lifecycle.",
    "How does supervised learning work?",
    "What is the difference between classification and regression?",
    "Explain clustering algorithms.",
    "What is reinforcement learning?",
    "How does Q-learning work?",
    "What are CNN and RNN?",
    "How does transformer self-attention work?",
    "Explain retrieval augmented generation.",
    "What is model evaluation?",
    "Explain precision, recall and F1 score.",
]

start = time.perf_counter()
retriever = HybridRetriever(INDEX_PATH)
load_time = time.perf_counter() - start

for query in QUERIES:
    retriever.search(query, top_k=5)

latencies = []

for _ in range(10):
    for query in QUERIES:
        start = time.perf_counter()
        retriever.search(query, top_k=5)
        latencies.append((time.perf_counter() - start) * 1000)

ordered = sorted(latencies)
p95_index = min(len(ordered) - 1, int(len(ordered) * 0.95))

print("\nRETRIEVAL PERFORMANCE")
print("=" * 45)
print(f"Index load time:       {load_time * 1000:.2f} ms")
print(f"Queries benchmarked:   {len(latencies)}")
print(f"Average search time:   {statistics.mean(latencies):.2f} ms")
print(f"Median search time:    {statistics.median(latencies):.2f} ms")
print(f"95th percentile:       {ordered[p95_index]:.2f} ms")
print(f"Maximum search time:   {max(latencies):.2f} ms")
