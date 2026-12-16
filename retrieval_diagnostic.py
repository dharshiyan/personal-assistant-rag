# not a main code use less onlu for test no problem delete it
from app.retrieval.retriever import HybridRetriever
from app.retrieval.context_selector import ContextSelector

retriever = HybridRetriever("data/indexes/hybrid_index.joblib")
selector = ContextSelector()

query = "database management systems"

results = retriever.search(query)

query_groups = selector._build_query_groups(query)

max_rrf = max((r.score for r in results), default=0)
max_tfidf = max((r.tfidf_score for r in results), default=0)
max_bm25 = max((r.bm25_score for r in results), default=0)

scored = []

for result in results:
    coverage = selector._query_coverage(
        query_groups,
        result.text
    )

    relevance = selector._calculate_relevance(
        result,
        max_rrf,
        max_tfidf,
        max_bm25,
        query_groups
    )

    scored.append((result, coverage, relevance))

scored.sort(key=lambda item: -item[2])

best_score = scored[0][2] if scored else 0
minimum_score = best_score * selector.min_score_ratio

print(f"QUERY: {query}")
print(f"Query groups: {query_groups}")
print(f"Minimum coverage: {selector.min_query_coverage}")
print(f"Minimum relevance: {minimum_score:.6f}")

for index, (result, coverage, relevance) in enumerate(scored, 1):
    print("\n" + "=" * 85)
    print(f"RESULT #{index}")
    print("=" * 85)

    print(f"Chunk ID: {result.chunk_id}")
    print(f"Query coverage: {coverage:.4f}")
    print(f"Relevance: {relevance:.6f}")
    print(f"RRF: {result.score:.8f}")
    print(f"TF-IDF: {result.tfidf_score:.6f}")
    print(f"BM25: {result.bm25_score:.6f}")
    print(f"Word count: {len(result.text.split())}")

    if coverage < selector.min_query_coverage:
        print("Rejection reason: insufficient query coverage")
    elif relevance < minimum_score:
        print("Rejection reason: insufficient relevance")
    else:
        print("Passed initial relevance and coverage checks")

    print("\nFULL CHUNK TEXT:")
    print(result.text)
