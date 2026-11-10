
import unittest

from app.retrieval.context_selector import ContextSelector
from app.retrieval.retriever import RetrievalResult


def make_result(
    chunk_id,
    text,
    score=0.03,
    tfidf_score=0.5,
    bm25_score=2.0,
    metadata=None
):
    return RetrievalResult(
        chunk_id=chunk_id,
        text=text,
        metadata=metadata or {},
        score=score,
        tfidf_score=tfidf_score,
        bm25_score=bm25_score
    )


class TestContextSelector(unittest.TestCase):

    def setUp(self):
        self.selector = ContextSelector()

    def test_relevant_chunk_selection(self):
        results = [
            make_result(
                "c1",
                "Machine learning is a subset of artificial intelligence."
            ),
            make_result(
                "c2",
                "Cooking requires ingredients and preparation.",
                score=0.005,
                tfidf_score=0.01,
                bm25_score=0.01
            )
        ]

        selected = self.selector.select(
            "machine learning",
            results
        )

        self.assertEqual(len(selected.chunks), 1)
        self.assertEqual(selected.chunks[0].chunk_id, "c1")

    def test_empty_query(self):
        selected = self.selector.select("", [])

        self.assertEqual(selected.chunks, [])
        self.assertEqual(selected.total_words, 0)

    def test_no_query_keywords(self):
        selected = self.selector.select(
            "what is the",
            [
                make_result("c1", "This is a sample document.")
            ]
        )

        self.assertEqual(selected.chunks, [])

    def test_empty_results(self):
        selected = self.selector.select(
            "machine learning",
            []
        )

        self.assertEqual(selected.chunks, [])

    def test_duplicate_removal(self):
        text = (
            "Machine learning enables computers "
            "to learn patterns from data."
        )

        results = [
            make_result("c1", text),
            make_result("c2", text)
        ]

        selected = self.selector.select(
            "machine learning",
            results
        )

        self.assertEqual(len(selected.chunks), 1)

    def test_word_budget(self):
        selector = ContextSelector(max_words=10)

        results = [
            make_result(
                "c1",
                "Machine learning enables computers to learn patterns."
            ),
            make_result(
                "c2",
                "Machine learning is used in artificial intelligence systems."
            )
        ]

        selected = selector.select(
            "machine learning",
            results
        )

        self.assertLessEqual(selected.total_words, 10)

    def test_max_chunks(self):
        selector = ContextSelector(max_chunks=2)

        results = [
            make_result(
                f"c{i}",
                f"Machine learning document number {i}."
            )
            for i in range(5)
        ]

        selected = selector.select(
            "machine learning",
            results
        )

        self.assertLessEqual(len(selected.chunks), 2)

    def test_metadata_preservation(self):
        metadata = {"filename": "sample.pdf", "page": 2}

        results = [
            make_result(
                "c1",
                "Machine learning is a subset of artificial intelligence.",
                metadata=metadata
            )
        ]

        selected = self.selector.select(
            "machine learning",
            results
        )

        self.assertEqual(
            selected.chunks[0].metadata,
            metadata
        )

    def test_invalid_query(self):
        with self.assertRaises(TypeError):
            self.selector.select(123, [])

    def test_invalid_results(self):
        with self.assertRaises(TypeError):
            self.selector.select("machine learning", "invalid")

    def test_invalid_configuration(self):
        with self.assertRaises(ValueError):
            ContextSelector(max_words=0)

        with self.assertRaises(ValueError):
            ContextSelector(min_score_ratio=1.5)

        with self.assertRaises(ValueError):
            ContextSelector(duplicate_threshold=-0.1)


if __name__ == "__main__":
    unittest.main()
