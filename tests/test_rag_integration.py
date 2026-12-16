
import json
import tempfile
import unittest
from pathlib import Path

from app.retrieval.index_builder import HybridIndexBuilder
from app.retrieval.retriever import HybridRetriever
from app.retrieval.context_selector import ContextSelector
from app.answer_generation.answer_pipeline import AnswerPipeline
from app.main import PersonalAssistantPipeline


class TestRealRAGIntegration(unittest.TestCase):

    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.base_path = Path(self.temp_dir.name)

        self.chunks_path = self.base_path / "chunks.jsonl"
        self.index_path = self.base_path / "hybrid_index.joblib"

        self.chunks = [
            {
                "chunk_id": "ml-001",
                "text": (
                    "Machine learning is a field of artificial "
                    "intelligence that allows computers to learn "
                    "patterns from data and make predictions "
                    "without being explicitly programmed."
                ),
                "metadata": {
                    "source": "machine_learning.txt",
                    "page": 1,
                },
            },
            {
                "chunk_id": "cv-001",
                "text": (
                    "Computer vision enables computers to interpret "
                    "and understand visual information from images "
                    "and videos."
                ),
                "metadata": {
                    "source": "computer_vision.txt",
                    "page": 1,
                },
            },
        ]

        with self.chunks_path.open(
            "w",
            encoding="utf-8",
        ) as file:
            for chunk in self.chunks:
                file.write(json.dumps(chunk) + "\n")

        self.build_report = HybridIndexBuilder().build_index(
            chunks_path=self.chunks_path,
            index_path=self.index_path,
        )

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_hybrid_index_build_and_retrieval(self):
        self.assertTrue(self.index_path.exists())

        self.assertEqual(
            self.build_report["total_chunks_indexed"],
            2,
        )

        retriever = HybridRetriever(self.index_path)

        results = retriever.search(
            "machine learning",
            top_k=5,
        )

        self.assertTrue(results)
        self.assertEqual(results[0].chunk_id, "ml-001")
        self.assertEqual(
            results[0].metadata["source"],
            "machine_learning.txt",
        )

    def test_retrieval_context_and_answer_generation(self):
        retriever = HybridRetriever(self.index_path)

        results = retriever.search(
            "What is machine learning?",
            top_k=5,
        )

        self.assertTrue(results)

        context_selector = ContextSelector()

        selection = context_selector.select(
            "What is machine learning?",
            results,
        )

        self.assertTrue(selection.chunks)
        self.assertGreater(selection.total_words, 0)

        answer_pipeline = AnswerPipeline()

        result = answer_pipeline.generate(
            "What is machine learning?",
            selection,
        )

        self.assertTrue(result.answer_result.has_answer)
        self.assertTrue(result.answer_result.answer.strip())
        self.assertTrue(result.sources)

    def test_complete_real_rag_pipeline(self):
        pipeline = PersonalAssistantPipeline(
            index_path=self.index_path,
            conversation_db_path=(
                self.base_path / "conversations.db"
            ),
            personal_memory_db_path=(
                self.base_path / "personal_memory.db"
            ),
        )

        result = pipeline.process_query(
            "What is machine learning?"
        )

        self.assertEqual(result["status"], "success")
        self.assertTrue(result["has_answer"])
        self.assertTrue(result["answer"].strip())
        self.assertGreater(result["retrieval_count"], 0)
        self.assertGreater(result["selected_context_count"], 0)
        self.assertTrue(result["sources"])


if __name__ == "__main__":
    unittest.main()
