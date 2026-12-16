import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock

from app.handlers.personal_info_handler import PersonalInfoHandler
from app.memory.personal_memory import PersonalMemory
from app.main import PersonalAssistantPipeline

from app.answer_generation.answer_pipeline import AnswerPipelineResult
from app.answer_generation.models import (
    AnswerResult,
    ConfidenceResult,
    SourceAttribution,
)
from app.retrieval.context_selector import ContextSelection


class TestPersonalAssistantPipeline(unittest.TestCase):

    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp_dir.cleanup)

        self.retriever = Mock()
        self.context_selector = Mock()
        self.answer_pipeline = Mock()

        personal_memory = PersonalMemory(
            Path(self.temp_dir.name) / "personal_memory.db"
        )

        self.assistant = PersonalAssistantPipeline(
            retriever=self.retriever,
            context_selector=self.context_selector,
            answer_pipeline=self.answer_pipeline,
            personal_info_handler=PersonalInfoHandler(personal_memory),
        )
    def test_greeting_route(self):
        result = self.assistant.process_query("Hello")

        self.assertEqual(result["status"], "success")
        self.assertTrue(result["has_answer"])
        self.assertEqual(result["sources"], [])

        self.retriever.search.assert_not_called()

    def test_small_talk_route(self):
        result = self.assistant.process_query("How are you?")

        self.assertEqual(result["status"], "success")
        self.assertIn("doing well", result["answer"])

    def test_personal_rag_implemented(self):
        self.assistant.personal_info_handler.memory.set_fact(
            "name", "Test User"
        )

        result = self.assistant.process_query("Who am I?")

        self.assertEqual(result["status"], "success")
        self.assertTrue(result["has_answer"])
        self.assertEqual(result["personal_operation"], "profile")
        self.assertIn("Test User", result["answer"])

        # Personal RAG should not use the general knowledge retriever.
        self.retriever.search.assert_not_called()

    def test_time_route_implemented(self):
        result = self.assistant.process_query("What time is it?")

        self.assertEqual(result["status"], "success")
        self.retriever.search.assert_not_called()

    def test_action_route_implemented(self):
        result = self.assistant.process_query(
            "Remind me to submit my assignment"
        )

        self.assertEqual(result["status"], "success")
        self.assertTrue(result["has_answer"])

        self.assertEqual(
            result["action_operation"],
            "created"
        )

        self.assertIn(
            "submit my assignment",
            result["action_task"]["title"]
        )

        self.retriever.search.assert_not_called()

    def test_unknown_route(self):
        result = self.assistant.process_query("xyz abc")

        self.assertEqual(result["status"], "fallback")
        self.assertFalse(result["has_answer"])

    def test_general_rag_route(self):

        context = ContextSelection(
            query="What is machine learning?",
            chunks=[],
            total_words=0,
            rejected_count=0,
        )

        answer = AnswerResult(
            query="what is machine learning?",
            answer="Machine learning is a branch of artificial intelligence.",
            sentences=[
                "Machine learning is a branch of artificial intelligence."
            ],
            has_answer=True,
        )

        confidence = ConfidenceResult(
            confidence_score=0.93,
            is_confident=True,
            reason="Sufficient supporting evidence.",
        )

        source = SourceAttribution(
            chunk_id="chunk-001",
            filename="sample.txt",
            metadata={"filename": "sample.txt"},
        )

        self.retriever.search.return_value = ["retrieval-result"]
        self.context_selector.select.return_value = context

        self.answer_pipeline.generate.return_value = AnswerPipelineResult(
            answer_result=answer,
            confidence_result=confidence,
            sources=[source],
            candidates=[],
        )

        result = self.assistant.process_query(
            "What is machine learning?"
        )

        self.assertEqual(result["status"], "success")
        self.assertTrue(result["has_answer"])
        self.assertEqual(result["retrieval_count"], 1)
        self.assertEqual(result["selected_context_count"], 0)
        self.assertEqual(result["sources"][0]["filename"], "sample.txt")

        self.retriever.search.assert_called_once()
        self.context_selector.select.assert_called_once()
        self.answer_pipeline.generate.assert_called_once()


    def test_missing_index_raises_file_not_found(self):
        assistant = PersonalAssistantPipeline(
            index_path="data/nonexistent_test_index.joblib",
        )

        with self.assertRaises(FileNotFoundError):
            assistant.process_query(
                "What is machine learning?"
            )


    def test_empty_query(self):
        with self.assertRaises(ValueError):
            self.assistant.process_query("")

    def test_invalid_query_type(self):
        with self.assertRaises(TypeError):
            self.assistant.process_query(123)

    def test_invalid_retrieval_top_k(self):
        with self.assertRaises(ValueError):
            PersonalAssistantPipeline(retrieval_top_k=0)


class TestCentralizedPersistence(unittest.TestCase):

    def setUp(self):
        self.conversation_context = Mock()

        self.assistant = PersonalAssistantPipeline(
            conversation_context=self.conversation_context,
        )

    def test_successful_routes_persist_exactly_once(self):
        routes = [
            "greeting",
            "small_talk",
            "general_rag",
            "system_utility",
            "personal_rag",
            "action_handler",
        ]

        for route in routes:
            with self.subTest(route=route):
                self.conversation_context.reset_mock()

                answer = f"Response for {route}"

                self.assistant._process_query = Mock(
                    return_value={
                        "status": "success",
                        "answer": answer,
                        "has_answer": True,
                    }
                )

                result = self.assistant.process_query(
                    f"Test query for {route}"
                )

                self.assertEqual(result["answer"], answer)

                self.conversation_context.add_turn.assert_called_once_with(
                    f"Test query for {route}",
                    answer,
                )

    def test_fallback_response_is_persisted_once(self):
        self.assistant._process_query = Mock(
            return_value={
                "status": "fallback",
                "answer": "Please rephrase your question.",
                "has_answer": False,
            }
        )

        self.assistant.process_query("Unknown query")

        self.conversation_context.add_turn.assert_called_once_with(
            "Unknown query",
            "Please rephrase your question.",
        )

    def test_empty_answer_is_not_persisted(self):
        self.assistant._process_query = Mock(
            return_value={
                "status": "success",
                "answer": "",
                "has_answer": False,
            }
        )

        self.assistant.process_query("Empty response query")

        self.conversation_context.add_turn.assert_not_called()

    def test_failed_response_is_not_persisted(self):
        self.assistant._process_query = Mock(
            return_value={
                "status": "error",
                "answer": "Operation failed.",
                "has_answer": False,
            }
        )

        self.assistant.process_query("Failed operation")

        self.conversation_context.add_turn.assert_not_called()

    def test_processing_exception_is_not_persisted(self):
        self.assistant._process_query = Mock(
            side_effect=RuntimeError("Processing failed")
        )

        with self.assertRaises(RuntimeError):
            self.assistant.process_query("Test failure")

        self.conversation_context.add_turn.assert_not_called()

    def test_original_query_and_answer_are_preserved(self):
        query = "What is artificial intelligence?"
        answer = "Artificial intelligence enables machines to perform intelligent tasks."

        self.assistant._process_query = Mock(
            return_value={
                "status": "success",
                "answer": answer,
                "has_answer": True,
            }
        )

        self.assistant.process_query(query)

        self.conversation_context.add_turn.assert_called_once_with(
            query,
            answer,
        )


if __name__ == "__main__":
    unittest.main()
