
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from app.main import PersonalAssistantPipeline
from app.actions.task_store import TaskStore
from app.handlers.action_handler import ActionHandler
from app.handlers.personal_info_handler import PersonalInfoHandler
from app.memory.personal_memory import PersonalMemory
from app.conversation.context_manager import ConversationContextManager
from app.conversation.reference_resolver import ReferenceResolver
from app.query_understanding.query_router import QueryAnalysis

from app.answer_generation.answer_pipeline import AnswerPipelineResult
from app.answer_generation.models import (
    AnswerResult,
    ConfidenceResult,
    SourceAttribution,
)
from app.retrieval.context_selector import ContextSelection


class FakeRetriever:
    def __init__(self):
        self.query_history = []

    def search(self, query, top_k=10):
        self.query_history.append(query)
        return [{"content": "Machine learning is a branch of AI."}]


class FakeContextSelector:
    def select(self, query, results):
        return ContextSelection(
            query=query,
            chunks=[],
            total_words=0,
            rejected_count=0,
        )



class FakeAnswerPipeline:
    def __init__(self, has_answer=True):
        self.has_answer = has_answer

    def generate(self, query, context):
        if self.has_answer:
            answer = AnswerResult(
                query=query,
                answer=(
                    "Machine learning is a branch of artificial intelligence."
                ),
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

            sources = [
                SourceAttribution(
                    chunk_id="e2e-chunk-001",
                    filename="sample.txt",
                    metadata={"filename": "sample.txt"},
                )
            ]

        else:
            answer = AnswerResult(
                query=query,
                answer="I couldn't find enough relevant information.",
                sentences=[],
                has_answer=False,
            )

            confidence = ConfidenceResult(
                confidence_score=0.0,
                is_confident=False,
                reason="Insufficient supporting evidence.",
            )

            sources = []

        return AnswerPipelineResult(
            answer_result=answer,
            confidence_result=confidence,
            sources=sources,
            candidates=[],
        )



class FakeKnowledgeRouter:
    """Routes conversation-context tests through General RAG."""

    def analyze(self, original_query, cleaned_query):
        return QueryAnalysis(
            original_query=original_query,
            intent="KNOWLEDGE",
            route="GENERAL_RAG",
            confidence=0.95,
            entities={},
            matched_rule="e2e_knowledge_rule",
        )


class TestPersonalAssistantEndToEnd(unittest.TestCase):

    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.base_path = Path(self.temp_dir.name)

        self.conversation_db = self.base_path / "conversations.db"
        self.memory_db = self.base_path / "personal_memory.db"
        self.tasks_db = self.base_path / "tasks.db"

        self.retriever = FakeRetriever()

        self.memory = PersonalMemory(self.memory_db)
        self.personal_handler = PersonalInfoHandler(self.memory)

        self.task_store = TaskStore(self.tasks_db)
        self.action_handler = ActionHandler(self.task_store)

        self.assistant = self.create_assistant()
        # print("TEST RETRIEVER:", id(self.retriever))
        # print("PIPELINE RETRIEVER:", id(self.assistant.retriever))
        # print("SAME INSTANCE:", self.retriever is self.assistant.retriever)

    def tearDown(self):
        self.temp_dir.cleanup()

    def create_assistant(self, router=None):
        return PersonalAssistantPipeline(
            router=router,
            retriever=self.retriever,
            context_selector=FakeContextSelector(),
            answer_pipeline=FakeAnswerPipeline(),
            conversation_db_path=self.conversation_db,
            conversation_id="e2e_test",
            personal_info_handler=self.personal_handler,
            personal_memory_db_path=self.memory_db,
            action_handler=self.action_handler,
        )

    # E2E-01: Greeting and conversation persistence

    def test_greeting_and_conversation_persistence(self):
        result = self.assistant.process_query("Hello")

        self.assertEqual(result["status"], "success")
        self.assertTrue(result["has_answer"])
        self.assertIn("Hello", result["answer"])

        history = self.assistant.conversation_context.get_history()

        self.assertEqual(len(history), 1)
        self.assertEqual(history[0].query, "Hello")
        self.assertEqual(history[0].answer, result["answer"])

    # E2E-02: Knowledge retrieval and source attribution

    def test_knowledge_retrieval_and_source_attribution(self):
        query = "What is machine learning?"

        result = self.assistant.process_query(query)

        self.assertEqual(result["status"], "success")
        self.assertTrue(result["has_answer"])

        self.assertIn("machine learning", result["answer"].lower())
        self.assertEqual(result["retrieval_count"], 1)

        self.assertTrue(result["sources"])
        self.assertEqual(
            result["sources"][0]["filename"],
            "sample.txt",
        )

        # print("QUERY:", query)
        # print("RESULT:", result)
        # print("RETRIEVER HISTORY:", self.retriever.query_history)

        self.assertEqual(len(self.retriever.query_history), 1)

    # E2E-03: Personal information storage and retrieval

    def test_personal_information_storage_and_retrieval(self):
        save_result = self.assistant.process_query(
            "My name is Alex"
        )

        self.assertEqual(save_result["status"], "success")
        self.assertEqual(save_result["personal_operation"], "stored")

        self.assertEqual(
            self.memory.get_fact("name"),
            "Alex",
        )

        retrieve_result = self.assistant.process_query(
            "What is my name?"
        )

        self.assertEqual(retrieve_result["status"], "success")
        self.assertEqual(
            retrieve_result["personal_operation"],
            "retrieved",
        )
        self.assertIn("Alex", retrieve_result["answer"])

    # E2E-04: Task creation, listing and completion

    def test_task_creation_listing_and_completion(self):
        create_result = self.assistant.process_query(
            "Remind me to submit my assignment"
        )

        self.assertEqual(create_result["status"], "success")
        self.assertEqual(
            create_result["action_operation"],
            "created",
        )

        task = create_result["action_task"]
        self.assertEqual(task["title"], "submit my assignment")
        self.assertEqual(task["status"], "pending")

        task_id = task["id"]

        list_result = self.assistant.process_query(
            "List my tasks"
        )

        self.assertEqual(list_result["status"], "success")
        self.assertEqual(
            list_result["action_operation"],
            "listed",
        )
        self.assertTrue(
            any(item["id"] == task_id
                for item in list_result["action_tasks"])
        )

        complete_result = self.assistant.process_query(
            f"Complete task {task_id}"
        )

        self.assertEqual(complete_result["status"], "success")
        self.assertEqual(
            complete_result["action_operation"],
            "completed",
        )
        self.assertEqual(
            complete_result["action_task"]["status"],
            "completed",
        )

        stored_tasks = self.task_store.list_tasks(
            status="completed"
        )

        self.assertTrue(
            any(item["id"] == task_id for item in stored_tasks)
        )

    # E2E-05: Follow-up context resolution

    def test_followup_context_resolution(self):
        assistant = self.create_assistant(
            router=FakeKnowledgeRouter()
        )

        first_result = assistant.process_query(
            "What is machine learning?"
        )

        self.assertEqual(first_result["status"], "success")

        followup_result = assistant.process_query(
            "What are its applications?"
        )

        self.assertEqual(followup_result["status"], "success")
        self.assertIn(
            "machine learning",
            followup_result["resolved_query"].lower(),
        )

        self.assertIn(
            "machine learning",
            assistant.retriever.query_history[-1].lower(),
        )

    # E2E-06: Unknown query and fallback

    def test_unknown_query_fallback(self):
        result = self.assistant.process_query("xyz abc")

        self.assertEqual(result["status"], "fallback")
        self.assertFalse(result["has_answer"])
        self.assertTrue(result["answer"].strip())

        history = self.assistant.conversation_context.get_history()

        self.assertEqual(len(history), 1)
        self.assertEqual(history[0].query, "xyz abc")

    # E2E-08: RAG evidence fallback response contract

    def test_rag_evidence_fallback_response(self):
        assistant = self.create_assistant(
            router=FakeKnowledgeRouter()
        )
        assistant.answer_pipeline = FakeAnswerPipeline(
            has_answer=False
        )

        result = assistant.process_query(
            "Explain quantum computing"
        )

        self.assertEqual(result["status"], "success")
        self.assertFalse(result["has_answer"])
        self.assertEqual(
            result["answer"],
            "I couldn't find enough relevant information.",
        )
        self.assertEqual(result["sources"], [])
        self.assertEqual(
            result["confidence"]["confidence_score"], 0.0
        )
        self.assertFalse(
            result["confidence"]["is_confident"]
        )

        history = assistant.conversation_context.get_history()
        self.assertEqual(len(history), 1)



    # E2E-07: Restart and restore conversation

    def test_conversation_restoration_after_restart(self):
        assistant1 = self.create_assistant(
            router=FakeKnowledgeRouter()
        )

        assistant1.process_query(
            "What is machine learning?"
        )

        assistant2 = self.create_assistant(
            router=FakeKnowledgeRouter()
        )

        restored_history = (
            assistant2.conversation_context.get_history()
        )

        self.assertEqual(len(restored_history), 1)
        self.assertEqual(
            restored_history[0].query,
            "What is machine learning?",
        )

        followup = assistant2.process_query(
            "What are its applications?"
        )

        self.assertEqual(followup["status"], "success")
        self.assertIn(
            "machine learning",
            followup["resolved_query"].lower(),
        )

        assistant3 = self.create_assistant(
            router=FakeKnowledgeRouter()
        )

        final_history = (
            assistant3.conversation_context.get_history()
        )

        self.assertEqual(len(final_history), 2)
        self.assertEqual(
            final_history[1].query,
            "What are its applications?",
        )


if __name__ == "__main__":
    unittest.main()
