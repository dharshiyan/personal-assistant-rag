
import unittest
from types import SimpleNamespace

from app.main import PersonalAssistantPipeline
from app.conversation.context_manager import ConversationContextManager
from app.conversation.reference_resolver import ReferenceResolver
from app.query_understanding.query_router import QueryAnalysis
from app.answer_generation.models import ConfidenceResult

import tempfile
from pathlib import Path


class FakeRouter:
    def analyze(self, original_query, cleaned_query):
        return QueryAnalysis(
            original_query=original_query,
            intent="KNOWLEDGE",
            route="GENERAL_RAG",
            confidence=0.95,
            entities={},
            matched_rule="fake_knowledge_rule",
        )


class FakeRetriever:
    def __init__(self):
        self.last_query = None
        self.query_history = []

    def search(self, query, top_k):
        self.last_query = query
        self.query_history.append(query)
        return []


class FakeContextSelector:
    def select(self, query, results):
        return SimpleNamespace(chunks=[])


class FakeAnswerPipeline:
    def generate(self, query, context):
        return SimpleNamespace(
            answer_result=SimpleNamespace(
                answer="Machine learning applications include prediction.",
                has_answer=True,
            ),
            confidence_result=ConfidenceResult(
                confidence_score=0.90,
                is_confident=True,
                reason="Test confidence",
            ),
            sources=[],
        )


class TestConversationIntegration(unittest.TestCase):

    def setUp(self):
        self.retriever = FakeRetriever()

        self.assistant = PersonalAssistantPipeline(
            router=FakeRouter(),
            retriever=self.retriever,
            context_selector=FakeContextSelector(),
            answer_pipeline=FakeAnswerPipeline(),
            conversation_context=ConversationContextManager(),
            reference_resolver=ReferenceResolver(),
        )

    # Existing Stage 7.3.3 tests

    def test_initial_query_sets_topic(self):
        self.assistant.process_query(
            "What is machine learning?"
        )

        self.assertEqual(
            self.assistant.conversation_context.get_current_topic(),
            "machine learning",
        )

    def test_followup_query_is_resolved(self):
        self.assistant.process_query(
            "What is machine learning?"
        )

        self.assistant.process_query(
            "What are its applications?"
        )

        self.assertEqual(
            self.retriever.last_query,
            "what are the applications of machine learning?",
        )

    def test_followup_answer_is_returned(self):
        self.assistant.process_query(
            "What is machine learning?"
        )

        result = self.assistant.process_query(
            "What are its applications?"
        )

        self.assertTrue(result["has_answer"])
        self.assertIn("applications", result["answer"].lower())

    def test_resolved_query_is_in_response(self):
        self.assistant.process_query(
            "What is machine learning?"
        )

        result = self.assistant.process_query(
            "What are its applications?"
        )

        self.assertEqual(
            result["resolved_query"],
            "what are the applications of machine learning?",
        )

    # New Stage 7.3.4 tests

    def test_multiple_followups_preserve_topic(self):
        self.assistant.process_query(
            "What is machine learning?"
        )

        followup_queries = [
            "What are its applications?",
            "Explain its advantages.",
            "What are its limitations?",
        ]

        for query in followup_queries:
            result = self.assistant.process_query(query)

            self.assertTrue(result["has_answer"])
            self.assertIn(
                "machine learning",
                result["resolved_query"].lower(),
            )

        self.assertEqual(
            self.assistant.conversation_context.get_current_topic(),
            "machine learning",
        )

    def test_topic_updates_after_new_subject(self):
        self.assistant.process_query(
            "What is machine learning?"
        )

        self.assistant.process_query(
            "What is deep learning?"
        )

        self.assertEqual(
            self.assistant.conversation_context.get_current_topic(),
            "deep learning",
        )

        result = self.assistant.process_query(
            "What are its applications?"
        )

        self.assertIn(
            "deep learning",
            result["resolved_query"].lower(),
        )

    def test_conversation_history_tracks_multiple_turns(self):
        queries = [
            "What is machine learning?",
            "What are its applications?",
            "Explain its advantages.",
            "What are its limitations?",
        ]

        for query in queries:
            self.assistant.process_query(query)

        history = self.assistant.conversation_context.get_history()

        self.assertEqual(len(history), 4)

        for turn in history:
            self.assertEqual(
                turn.topic,
                "machine learning",
            )



class TestPipelineConversationPersistence(unittest.TestCase):

    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.db_path = str(
            Path(self.temp_dir.name) / "conversations.db"
        )

    def tearDown(self):
        self.temp_dir.cleanup()

    def create_assistant(self):
        return PersonalAssistantPipeline(
            router=FakeRouter(),
            retriever=FakeRetriever(),
            context_selector=FakeContextSelector(),
            answer_pipeline=FakeAnswerPipeline(),
            conversation_db_path=self.db_path,
            conversation_id="test_conversation",
        )

    def test_pipeline_restores_history_after_restart(self):
        assistant1 = self.create_assistant()

        assistant1.process_query(
            "What is machine learning?"
        )

        # Simulate application restart.
        assistant2 = self.create_assistant()

        history = assistant2.conversation_context.get_history()

        self.assertEqual(len(history), 1)
        self.assertEqual(
            history[0].query,
            "What is machine learning?"
        )

    def test_pipeline_restores_topic_for_followup(self):
        assistant1 = self.create_assistant()

        assistant1.process_query(
            "What is machine learning?"
        )

        # Create a new pipeline using the same database.
        assistant2 = self.create_assistant()

        self.assertEqual(
            assistant2.conversation_context.get_current_topic(),
            "machine learning",
        )

        result = assistant2.process_query(
            "What are its applications?"
        )

        self.assertEqual(
            result["resolved_query"],
            "what are the applications of machine learning?",
        )

    def test_followup_is_saved_after_restart(self):
        assistant1 = self.create_assistant()

        assistant1.process_query(
            "What is machine learning?"
        )

        assistant2 = self.create_assistant()

        assistant2.process_query(
            "What are its applications?"
        )

        assistant3 = self.create_assistant()

        history = assistant3.conversation_context.get_history()

        self.assertEqual(len(history), 2)
        self.assertEqual(
            history[1].query,
            "What are its applications?"
        )


class TestMultiConversationIntegration(unittest.TestCase):

    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.db_path = str(
            Path(self.temp_dir.name) / "conversations.db"
        )
        self.context = ConversationContextManager(
            db_path=self.db_path,
            conversation_id="default",
        )

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_conversations_keep_separate_histories(self):
        self.context.add_turn(
            "What is machine learning?",
            "Machine learning is a field of AI.",
        )

        first_id = self.context.conversation_id

        second_id = self.context.create_conversation()

        self.context.add_turn(
            "What is deep learning?",
            "Deep learning uses neural networks.",
        )

        second_history = self.context.get_history()

        self.assertEqual(len(second_history), 1)
        self.assertEqual(
            second_history[0].query,
            "What is deep learning?",
        )

        self.context.switch_conversation(first_id)

        first_history = self.context.get_history()

        self.assertEqual(len(first_history), 1)
        self.assertEqual(
            first_history[0].query,
            "What is machine learning?",
        )

        self.context.switch_conversation(second_id)

        self.assertEqual(
            self.context.get_current_topic(),
            "deep learning",
        )

    def test_switching_restores_conversation_topic_and_history(self):
        self.context.add_turn(
            "What is machine learning?",
            "Machine learning is a field of AI.",
        )

        first_id = self.context.conversation_id

        second_id = self.context.create_conversation()

        self.context.add_turn(
            "What is computer vision?",
            "Computer vision interprets visual information.",
        )

        self.context.switch_conversation(first_id)

        self.assertEqual(
            self.context.get_current_topic(),
            "machine learning",
        )
        self.assertEqual(len(self.context.get_history()), 1)

        self.context.switch_conversation(second_id)

        self.assertEqual(
            self.context.get_current_topic(),
            "computer vision",
        )
        self.assertEqual(len(self.context.get_history()), 1)

    def test_deleting_conversation_preserves_other_conversation(self):
        self.context.add_turn(
            "What is machine learning?",
            "Machine learning is a field of AI.",
        )

        first_id = self.context.conversation_id

        second_id = self.context.create_conversation()

        self.context.add_turn(
            "What is deep learning?",
            "Deep learning uses neural networks.",
        )

        self.context.delete_conversation(first_id)

        remaining_conversations = self.context.list_conversations()

        remaining_ids = {
            conversation["conversation_id"]
            for conversation in remaining_conversations
        }

        self.assertNotIn(first_id, remaining_ids)
        self.assertIn(second_id, remaining_ids)

        self.context.switch_conversation(second_id)

        history = self.context.get_history()

        self.assertEqual(len(history), 1)
        self.assertEqual(
            history[0].query,
            "What is deep learning?",
        )

if __name__ == "__main__":
    unittest.main()
