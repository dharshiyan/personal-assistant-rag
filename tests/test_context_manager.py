
import unittest

import tempfile
from pathlib import Path

from app.conversation.context_manager import (
    ConversationContextManager,
)


class TestConversationContextManager(unittest.TestCase):

    def setUp(self):
        self.context = ConversationContextManager()

    def test_initial_history_is_empty(self):
        self.assertEqual(self.context.get_history(), [])

    def test_extract_topic(self):
        topic = self.context.extract_topic(
            "What is machine learning?"
        )
        self.assertEqual(topic, "machine learning")

    def test_add_conversation_turn(self):
        self.context.add_turn(
            "What is machine learning?",
            "Machine Learning is a subset of AI."
        )

        self.assertEqual(len(self.context.get_history()), 1)

    def test_current_topic(self):
        self.context.add_turn(
            "What is machine learning?",
            "Machine Learning is a subset of AI."
        )

        self.assertEqual(
            self.context.get_current_topic(),
            "machine learning"
        )

    def test_topic_preserved_in_followup(self):
        self.context.add_turn(
            "What is machine learning?",
            "Machine Learning is a subset of AI."
        )

        self.context.add_turn(
            "What are its applications?",
            "It has several applications."
        )

        self.assertEqual(
            self.context.get_current_topic(),
            "machine learning"
        )

    def test_history_limit(self):
        context = ConversationContextManager(max_history=2)

        context.add_turn("First question", "First answer")
        context.add_turn("Second question", "Second answer")
        context.add_turn("Third question", "Third answer")

        self.assertEqual(len(context.get_history()), 2)

    def test_clear_history(self):
        self.context.add_turn("What is AI?", "AI answer")
        self.context.clear()

        self.assertEqual(self.context.get_history(), [])
        self.assertIsNone(self.context.get_current_topic())

    def test_invalid_query(self):
        with self.assertRaises(TypeError):
            self.context.add_turn(123, "Answer")

    def test_invalid_answer(self):
        with self.assertRaises(TypeError):
            self.context.add_turn("Question", 123)

    def test_invalid_history_size(self):
        with self.assertRaises(ValueError):
            ConversationContextManager(max_history=0)

class TestConversationPersistence(unittest.TestCase):

    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.db_path = str(
            Path(self.temp_dir.name) / "conversations.db"
        )

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_conversation_persists_after_restart(self):
        context1 = ConversationContextManager(
            db_path=self.db_path
        )

        context1.add_turn(
            "What is machine learning?",
            "Machine learning is a subset of AI."
        )

        # Simulate application restart.
        context2 = ConversationContextManager(
            db_path=self.db_path
        )

        history = context2.get_history()

        self.assertEqual(len(history), 1)
        self.assertEqual(
            history[0].query,
            "What is machine learning?"
        )
        self.assertEqual(
            history[0].answer,
            "Machine learning is a subset of AI."
        )

    def test_current_topic_persists_after_restart(self):
        context1 = ConversationContextManager(
            db_path=self.db_path
        )

        context1.add_turn(
            "What is machine learning?",
            "Machine learning is a subset of AI."
        )

        context2 = ConversationContextManager(
            db_path=self.db_path
        )

        self.assertEqual(
            context2.get_current_topic(),
            "machine learning"
        )

    def test_multiple_conversations_are_separate(self):
        context1 = ConversationContextManager(
            db_path=self.db_path,
            conversation_id="conversation_1"
        )

        context2 = ConversationContextManager(
            db_path=self.db_path,
            conversation_id="conversation_2"
        )

        context1.add_turn("What is AI?", "AI answer.")
        context2.add_turn("What is Python?", "Python answer.")

        self.assertEqual(
            context1.get_history()[0].query,
            "What is AI?"
        )

        self.assertEqual(
            context2.get_history()[0].query,
            "What is Python?"
        )

    def test_clear_removes_persisted_history(self):
        context1 = ConversationContextManager(
            db_path=self.db_path
        )

        context1.add_turn("What is AI?", "AI answer.")
        context1.clear()

        context2 = ConversationContextManager(
            db_path=self.db_path
        )

        self.assertEqual(context2.get_history(), [])
        self.assertIsNone(context2.get_current_topic())

class TestConversationManagement(unittest.TestCase):

    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.db_path = str(
            Path(self.temp_dir.name) / "conversations.db"
        )

        self.context = ConversationContextManager(
            db_path=self.db_path,
            conversation_id="main",
            max_history=2,
        )

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_create_conversation(self):
        conversation_id = self.context.create_conversation()

        self.assertTrue(conversation_id)
        self.assertEqual(
            self.context.conversation_id,
            conversation_id,
        )
        self.assertEqual(self.context.get_history(), [])

    def test_switch_conversation(self):
        self.context.add_turn(
            "What is AI?",
            "AI is artificial intelligence."
        )

        new_id = self.context.create_conversation()

        self.context.switch_conversation("main")

        self.assertEqual(self.context.conversation_id, "main")
        self.assertEqual(len(self.context.get_history()), 1)
        self.assertEqual(
            self.context.get_current_topic(),
            "ai",
        )

    def test_list_conversations(self):
        self.context.create_conversation()

        conversations = self.context.list_conversations()

        self.assertGreaterEqual(len(conversations), 2)

        self.assertIn(
            "conversation_id",
            conversations[0],
        )

        self.assertIn(
            "turn_count",
            conversations[0],
        )

    def test_get_conversation_history(self):
        self.context.add_turn("First question", "First answer")
        self.context.add_turn("Second question", "Second answer")

        history = self.context.get_conversation_history("main")

        self.assertEqual(len(history), 2)

    def test_history_retrieval_limit(self):
        for i in range(5):
            self.context.add_turn(
                f"Question {i}",
                f"Answer {i}",
            )

        history = self.context.get_conversation_history(
            "main",
            limit=3,
        )

        self.assertEqual(len(history), 3)
        self.assertEqual(history[-1].query, "Question 4")

    def test_old_records_remain_in_database(self):
        for i in range(5):
            self.context.add_turn(
                f"Question {i}",
                f"Answer {i}",
            )

        # Only two recent turns remain in memory.
        self.assertEqual(len(self.context.get_history()), 2)

        # All five turns remain persisted.
        history = self.context.get_conversation_history("main")

        self.assertEqual(len(history), 5)

    def test_delete_conversation(self):
        self.context.add_turn("What is AI?", "AI answer.")

        self.assertTrue(
            self.context.delete_conversation("main")
        )

        history = self.context.get_conversation_history()

        self.assertEqual(history, [])
        self.assertNotEqual(self.context.conversation_id, "main")

    def test_delete_nonexistent_conversation(self):
        self.assertFalse(
            self.context.delete_conversation("unknown")
        )

    def test_switch_nonexistent_conversation(self):
        with self.assertRaises(ValueError):
            self.context.switch_conversation("unknown")


if __name__ == "__main__":
    unittest.main()
